"""Conventional square-law fit and nominal IHP PSP 103.6 operating points."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .data import COMMIT, FEATURES, TARGET, TECH, read_frame, write_json

PSP_BATCH = 256


def square_law(x, parameters):
    beta, threshold, gamma, phi, modulation = parameters
    vgs, vds, vbs, width, length = x.T
    vth = threshold + gamma * (np.sqrt(phi - vbs) - np.sqrt(phi))
    overdrive = np.maximum(vgs - vth, 0)
    active_vds = np.minimum(vds, overdrive)
    return beta * (width / length) * (overdrive * active_vds - .5 * active_vds**2) * (1 + modulation * vds)


def fit_square_law(x, y, yspan):
    answer = least_squares(lambda p: (square_law(x, p) - y) / yspan,
                           x0=[5e-5, .6, .4, .7, .03],
                           bounds=([0, -.5, 0, .05, 0], [.01, 3.6, 3, 3, 3]),
                           x_scale="jac", max_nfev=2000)
    if not answer.success or not np.isfinite(answer.x).all():
        raise FloatingPointError(f"Square-law least squares failed: {answer.message}")
    return answer.x, answer.nfev, answer.message


def spice_command(executable, wsl):
    return ["wsl", "-d", wsl, "--exec", executable] if wsl else [executable]


def path_to_spice(path, wsl):
    if not wsl:
        return path.resolve().as_posix()
    return subprocess.check_output(["wsl", "-d", wsl, "--exec", "wslpath", "-a",
                                    str(path.resolve())], text=True).strip()


def spice_batch(rows, binary, paths, directory, name, wsl):
    models, osdi, ng_dir = paths
    lines = ["IHP SG13G2 official PSP 103.6 NMOS-HV benchmark",
             '.lib "' + models + '/cornerMOShv.lib" mos_tt',
             ".temp 27", ".options tnom=27 gmin=1e-15 abstol=1e-16 reltol=1e-7"]
    columns = [*FEATURES, "nf", "m", "ad", "as", "pd", "ps"]
    for i, (vg, vd, vb, w, l, nf, m, ad, src_area, pd_, ps) in enumerate(
            rows[columns].itertuples(index=False, name=None)):
        lines.extend((f"VD{i} d{i} 0 {vd:.16g}", f"VG{i} g{i} 0 {vg:.16g}",
                      f"VB{i} b{i} 0 {vb:.16g}",
                      f"X{i} d{i} g{i} 0 b{i} sg13_hv_nmos w={w:.16g} l={l:.16g} "
                      f"ng={nf:g} m={m:g} ad={ad:.16g} as={src_area:.16g} pd={pd_:.16g} ps={ps:.16g} "
                      "rfmode=0 mm_ok=0 pre_layout=1"))
    lines.extend((".control", f"pre_osdi {osdi}/psp103.osdi",
                  f"pre_osdi {osdi}/psp103_nqs.osdi",
                  f"pre_osdi {osdi}/mosvar.osdi",
                  "set numdgt=17", "set wr_singlescale", "op"))
    # Each write has one scale column followed by the signed source currents.
    output_name = f"{name}.dat"
    for start in range(0, len(rows), 32):
        chunk = " ".join(f"vd{i}#branch" for i in range(start, min(start + 32, len(rows))))
        lines.append(f"wrdata {output_name} {chunk}")
        lines.append("set appendwrite")
    lines.extend(("quit", ".endc", ".end", ""))
    netlist = directory / f"{name}.cir"
    netlist.write_text("\n".join(lines), encoding="ascii")
    output = directory / output_name
    output.unlink(missing_ok=True)
    start = perf_counter()
    command = binary + ["-b", f"{ng_dir}/{name}.cir"]
    done = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=120)
    seconds = perf_counter() - start
    log = done.stdout + done.stderr
    (directory / f"{name}.log").write_text(log, encoding="utf-8")
    if done.returncode or not output.exists() or "error:" in log.lower() or "failed" in log.lower():
        raise RuntimeError(f"ngspice returned {done.returncode}. See {directory / (name + '.log')}\n{log[-3500:]}")
    currents = np.concatenate([np.loadtxt(io.StringIO(line), ndmin=1)[1:]
                               for line in output.read_text(encoding="ascii").splitlines() if line.strip()])
    if len(currents) != len(rows) or not np.isfinite(currents).all():
        raise ValueError(f"Invalid PSP output for {name}: expected {len(rows)} finite currents")
    return -currents, seconds


def run_psp(root, ngspice, wsl, workers):
    frame = read_frame(root)
    physical = root / "physical"
    physical.mkdir(exist_ok=True)
    tech = root / "raw" / TECH / "ngspice"
    for name in ("psp103.osdi", "psp103_nqs.osdi", "mosvar.osdi"):
        if not (tech / "osdi" / name).is_file():
            raise FileNotFoundError(f"Missing {tech / 'osdi' / name}. Run IHP openvaf-compile-va.sh first.")
    binary = spice_command(ngspice, wsl)
    version = subprocess.run(binary + ["-v"], capture_output=True, text=True, check=True).stdout.strip()
    directory = physical / "ngspice"
    directory.mkdir(exist_ok=True)
    paths = ("../../raw/" + TECH + "/ngspice/models",
             "../../raw/" + TECH + "/ngspice/osdi", path_to_spice(directory, wsl))
    # Test high, moderate and near-cutoff currents and use a deterministic representative subset.
    quantiles = frame[TARGET].quantile([.01, .25, .5, .75, .95]).to_numpy()
    ids = sorted({int(np.argmin(np.abs(frame[TARGET].to_numpy() - q))) for q in quantiles}
                 | {int(frame[TARGET].idxmax()), int(frame[TARGET].idxmin())})
    verify = frame.iloc[ids].copy()
    values, _ = spice_batch(verify, binary, paths, directory, "verification", wsl)
    verify["psp_id_a"] = values
    verify["residual_a"] = values - verify[TARGET]
    verify[["row_id", *FEATURES, TARGET, "psp_id_a", "residual_a"]].to_csv(physical / "verification.csv", index=False)
    strong = verify[TARGET] > 1e-4
    if not np.all(values[strong] > 0) or not np.all(np.abs(values[strong] / verify.loc[strong, TARGET]) < 10):
        raise ValueError("PSP high-current polarity/magnitude check failed")
    operating = frame.drop_duplicates(subset=FEATURES).reset_index(drop=True)
    predictions = physical / "psp_predictions.csv"
    metadata = physical / "psp.json"
    hashes = {p.name: sha256(p.read_bytes()).hexdigest()
              for p in [*(tech / "osdi").glob("*.osdi"), *(tech / "models").glob("*.lib")]}
    signature = dict(commit=COMMIT, corner="mos_tt", temperature_c=27, version=version,
                     dependency_sha256=hashes, input_sha256=sha256((root / "processed/measurements.csv").read_bytes()).hexdigest())
    if predictions.exists() and metadata.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if all(saved.get(key) == value for key, value in signature.items()):
            return saved
    start = perf_counter()

    def work(offset):
        return spice_batch(operating.iloc[offset:offset+PSP_BATCH], binary, paths, directory,
                           f"points_{offset:06d}", wsl)[0]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(work, range(0, len(operating), PSP_BATCH)))
    operating["psp_id_a"] = np.concatenate(values)
    predictions_frame = frame[["row_id", *FEATURES]].merge(operating[[*FEATURES, "psp_id_a"]], on=FEATURES, validate="many_to_one")
    predictions_frame[["row_id", "psp_id_a"]].to_csv(predictions, index=False, float_format="%.17g")
    seconds = perf_counter() - start
    # Report ngspice batch wall latency separately, because it includes process
    # startup, parsing, operating-point solution and output serialization.
    _, _ = spice_batch(operating.iloc[:PSP_BATCH], binary, paths, directory, "latency", wsl)
    samples = [spice_batch(operating.iloc[:PSP_BATCH], binary, paths, directory, "latency", wsl)[1]
               for _ in range(5)]
    within = ((frame["l_m"] >= .45e-6) & (frame["w_m"] >= .30e-6) &
              (frame["vds_v"] <= 3.3))
    result = dict(signature, points=len(frame), unique_operating_points=len(operating), wall_seconds=seconds,
                  simulation_batch_size=PSP_BATCH, simulation_batch_seconds=float(np.mean(samples)),
                  within_card_documented_w_l_vds_limits=int(within.sum()))
    write_json(metadata, result)
    (physical / "psp_error.json").unlink(missing_ok=True)
    return result
