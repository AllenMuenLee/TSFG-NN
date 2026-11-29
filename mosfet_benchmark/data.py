"""Fetch and validate IC-CAP measurements and construct seed-paired splits."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
import math
from pathlib import Path
import re
from time import sleep

import numpy as np
import pandas as pd
import requests
from scipy.spatial import ConvexHull

COMMIT = "e73adb4045731ddec21634146d536380057f6a26"
REPO = "IHP-GmbH/IHP-Open-PDK"
PDK = "ihp-sg13g2"
MEAS = f"{PDK}/libs.doc/meas/MOS"
TECH = f"{PDK}/libs.tech"
DUT = f"{MEAS}/SG13_nmosHVXm1Y3/"
DC = re.compile(r"SG13_nmosHV~(W\d+u\d+_L\d+u\d+_[^~]+)~(dc_idv[gd](?:_vth)?(?:_vbmin)?)~300K\.mdm$")
FEATURES = ["vgs_v", "vds_v", "vbs_v", "w_m", "l_m"]
TARGET = "id_a"
SETS = ("domain", "vgs", "vds", "geometry")
DEVICE_PARAMS = ("AD", "AS", "PD", "PS", "NF", "M", "NRD", "NRS", "SA", "SB", "SD",
                 "SC", "SCA", "SCB", "SCC", "LDRIFT1", "LDRIFT2")


def replace_atomic(temp, path):
    # Windows readers and live file scanners can briefly deny a rename. Keep
    # the prior file intact until the temporary file can be committed.
    for attempt in range(31):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 30:
                raise
            sleep(.1)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    replace_atomic(temp, path)


def fetch(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["commit"] != COMMIT:
            raise ValueError("Raw manifest has a different IHP revision")
    else:
        manifest = {}
    if manifest.get("manifest_version") == 2:
        entries = manifest["files"]
    else:
        response = requests.get(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}",
                                params={"recursive": "1"}, timeout=60)
        response.raise_for_status()
        tree = response.json()
        if tree["truncated"]:
            raise ValueError("IHP tree listing was truncated")
        entries = []
        for item in tree["tree"]:
            name = item["path"]
            if item["type"] != "blob":
                continue
            if (name.startswith(DUT) and DC.fullmatch(Path(name).name)
                or name in ("LICENSE", f"{MEAS}/README.md")
                or name.startswith(f"{TECH}/verilog-a/")
                or re.fullmatch(rf"{TECH}/ngspice/models/(?:cornerMOShv|sg13g2_(?:moshv|svaricaphv)_\w+)\.lib", name)):
                entries.append({key: item[key] for key in ("path", "sha", "size")})
        if not any(item["path"].startswith(DUT) for item in entries):
            raise ValueError("No NMOS-HV measurement files matched")

    def download(entry):
        name = entry["path"]
        path = raw / name
        if path.exists():
            data = path.read_bytes()
        else:
            response = requests.get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}",
                                    timeout=60)
            response.raise_for_status()
            data = response.content
        actual = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != entry["sha"] or len(data) != entry["size"]:
            raise ValueError(f"Git blob integrity check failed for {name}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return dict(entry, sha256=sha256(data).hexdigest())

    with ThreadPoolExecutor(max_workers=12) as pool:
        files = list(pool.map(download, entries))
    write_json(manifest_path, dict(manifest_version=2, repository=REPO, commit=COMMIT, files=files))
    return sorted((raw / DUT).glob("*.mdm"))


def spice_number(string):
    match = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([fpunmk]?)", string.strip())
    if match is None:
        raise ValueError(f"Unrecognized IC-CAP numeric value {string!r}")
    number, suffix = match.groups()
    return float(number) * {"": 1, "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6,
                            "m": 1e-3, "k": 1e3}[suffix]


def parse(path):
    match = DC.fullmatch(path.name)
    dut, setup = match.groups()
    content = path.read_text(encoding="ascii")
    header, body = content.split("END_HEADER", 1)
    metadata = dict(re.findall(r'^\s*([\w.]+)\s+"([^"]*)"\s*$', header, flags=re.M))
    settings = {name.lower(): spice_number(metadata[f"MAIN.{name}"]) for name in DEVICE_PARAMS}
    w, l = (spice_number(metadata[f"MAIN.{name}"]) for name in ("W", "L"))
    filename_dims = [float(x[1:].replace("u", ".")) * 1e-6 for x in dut.split("_")[:2]]
    if not np.allclose([w, l], filename_dims, rtol=1e-12, atol=0):
        raise ValueError(f"Header geometry differs from filename in {path.name}")
    if not all(re.search(rf"^\s*{p}\s+V\s+\w+\s+GROUND\s", header, flags=re.M)
               for p in ("vg", "vd", "vb", "vs")) or not re.search(r"^\s*id\s+I\s+D\s+GROUND\s", header, flags=re.M):
        raise ValueError(f"Unexpected terminal references in {path.name}")
    # Canonicalize the decimal bias grid to 1 pV. Measurements retain their signed values.
    common = dict(w_m=round(w, 15), l_m=round(l, 15), temp_c=float(metadata["TEMP"]),
                  dut=dut, setup=setup, source_file=path.name, **settings)
    for sweep, block in enumerate(re.findall(r"BEGIN_DB(.*?)END_DB", body, flags=re.S)):
        fixed = {}
        columns = None
        for line in block.splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "ICCAP_VAR":
                fixed[fields[1]] = spice_number(fields[2])
            elif fields[0].startswith("#"):
                columns = line.strip().lstrip("#").split()
            else:
                if columns is None:
                    raise ValueError(f"Missing columns in {path.name}")
                values = fixed | dict(zip(columns, map(float, fields), strict=True))
                yield dict(common, sweep=sweep, vgs_v=round(values["vg"] - values["vs"], 12),
                           vds_v=round(values["vd"] - values["vs"], 12),
                           vbs_v=round(values["vb"] - values["vs"], 12), id_a=values["id"])


def prepare(root):
    paths = fetch(root)
    frame = pd.DataFrame(row for path in paths for row in parse(path))
    if frame.empty:
        raise ValueError("No measured records parsed")
    raw_count = len(frame)
    valid = np.isfinite(frame[FEATURES + [TARGET]]).all(axis=1)
    clean = frame.loc[valid].copy()
    conditions = clean.groupby(["temp_c", "nf", "m", "nrd", "nrs", "sa", "sb", "sd",
                                "sc", "sca", "scb", "scc", "ldrift1", "ldrift2"]).size()
    if clean["temp_c"].nunique() != 1 or (clean["temp_c"] != 27).any():
        raise ValueError(f"Inconsistent nominal temperature: {conditions}")
    if len(conditions) != 1 or not ((clean["nf"] == 1) & (clean["m"] == 1)).all():
        raise ValueError(f"Inconsistent device setup: {conditions}")
    # An exact copy inside a source sweep is redundant. Keep independent sweep observations.
    rows = clean.drop_duplicates(subset=["source_file", "sweep", *FEATURES, TARGET]).copy()
    if (rows["vds_v"] < 0).any() or (rows["vbs_v"] > 0).any():
        raise ValueError("Unexpected drain/body bias polarity")
    on = rows[(rows["vds_v"] >= 0.1) & (rows["vgs_v"] >= 2) & (rows["vbs_v"] == 0)]
    if on.empty or (on[TARGET] <= 0).any():
        raise ValueError("Forward-on drain current sign check failed")
    if rows.groupby(["w_m", "l_m"])[["ad", "as", "pd", "ps"]].nunique().max().max() > 1:
        raise ValueError("Junction geometry differs at identical W/L")
    rows.insert(0, "row_id", np.arange(len(rows)))
    out = root / "processed"
    out.mkdir(exist_ok=True)
    rows.to_csv(out / "measurements.csv", index=False, float_format="%.17g")
    geom = rows.groupby(["w_m", "l_m"]).agg(points=(TARGET, "size"), duts=("dut", "nunique"))
    geom.to_csv(out / "geometries.csv")
    operating = rows.groupby(FEATURES, sort=False).size()
    q = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    meta = dict(commit=COMMIT, files=len(paths), raw_points=raw_count, invalid_points=int((~valid).sum()),
                exact_within_sweep_duplicates=int(len(clean) - len(rows)), points=len(rows),
                unique_operating_points=len(operating), repeated_operating_groups=int((operating > 1).sum()),
                geometries=len(geom), temperature_c=27, filename_temperature="300K",
                setup_counts=rows.groupby("setup").size().to_dict(),
                device_configuration={k: float(rows[k].iloc[0]) for k in map(str.lower, DEVICE_PARAMS)
                                      if k not in ("ad", "as", "pd", "ps")},
                units=dict(vgs_v="V", vds_v="V", vbs_v="V", w_m="m", l_m="m", id_a="A"),
                ranges={k: [float(rows[k].min()), float(rows[k].max())] for k in [*FEATURES, TARGET]},
                voltage_levels={k: int(rows[k].nunique()) for k in FEATURES[:3]},
                negative_currents=int((rows[TARGET] < 0).sum()), zero_currents=int((rows[TARGET] == 0).sum()),
                current_quantiles_a={str(x): float(rows[TARGET].quantile(x)) for x in q},
                csv_sha256=sha256((out / "measurements.csv").read_bytes()).hexdigest())
    write_json(out / "metadata.json", meta)
    return meta


def scaling(x):
    minimum, maximum = x.min(axis=0), x.max(axis=0)
    span = maximum - minimum
    return minimum, np.where(span == 0, 1., span)


def normalize(x, minimum, span):
    return 2 * (x - minimum) / span - 1


def make_split(frame, experiment, seed):
    entire = np.arange(len(frame))
    domain = entire
    parts = {}
    info = dict(experiment=experiment, seed=seed)
    if experiment in ("vgs", "vds"):
        axis = experiment + "_v"
        values = np.sort(frame[axis].unique())
        reserved = values[-math.ceil(len(values) * .2):]
        mask = frame[axis].isin(reserved).to_numpy()
        domain, parts["extra"] = entire[~mask], entire[mask]
        info["reserved_distinct_values_v"] = reserved.tolist()
    columns = FEATURES[3:] if experiment == "geometry" else FEATURES
    _, group = np.unique(frame.iloc[domain][columns].to_numpy(), axis=0, return_inverse=True)
    groups = np.random.default_rng(seed).permutation(group.max() + 1)
    first, second = round(.70 * len(groups)), round(.85 * len(groups))
    partition = np.empty(len(groups), dtype=np.int8)
    for code, ids in enumerate(np.split(groups, (first, second))):
        partition[ids] = code
    for code, name in enumerate(("train", "val", "test")):
        parts[name] = domain[partition[group] == code]
    if experiment in ("vgs", "vds"):
        train, test, extra = (frame.iloc[parts[name]][axis] for name in ("train", "test", "extra"))
        if not (extra.min() > train.max() >= test.max() and train.min() <= test.min()):
            raise ValueError(f"{axis} split in-domain/extrapolation bounds failed for seed {seed}")
        info.update(boundary_v=float(train.max()), train_span_v=float(train.max() - train.min()))
    if experiment == "geometry":
        geom = frame[FEATURES[3:]].to_numpy() * 1e6
        hull = ConvexHull(np.unique(geom[parts["train"]], axis=0))
        outside = np.any(geom[parts["test"]] @ hull.equations[:, :-1].T + hull.equations[:, -1] > 1e-9, axis=1)
        parts["geometry_inside"] = parts["test"][~outside]
        parts["geometry_outside"] = parts["test"][outside]
        info["geometry_domain"] = "convex hull of training (W, L) in micrometres"
    train = frame.iloc[parts["train"]]
    xmin, xspan = scaling(train[FEATURES].to_numpy())
    ymin, yspan = scaling(train[TARGET].to_numpy())
    magnitude = np.abs(train[TARGET].to_numpy())
    # First percentile of nonzero absolute training current, shared across models in the split.
    threshold = np.quantile(magnitude[magnitude > 0], .01)
    info.update(xmin=xmin.tolist(), xspan=xspan.tolist(), ymin=float(ymin), yspan=float(yspan),
                current_threshold_a=float(threshold), counts={key: len(ids) for key, ids in parts.items()})
    return parts, info


def write_splits(root, frame):
    out = root / "splits"
    out.mkdir(exist_ok=True)
    for experiment in SETS:
        for seed in range(25):
            target = out / f"{experiment}_{seed:02d}"
            parts, info = make_split(frame, experiment, seed)
            np.savez_compressed(target.with_suffix(".npz"), **parts)
            write_json(target.with_suffix(".json"), info)


def read_frame(root):
    return pd.read_csv(root / "processed/measurements.csv", float_precision="round_trip")
