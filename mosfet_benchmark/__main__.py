"""Dataset preparation, physics simulation, resumable run orchestration and reporting."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback

from filelock import FileLock
import pandas as pd
import psutil

from .data import SETS, prepare, read_frame, write_json, write_splits


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "artifacts")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    psp = sub.add_parser("psp")
    psp.add_argument("--ngspice", default="ngspice")
    psp.add_argument("--wsl")
    psp.add_argument("--workers", type=int, default=4)
    for command in ("smoke", "run"):
        run = sub.add_parser(command)
        run.add_argument("--workers", type=int, default=1)
        run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    report = sub.add_parser("report")
    report.add_argument("--stage", choices=("smoke", "full"), default="full")
    return parser.parse_args()


def gitless_source_hashes():
    here = Path(__file__).parent
    paths = [*here.glob("*.py"), here.parent / "classical_nn.py", here.parent / "taylor_hyper_nn.py",
             here.parent / "benchmark.py"]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths if p.name != "report.py"}


def execute(root, args):
    import torch
    from .fit import DISTANCE_BINS, GAN_PROTOCOL, PROTOCOL, initialize, run_job
    from .models import NEURAL, PHYSICAL, parameter_rows

    stage = "smoke" if args.action == "smoke" else "full"
    target = root / stage
    target.mkdir(parents=True, exist_ok=True)
    experiment_sets, seeds = SETS, range(1 if stage == "smoke" else 25)
    epochs = 1 if stage == "smoke" else PROTOCOL["max_epochs"]
    if args.device == "cuda" and (args.workers != 1 or not torch.cuda.is_available()):
        raise ValueError("CUDA requires one worker and an available CUDA device")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    process = psutil.Process()
    available = process.cpu_affinity() if hasattr(process, "cpu_affinity") else []
    if len(available) >= 2:
        # Windows enumerates the logical processors on performance cores first on this host.
        reserved = available[0]
        os.environ["MOSFET_LATENCY_CPU"] = str(reserved)
        available = [cpu for cpu in available if cpu not in available[:2]] or available[1:]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    versions = {pkg: importlib.metadata.version(pkg) for pkg in
                ("torch", "numpy", "pandas", "scipy", "matplotlib", "pykan", "psutil", "filelock", "requests")}
    config = dict(stage=stage, planned_neural_runs=len(NEURAL)*len(experiment_sets)*len(seeds),
                  planned_physical_evaluations=len(PHYSICAL)*len(experiment_sets)*len(seeds),
                  protocol=PROTOCOL | {"max_epochs": epochs}, gan=GAN_PROTOCOL | {"epochs": 1 if stage == "smoke" else GAN_PROTOCOL["epochs"]},
                  sets=experiment_sets, seeds=list(seeds), models=NEURAL + PHYSICAL, device=args.device,
                  python=platform.python_version(), system=platform.platform(), processor=platform.processor(),
                  latency_cpu=os.environ.get("MOSFET_LATENCY_CPU"), libraries=versions,
                  distance_bins=[float(x) for x in DISTANCE_BINS[:-1]] + ["infinity"],
                  source_sha256=gitless_source_hashes(),
                  dataset_sha256=sha256((root / "processed/measurements.csv").read_bytes()).hexdigest(),
                  splits_sha256=sha256("".join(sha256(p.read_bytes()).hexdigest()
                                               for p in sorted((root / "splits").glob("*"))).encode()).hexdigest())
    config_path = target / "config.json"
    if config_path.exists():
        prior = json.loads(config_path.read_text(encoding="utf-8"))
        if json.loads(json.dumps(config)) != prior:
            raise ValueError(f"Existing {stage} configuration differs. Use a new --root or restore the original settings.")
    else:
        write_json(config_path, config)
    params = parameter_rows()
    write_json(target / "parameters.json", params)
    pd.DataFrame(params).to_csv(target / "parameters.csv", index=False)
    jobs = []
    completed = 0
    for seed, experiment, key in product(seeds, experiment_sets, PHYSICAL + NEURAL):
        file = target / "runs" / experiment / f"{seed:02d}" / key / "result.json"
        if file.exists():
            previous = json.loads(file.read_text(encoding="utf-8"))
            if not (key == "psp" and previous["status"] == "unavailable" and
                    (root / "physical/psp_predictions.csv").exists()):
                completed += 1
                continue
            file.unlink()
        jobs.append((stage, experiment, seed, key, args.device, epochs))
    print(f"{stage}: {completed} terminal results kept, {len(jobs)} scheduled", flush=True)
    if not jobs:
        return
    # Physics runs are short and their outputs are independent of neural
    # fitting. Complete them first while every worker slot is available.
    jobs.sort(key=lambda job: job[3] not in PHYSICAL)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(root, available)) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for index, work in enumerate(as_completed(futures), completed + 1):
            exp, seed, model, status = work.result()
            print(f"{index}/{len(jobs)+completed}  {exp:8s}  seed={seed:02d}  {model:20s}  {status}", flush=True)


def main():
    args = options()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        result = prepare(root)
        write_splits(root, read_frame(root))
        print(json.dumps(result, indent=2))
    elif args.action == "psp":
        from .physics import run_psp
        try:
            print(json.dumps(run_psp(root, args.ngspice, args.wsl, args.workers), indent=2))
        except Exception as error:
            path = root / "physical"
            path.mkdir(exist_ok=True)
            write_json(path / "psp_error.json", dict(error=str(error), traceback=traceback.format_exc()))
            raise
    elif args.action == "report":
        from .report import generate
        generate(root, args.stage)
    else:
        with FileLock(root / f".{args.action}.lock", timeout=0):
            execute(root, args)


if __name__ == "__main__":
    main()
