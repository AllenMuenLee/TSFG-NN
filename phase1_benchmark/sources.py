"""Fetch and fingerprint the pinned benchmark inputs."""

import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from time import sleep

import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
KAN = "70b255e4c0d9ba1504c273c8f7982d1cc7ef9a88"
SRBENCH = "e5ded4715ed5721703353d3500a2fdb99004faf1"
PMLB = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
AG = "555590db4219b1243abb1918effd6a7425a2d75f"
EXCLUDED = {"feynman_test_10", "feynman_I_26_2", "feynman_I_30_5"}
RAW = "https://raw.githubusercontent.com"
MEDIA = "https://media.githubusercontent.com/media"
PMLB_URL = f"EpistasisLab/pmlb/{PMLB}/datasets"
CLASS_FILES = {
    "beans.zip": "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip",
    "mnist.npz": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
    "ag_train.csv": f"{RAW}/mhjabreel/CharCnn_Keras/{AG}/data/ag_news_csv/train.csv",
    "ag_test.csv": f"{RAW}/mhjabreel/CharCnn_Keras/{AG}/data/ag_news_csv/test.csv",
    "speech.tar.gz": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
}
CLASS_SHA256 = {
    "beans.zip": "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f",
    "mnist.npz": "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    "ag_train.csv": "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e",
    "ag_test.csv": "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699",
    "speech.tar.gz": "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58",
}


def download(relative, url):
    path = CACHE / relative
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            temporary.replace(path)
            return path
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(attempt + 1)


def checkout_kan():
    path = CACHE / "kan"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(path)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "fetch",
                "--depth=1",
                "https://github.com/yu-rp/KANbeFair",
                KAN,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(path), "checkout", "--detach", KAN], check=True
        )
    revision = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    )
    if revision.strip() != KAN or subprocess.check_output(
        ["git", "-C", str(path), "diff", "HEAD", "--", "src"], text=True
    ):
        raise ValueError("KANbeFair checkout differs from the pinned source")


def sr_inventory():
    path = download(
        "srbench_inventory.csv",
        f"{RAW}/cavalab/srbench/{SRBENCH}/docs/csv/datasets_info.csv",
    )
    with path.open(encoding="utf-8", newline="") as stream:
        candidates = [
            row
            for row in csv.DictReader(stream)
            if row["Group"] in {"feynman", "strogatz"}
        ]
    included = [row for row in candidates if row["name"] not in EXCLUDED]
    assert Counter(row["Group"] for row in included) == {"feynman": 116, "strogatz": 14}
    assert len({row["name"] for row in included}) == 130 and len(candidates) == 133
    return included


def metadata(name):
    return download(f"pmlb/{name}.yaml", f"{RAW}/{PMLB_URL}/{name}/metadata.yaml")


def pmlb_rows(name):
    return download(f"pmlb/{name}.tsv.gz", f"{MEDIA}/{PMLB_URL}/{name}/{name}.tsv.gz")


def prepare():
    checkout_kan()
    inventory = sr_inventory()
    with ThreadPoolExecutor(12) as pool:
        work = [pool.submit(metadata, row["name"]) for row in inventory]
        work += [
            pool.submit(pmlb_rows, row["name"])
            for row in inventory
            if row["Group"] == "strogatz"
        ]
        work += [
            pool.submit(download, filename, url)
            for filename, url in CLASS_FILES.items()
        ]
        paths = [future.result() for future in work]
    paths.append(CACHE / "srbench_inventory.csv")
    paths += list((CACHE / "kan" / "src" / "models").rglob("*.py"))
    paths.append(CACHE / "kan" / "src" / "data" / "special.py")
    hashes = {}
    for path in paths:
        with path.open("rb") as stream:
            hashes[path.relative_to(CACHE).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    for filename, fingerprint in CLASS_SHA256.items():
        if hashes[filename] != fingerprint:
            raise ValueError(f"Classification archive fingerprint mismatch: {filename}")
    (CACHE / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    prepare()
