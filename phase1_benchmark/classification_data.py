"""Official classification partitions and raw-input formatting."""

import csv
from functools import lru_cache
import io
import json
from pathlib import PurePosixPath
import tarfile
import wave
import zipfile

import numpy as np
from scipy.io import arff

from .sources import CACHE, CLASS_FILES, download
from .training import write_json

TEXT_SIZE = 512
WAVE_SIZE = 16_000
SPEECH_COUNTS = {"train": 84_843, "validation": 9_981, "test": 11_005}
CLASS_TASKS = {
    "dry_bean": (
        16,
        7,
        "UCI ARFF numeric columns in source order; stratified 70/15/15 per seed.",
    ),
    "mnist": (
        784,
        10,
        "Flattened unscaled uint8 pixels in row-major order; official test; 15% training holdout.",
    ),
    "ag_news": (
        TEXT_SIZE,
        4,
        "UTF-8 bytes of title, one space, and description; retain first 512 bytes and right-pad with zero; official test; 15% training holdout.",
    ),
    "speech_commands": (
        WAVE_SIZE,
        35,
        "Speech Commands v0.02 mono 16 kHz signed PCM16; first 16,000 samples and right zero-pad; exclude background noise; released train/validation/test lists.",
    ),
}
CLASS_SOURCES = {
    "dry_bean": "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset",
    "mnist": "https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data",
    "ag_news": "https://papers.nips.cc/paper_files/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html",
    "speech_commands": "https://arxiv.org/abs/1804.03209",
}


class IndexedRows:
    """NumPy indexing over a split without materializing its features."""

    def __init__(self, rows, indices):
        self.rows = rows
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, indices):
        return self.rows[self.indices[indices]]


def source(filename):
    return download(filename, CLASS_FILES[filename])


def stratified(labels, fractions, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 73]))
    partitions = [[] for _ in range(len(fractions) + 1)]
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        cuts = np.rint(np.cumsum(fractions) * len(indices)).astype(int)
        for partition, subset in zip(partitions, np.split(indices, cuts), strict=True):
            partition.extend(subset)
    return [rng.permutation(part) for part in partitions]


@lru_cache(maxsize=None)
def read_ag(split):
    target_size = 120_000 if split == "train" else 7_600
    features = np.zeros((target_size, TEXT_SIZE), dtype=np.uint8)
    labels = np.empty(target_size, dtype=np.int64)
    with source(f"ag_{split}.csv").open(encoding="utf-8", newline="") as stream:
        for index, (label, title, description) in enumerate(csv.reader(stream)):
            values = np.frombuffer(
                (title + " " + description).encode("utf-8")[:TEXT_SIZE], dtype=np.uint8
            )
            features[index, : len(values)] = values
            labels[index] = int(label) - 1
    assert index + 1 == target_size and set(labels) == set(range(4))
    return features, labels


def prepare_speech():
    manifest = CACHE / "speech_index.json"
    if manifest.exists():
        return
    temp = CACHE / "speech_waveforms.part.npy"
    PCM = np.lib.format.open_memmap(
        temp, mode="w+", dtype=np.int16, shape=(sum(SPEECH_COUNTS.values()), WAVE_SIZE)
    )
    files, lists = [], {}
    with tarfile.open(source("speech.tar.gz"), mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.name in {"validation_list.txt", "testing_list.txt"}:
                lists[path.name] = set(
                    archive.extractfile(member).read().decode().splitlines()
                )
            if path.suffix != ".wav" or path.parent.name == "_background_noise_":
                continue
            with wave.open(
                io.BytesIO(archive.extractfile(member).read()), "rb"
            ) as sample:
                assert (
                    sample.getsampwidth(),
                    sample.getnchannels(),
                    sample.getframerate(),
                ) == (2, 1, WAVE_SIZE)
                samples = np.frombuffer(sample.readframes(WAVE_SIZE), dtype="<i2")
                PCM[len(files), : len(samples)] = samples
            files.append(path.as_posix())
    PCM.flush()
    del PCM
    assert len(files) == len(set(files)) == sum(SPEECH_COUNTS.values())
    train, validation, test = [], [], []
    for i, filename in enumerate(files):
        subset = (
            validation
            if filename in lists["validation_list.txt"]
            else test
            if filename in lists["testing_list.txt"]
            else train
        )
        subset.append(i)
    assert not lists["validation_list.txt"] & lists["testing_list.txt"]
    assert (
        dict(train=len(train), validation=len(validation), test=len(test))
        == SPEECH_COUNTS
    )
    class_names = sorted({PurePosixPath(path).parent.name for path in files})
    target = {name: index for index, name in enumerate(class_names)}
    assert len(class_names) == 35
    temp.replace(CACHE / "speech_waveforms.npy")
    write_json(
        manifest,
        dict(
            files=files,
            classes=class_names,
            labels=[target[PurePosixPath(path).parent.name] for path in files],
            indices=dict(train=train, validation=validation, test=test),
        ),
    )


@lru_cache(maxsize=None)
def read_classification(task):
    if task == "dry_bean":
        with zipfile.ZipFile(source("beans.zip")) as archive:
            (name,) = [
                filename
                for filename in archive.namelist()
                if filename.endswith(".arff")
            ]
            data, _ = arff.loadarff(io.StringIO(archive.read(name).decode()))
        x = np.column_stack([data[name] for name in data.dtype.names[:-1]])
        labels, y = np.unique(data[data.dtype.names[-1]], return_inverse=True)
        assert x.shape == (13611, 16) and len(labels) == 7 and np.isfinite(x).all()
        return x, y, None, None, [x.decode() for x in labels], None
    if task == "mnist":
        with np.load(source("mnist.npz"), allow_pickle=False) as data:
            x, y, tx, ty = (
                data[key] for key in ("x_train", "y_train", "x_test", "y_test")
            )
        assert x.shape == (60000, 28, 28) and tx.shape == (10000, 28, 28)
        assert x.dtype == tx.dtype == np.uint8 and set(y) == set(ty) == set(range(10))
        return x.reshape(-1, 784), y, tx.reshape(-1, 784), ty, list(range(10)), None
    if task == "ag_news":
        x, y = read_ag("train")
        tx, ty = read_ag("test")
        return x, y, tx, ty, ["World", "Sports", "Business", "Sci/Tech"], None
    if task != "speech_commands":
        raise ValueError(task)
    prepare_speech()
    info = json.loads((CACHE / "speech_index.json").read_text(encoding="utf-8"))
    x = np.load(CACHE / "speech_waveforms.npy", mmap_mode="r", allow_pickle=False)
    assert x.shape == (sum(SPEECH_COUNTS.values()), WAVE_SIZE)
    return x, np.array(info["labels"]), None, None, info["classes"], info["indices"]


def classification_splits(task, seed):
    x, y, test_x, test_y, _, official = read_classification(task)
    if official is not None:
        indices = {key: np.array(ind, dtype=np.int64) for key, ind in official.items()}
    elif test_x is None:
        indices = dict(
            zip(
                ("train", "validation", "test"),
                stratified(y, (0.70, 0.15), seed),
                strict=True,
            )
        )
    else:
        indices = dict(
            zip(("train", "validation"), stratified(y, (0.85,), seed), strict=True)
        )
    splits = {name: (IndexedRows(x, ind), y[ind]) for name, ind in indices.items()}
    if test_x is not None:
        indices["test"] = np.arange(len(test_y))
        splits["test"] = test_x, test_y
    return splits, indices
