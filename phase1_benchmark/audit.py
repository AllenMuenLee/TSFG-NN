"""Compare the published equations with PMLB reference rows."""

from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from itertools import islice
import io

import numpy as np
import requests

from .math_data import tasks, targets
from .sources import CACHE, MEDIA, PMLB_URL
from .training import write_json


def reference_rows(task):
    if task.fixed is not None:
        return task.fixed
    url = f"{MEDIA}/{PMLB_URL}/{task.name}/{task.name}.tsv.gz"
    path = CACHE / "reference" / f"{task.name}.tsv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            with io.TextIOWrapper(
                gzip.GzipFile(fileobj=response.raw), encoding="utf-8"
            ) as stream:
                text = "".join(islice(stream, 129))
        path.write_text(text, encoding="utf-8")
    with path.open(encoding="utf-8") as stream:
        header = next(csv.reader(stream, delimiter="\t"))
        columns = [header.index(v) for v in (*task.variables, "target")]
        rows = np.loadtxt(stream, delimiter="\t", usecols=columns, ndmin=2)
    assert len(rows) == 128
    return rows


def verify(task):
    rows = reference_rows(task)
    inputs, reference = rows[:, :-1], rows[:, -1]
    actual = targets(task, inputs).ravel()
    discrepancies = ~np.isclose(actual, reference, rtol=5e-7, atol=1e-9)
    max_error = float(np.max(np.abs(actual - reference)))
    return dict(
        dataset=task.name,
        compared=len(rows),
        mismatches=int(discrepancies.sum()),
        maximum_absolute_difference=max_error,
    )


def audit():
    with ThreadPoolExecutor(12) as pool:
        rows = list(
            pool.map(
                verify, (task for task in tasks().values() if task.group != "kanbefair")
            )
        )
    write_json(CACHE / "equation_reference_audit.json", rows)
    for row in rows:
        if row["mismatches"]:
            print(row, flush=True)


if __name__ == "__main__":
    audit()
