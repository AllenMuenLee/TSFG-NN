"""Ground-truth targets and paired mathematical partitions."""

from dataclasses import dataclass
from functools import lru_cache
import ast
import csv
import gzip
from itertools import permutations
import re

import numpy as np
from scipy import special
import sympy as sp
import yaml

from .sources import KAN, PMLB, metadata, pmlb_rows, sr_inventory

SIZES = {"train": 5000, "validation": 1000, "in_domain": 2000}
TRAIN_TEST_SIZES = {"train": 6400, "in_domain": 1600}
ROUND_ONE_SIZES = {"train": 1000, "validation": 200, "in_domain": 500}
EXTRA_SIZE = 2000
SPECIAL_SOURCE = f"https://github.com/yu-rp/KANbeFair/blob/{KAN}/src/data/special.py"


@dataclass
class MathTask:
    name: str
    group: str
    variables: tuple
    equation: str
    bounds: tuple | None
    distribution: str
    valid_domain: str
    source: str
    evaluate: object
    fixed: np.ndarray | None = None
    expression: object = None
    duplicate_of: str | None = None


def elliptic(kind, x):
    phi, m = x.T
    ordinary = m <= 1
    f = special.ellipkinc if kind == "F" else special.ellipeinc
    y = np.full(len(phi), np.nan)
    y[ordinary] = f(phi[ordinary], m[ordinary])
    # The defining real integral can exist for m > 1 even when SciPy's
    # direct evaluator returns NaN. Use the reciprocal-parameter identity.
    candidate = np.flatnonzero(~ordinary)
    real = candidate[np.abs(phi[candidate]) <= np.arcsin(1 / np.sqrt(m[candidate]))]
    root = np.sqrt(m[real])
    beta = np.arcsin(root * np.sin(phi[real]))
    inverse = 1 / m[real]
    first = special.ellipkinc(beta, inverse) / root
    y[real] = (
        first
        if kind == "F"
        else root * special.ellipeinc(beta, inverse) + (1 - m[real]) * first
    )
    return y


def bessel_derivative(kind, x):
    order, argument = x.T
    return np.where(argument > 0, kind(order, argument), np.nan)


def zonal(degree, x):
    # The paper's targets have m=0 and are independent of azimuth. The
    # real expression is defined for every real angle, periodically.
    return np.sqrt((2 * degree + 1) / (4 * np.pi)) * special.eval_legendre(
        degree, np.cos(x[:, 1])
    )


def special_tasks():
    elliptic_domain = "Real integration path from 0 to phi requires 1-m*sin(t)^2 >= 0; F excludes nonintegrable singularities."
    bessel_domain = "z>0 for continuously sampled real order v; integer-order negative-z exceptions have zero sampling measure."
    rows = [
        (
            "ellipeinc",
            ("phi", "m"),
            "integral[0,phi] sqrt(1-m*sin(t)^2) dt",
            elliptic_domain,
            lambda x: elliptic("E", x),
        ),
        (
            "ellipkinc",
            ("phi", "m"),
            "integral[0,phi] 1/sqrt(1-m*sin(t)^2) dt",
            elliptic_domain,
            lambda x: elliptic("F", x),
        ),
        (
            "iv",
            ("v", "z"),
            "d I_v(z)/dz",
            bessel_domain,
            lambda x: bessel_derivative(special.ivp, x),
        ),
        (
            "jv",
            ("v", "z"),
            "d J_v(z)/dz",
            bessel_domain,
            lambda x: bessel_derivative(special.jvp, x),
        ),
        (
            "lpmv0",
            ("v", "z"),
            "P_v(z)",
            "Real v and -1<z<1 (endpoint limits may exist).",
            lambda x: special.lpmv(0, *x.T),
        ),
        (
            "lpmv1",
            ("v", "z"),
            "-sqrt(1-z^2) * d P_v(z)/dz",
            "Real v and -1<z<1 (endpoint limits may exist).",
            lambda x: special.lpmv(1, *x.T),
        ),
        (
            "sphharm01",
            ("theta", "phi"),
            "sqrt(3/(4*pi))*cos(phi)",
            "Real angles under the periodic zonal harmonic formula.",
            lambda x: zonal(1, x),
        ),
        (
            "sphharm02",
            ("theta", "phi"),
            "sqrt(5/(4*pi))*(3*cos(phi)^2-1)/2",
            "Real angles under the periodic zonal harmonic formula.",
            lambda x: zonal(2, x),
        ),
    ]
    return [
        MathTask(
            f"Special_{name}",
            "kanbefair",
            variables,
            equation,
            ((0.0, 1.0), (0.0, 1.0)),
            "Independent uniform [0,1) per variable, as in KANbeFair",
            domain,
            SPECIAL_SOURCE,
            fn,
        )
        for name, variables, equation, domain, fn in rows
    ]


NUMPY_FUNCTIONS = {
    name: getattr(np, name)
    for name in (
        "exp",
        "sin",
        "cos",
        "tan",
        "tanh",
        "sinh",
        "cosh",
        "log",
        "sqrt",
        "arcsin",
        "arccos",
        "arctan",
        "absolute",
    )
}
NUMPY_FUNCTIONS.update(
    asin=np.arcsin,
    acos=np.arccos,
    atan=np.arctan,
    abs=np.abs,
    cot=lambda x: 1 / np.tan(x),
    ln=np.log,
    pi=np.pi,
    e=np.e,
)
AST_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def compile_equation(rhs, variables):
    tree = ast.parse(rhs.replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if (
            not isinstance(node, AST_TYPES)
            or isinstance(node, ast.Name)
            and node.id not in (*variables, *NUMPY_FUNCTIONS)
        ):
            raise ValueError(f"Unsupported expression {rhs}")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name) or node.func.id not in NUMPY_FUNCTIONS
        ):
            raise ValueError(f"Unsupported function in {rhs}")
    code = compile(tree, "<published equation>", "eval")

    def evaluate(x):
        return eval(
            code,
            {"__builtins__": {}},
            NUMPY_FUNCTIONS | dict(zip(variables, x.T, strict=True)),
        )

    symbolic = {name: sp.Symbol(name, real=True) for name in variables}
    symbolic.update(
        pi=sp.pi,
        e=sp.E,
        asin=sp.asin,
        acos=sp.acos,
        atan=sp.atan,
        arcsin=sp.asin,
        arccos=sp.acos,
        arctan=sp.atan,
        abs=sp.Abs,
        absolute=sp.Abs,
    )
    return evaluate, sp.sympify(rhs, locals=symbolic)


def domain_description(expression):
    constraints = set()
    for term in sp.preorder_traversal(expression):
        if term.func == sp.log:
            constraints.add(f"{term.args[0]} > 0")
        if term.func in (sp.asin, sp.acos):
            constraints.add(f"abs({term.args[0]}) <= 1")
        if term.func in (sp.tan, sp.cot):
            constraints.add(
                f"{'cos' if term.func == sp.tan else 'sin'}({term.args[0]}) != 0"
            )
        if term.is_Pow:
            base, power = term.args
            if power.is_negative:
                constraints.add(f"{base} != 0")
            if not power.is_integer and not base.is_positive:
                inequality = ">" if power.is_negative or power.free_symbols else ">="
                constraints.add(f"{base} {inequality} 0")
    return (
        "; ".join(sorted(constraints)) or "All real inputs to the documented equation."
    )


def load_rows(name, path, variables):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"))
        if set(header) != {*variables, "target"}:
            raise ValueError(
                f"{name} metadata columns {variables} differ from file columns {header}"
            )
        return np.loadtxt(
            stream,
            delimiter="\t",
            usecols=[header.index(v) for v in (*variables, "target")],
            ndmin=2,
        )


@lru_cache(maxsize=1)
def tasks():
    result = special_tasks()
    for row in sorted(sr_inventory(), key=lambda item: (item["Group"], item["name"])):
        name, group = row["name"], row["Group"]
        info = yaml.safe_load(metadata(name).read_text(encoding="utf-8"))
        variables = tuple(str(item["name"]) for item in info["features"])
        # SRBench's inventory includes the target in nfeatures.
        assert len(variables) + 1 == int(row["nfeatures"]), name
        (equation,) = (
            line.strip() for line in info["description"].splitlines() if "=" in line
        )
        evaluate, expression = compile_equation(
            equation.split("=", 1)[1].strip(), variables
        )
        source = f"https://github.com/EpistasisLab/pmlb/tree/{PMLB}/datasets/{name}"
        fixed = None
        if group == "strogatz":
            fixed = load_rows(name, pmlb_rows(name), variables)
            assert len(fixed) == int(row["nsamples"])
            bounds = None
            distribution = "Fixed joint state samples from Simulink trajectories within stable basins."
        else:
            ranges = {
                key: tuple(map(float, pair.split(",")))
                for key, pair in re.findall(
                    r"^\s*(\S+) in \[([^\]]+)\]", info["description"], re.M
                )
            }
            bounds = tuple(ranges[v] for v in variables)
            distribution = "Independent uniform per documented Feynman variable range."
        result.append(
            MathTask(
                name,
                group,
                variables,
                equation,
                bounds,
                distribution,
                domain_description(expression),
                source,
                evaluate,
                fixed,
                expression,
            )
        )
    find_duplicates(result)
    return {task.name: task for task in result}


def find_duplicates(tasks):
    """Verify equal expressions under renaming, including identical fixed designs."""
    seen = {}
    probe = sp.Symbol("probe", real=True)
    for task in tasks:
        if task.expression is None:
            continue
        variables = tuple(sp.Symbol(v, real=True) for v in task.variables)
        positions = tuple(sp.Symbol(f"z{i}", real=True) for i in range(len(variables)))
        expression = task.expression.xreplace(
            dict(zip(variables, positions, strict=True))
        )
        fixed_key = None if task.fixed is None else task.fixed[:, :-1].tobytes()
        diagonal = expression.xreplace(dict.fromkeys(positions, probe))
        key = (
            len(variables),
            diagonal,
            tuple(sorted(task.bounds)) if task.bounds else None,
            fixed_key,
        )
        for previous, previous_expression, previous_bounds in seen.get(key, []):
            orders = (
                permutations(range(len(variables)))
                if task.bounds
                else [tuple(range(len(variables)))]
            )
            for order in orders:
                if (
                    task.bounds
                    and tuple(task.bounds[i] for i in order) != previous_bounds
                ):
                    continue
                rename = {positions[i]: positions[j] for j, i in enumerate(order)}
                if expression.xreplace(rename) == previous_expression:
                    task.duplicate_of = previous
                    break
            if task.duplicate_of:
                break
        if not task.duplicate_of:
            seen.setdefault(key, []).append((task.name, expression, task.bounds))


def targets(task, x):
    with np.errstate(all="ignore"):
        y = np.asarray(task.evaluate(x), dtype=np.float64)
    return np.broadcast_to(y, (len(x),)).reshape(-1, 1)


def sample(task, bounds, size, rng):
    low, high = np.array(bounds).T
    remaining, accepted_x, accepted_y = size, [], []
    total = 0
    for _ in range(64):
        x = rng.uniform(low, high, size=(max(2048, remaining), len(low)))
        y = targets(task, x)
        valid = np.isfinite(y).all(axis=1)
        total += len(x)
        take = min(remaining, int(valid.sum()))
        accepted_x.append(x[valid][:take])
        accepted_y.append(y[valid][:take])
        remaining -= take
        if remaining == 0:
            return (np.concatenate(accepted_x), np.concatenate(accepted_y)), None
        if take == 0 and total >= 16384 and remaining == size:
            break
    return (
        None,
        f"Only {size - remaining}/{size} real finite float64 targets after {total} proposals.",
    )


def extrapolation(task, bounds, seed):
    low, high = np.array(bounds).T
    width = high - low
    dimensions = len(width)
    singles = [
        tuple(direction if i == j else 0 for i in range(dimensions))
        for j in range(dimensions)
        for direction in (-1, 1)
    ]
    evaluated = {}

    def generate(directions, kind):
        index = len(evaluated)
        domain = tuple(
            tuple(pair)
            for pair in np.column_stack(
                (
                    np.select(
                        [np.array(directions) < 0, np.array(directions) > 0],
                        [low - 3 * width, high + 2 * width],
                        low,
                    ),
                    np.select(
                        [np.array(directions) < 0, np.array(directions) > 0],
                        [low - 2 * width, high + 3 * width],
                        high,
                    ),
                )
            )
        )
        labels = {0: "id", -1: "lower", 1: "upper"}
        label = kind + "_" + "_".join(labels[d] for d in directions)
        if any(d and w <= 0 for d, w in zip(directions, width, strict=True)):
            values, reason = (
                None,
                "At least one extrapolated coordinate has zero training width.",
            )
        else:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 83, index]))
            values, reason = sample(task, domain, EXTRA_SIZE, rng)
        evaluated[directions] = (
            label,
            values,
            dict(
                domain=label,
                kind=kind,
                directions=directions,
                intervals=domain,
                available=values is not None,
                reason=reason,
            ),
        )

    for directions in singles:
        generate(directions, "single")
    if dimensions > 1:
        prefer_lower, prefer_upper = [], []
        for i in range(dimensions):
            lower = evaluated[singles[2 * i]][1] is not None
            upper = evaluated[singles[2 * i + 1]][1] is not None
            prefer_lower.append(1 if upper and not lower else -1)
            prefer_upper.append(-1 if lower and not upper else 1)
        alternating = tuple((-1) ** i for i in range(dimensions))
        combinations = [
            (-1,) * dimensions,
            (1,) * dimensions,
            tuple(prefer_lower),
            tuple(prefer_upper),
        ]
        if dimensions > 2:
            combinations.extend((alternating, tuple(-d for d in alternating)))
        for directions in dict.fromkeys(combinations):
            generate(directions, "simultaneous")
    return (
        {name: values for name, values, _ in evaluated.values() if values is not None},
        [row for _, _, row in evaluated.values()],
    )


def math_splits(task, seed, *, validation_only=False, train_test=False, sizes=None):
    if validation_only and train_test:
        raise ValueError("A train/test split has no validation partition")
    if sizes is None:
        sizes = TRAIN_TEST_SIZES if train_test else SIZES
    names = ("train", "validation") if validation_only else tuple(sizes)
    indices = None
    domain_rows = []
    if task.fixed is None:
        splits = {}
        bounds = task.bounds
        for index, name in enumerate(names):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 43, index]))
            values, reason = sample(task, bounds, sizes[name], rng)
            if reason:
                raise ValueError(f"{task.name}/{name}: {reason}")
            splits[name] = values
    else:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 43]))
        order = rng.permutation(len(task.fixed))
        fractions = (0.80,) if train_test else (0.70, 0.85)
        cutoffs = tuple(round(fraction * len(order)) for fraction in fractions)
        indices = dict(zip(names, np.split(order, cutoffs), strict=not validation_only))
        x = task.fixed[:, :-1]
        splits = {
            name: (x[ind], targets(task, x[ind])) for name, ind in indices.items()
        }
        train = splits["train"][0]
        bounds = tuple(zip(train.min(axis=0), train.max(axis=0), strict=True))
    if not validation_only:
        extra, domain_rows = extrapolation(task, bounds, seed)
        splits.update(extra)
    return splits, indices, bounds, domain_rows
