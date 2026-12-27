"""Run one AI Feynman search inside the container.

Reads /work/train.csv (inputs, then the target, no header) and
/work/settings.json, and writes /work/result.json.

AI Feynman writes its result only when it has finished, which can take hours.
A second thread therefore reads its list of candidate expressions while it
runs, keeps the most accurate one, and ends the search at the time limit or
when that candidate is exact.
"""

import json
import os
import threading
import time
from fractions import Fraction

import numpy as np
import sympy

from aifeynman import S_run_aifeynman as aif
from aifeynman.dimensionalAnalysis import dimensional_analysis

FOLDER = "/tmp/run/"
CHECK_SECONDS = 3.0
EXACT_NMSE = 1e-13
ALLOWED_FUNCTIONS = (sympy.sin, sympy.cos, sympy.log, sympy.exp)


def exact(power):
    return Fraction(float(power)).limit_denominator(12)


def monomial(powers):
    """Write a product of powers of the inputs."""
    factors = [
        "X_{}**({})".format(i, power)
        for i, power in enumerate(powers) if power != 0
    ]
    return "*".join(factors) if factors else "1"


def product(X, powers):
    return np.prod([X[:, i] ** float(p) for i, p in enumerate(powers)], axis=0)


def remove_units(X, y, units):
    """Rewrite y = f(X) as y = prefix * g(dimensionless products of X)."""
    names = [str(i) for i in range(X.shape[1])]
    table = {name: np.array(unit) for name, unit in zip(names, units[:-1])}
    table["y"] = np.array(units[-1])
    powers, basis = dimensional_analysis(names, "y", table)
    prefix = [exact(p) for p in np.ravel(powers)]
    groups = [[exact(p) for p in vector] for vector in basis]
    inputs = (
        np.column_stack([product(X, g) for g in groups]) if groups
        else np.empty((len(y), 0))
    )
    return (
        inputs, y / product(X, prefix), monomial(prefix),
        [monomial(g) for g in groups],
    )


class Monitor(threading.Thread):
    """Keeps the most accurate candidate and ends the process in time."""

    def __init__(self, X, y, prefix, names, limit):
        super().__init__(daemon=True)
        self.y, self.limit = y, limit
        self.symbols = sympy.symbols(
            ["X_{}".format(i) for i in range(X.shape[1])], positive=True
        )
        self.columns = list(X.T)
        lookup = {str(s): s for s in self.symbols}
        self.prefix = sympy.sympify(prefix, locals=lookup)
        self.inputs = {
            sympy.Symbol("x{}".format(i)): sympy.sympify(name, locals=lookup)
            for i, name in enumerate(names)
        }
        self.start_time = time.monotonic()
        self.seen = set()
        self.best = (np.inf, None)
        self.candidates = None
        self.lock = threading.Lock()

    def consider(self, text):
        if text in self.seen:
            return
        self.seen.add(text)
        try:
            inner = sympy.sympify(text)
            if any(
                not isinstance(f, ALLOWED_FUNCTIONS)
                for f in inner.atoms(sympy.Function)
            ):
                return
            whole = self.prefix * inner.xreplace(self.inputs)
            if not whole.free_symbols <= set(self.symbols):
                return
            values = sympy.lambdify(self.symbols, whole, "numpy")(
                *self.columns
            )
            with np.errstate(all="ignore"):
                nmse = np.mean((values - self.y) ** 2) / np.var(self.y)
        except Exception:
            # Some candidates are not real-valued functions of the inputs.
            return
        if np.isrealobj(nmse) and nmse < self.best[0]:
            self.best = (float(nmse), str(whole))

    def update(self):
        with self.lock:
            if self.candidates is not None:
                for point in list(self.candidates):
                    self.consider(str(point.data))

    def finish(self, reason):
        if self.best[1] is not None:
            with open("/work/result.part", "w") as file:
                json.dump({
                    "expression": self.best[1], "reason": reason,
                    "seconds": time.monotonic() - self.start_time,
                }, file)
            os.rename("/work/result.part", "/work/result.json")
        # Also ends the Fortran programs, because the container stops.
        os._exit(0)

    def run(self):
        while True:
            time.sleep(CHECK_SECONDS)
            try:
                self.update()
            except Exception as error:
                # The search changed its list while it was being read.
                print("check skipped:", repr(error), flush=True)
            if self.best[0] < EXACT_NMSE:
                self.finish("exact")
            if time.monotonic() - self.start_time > self.limit:
                self.finish("time limit")


def main():
    with open("/work/settings.json") as file:
        settings = json.load(file)
    data = np.loadtxt("/work/train.csv", delimiter=",", ndmin=2)
    X, y = data[:, :-1], data[:, -1]
    np.random.seed(settings["seed"])
    aif.NN_train.__globals__["torch"].manual_seed(settings["seed"])

    if settings["units"] is None:
        inputs, target = X, y
        prefix, names = "1", ["X_{}".format(i) for i in range(X.shape[1])]
    else:
        inputs, target, prefix, names = remove_units(X, y, settings["units"])

    monitor = Monitor(X, y, prefix, names, settings["time_limit"])
    # The units may already determine the equation up to a constant.
    monitor.consider(repr(float(np.mean(target))))
    monitor.start()
    if inputs.shape[1] == 0:
        monitor.finish("units")

    os.makedirs(FOLDER + "results", exist_ok=True)
    os.chdir(FOLDER)
    np.savetxt(FOLDER + "data.txt", np.column_stack((inputs, target)))

    # The first list that the search creates is the one of the whole problem.
    # The later ones belong to parts of it.
    original_set = aif.ParetoSet

    def recorded_set():
        created = original_set()
        if monitor.candidates is None:
            monitor.candidates = created
        return created

    aif.ParetoSet = recorded_set

    # These steps produce arcsin, arccos, arctan and tan, which the other
    # methods cannot use either.
    def skip(pathdir, new_pathdir, filename, seconds, operators, points, deg):
        return points

    aif.get_cos = aif.get_sin = aif.get_tan = aif.get_atan = skip

    # These two brute-force steps have a fixed limit of 600 s each.
    seconds = settings["brute_force_seconds"]
    for name in ("brute_force_comp", "brute_force_gen_sym"):
        step = getattr(aif, name)
        setattr(aif, name, lambda a, b, _, ops, step=step: step(
            a, b, seconds, ops))

    aif.run_aifeynman(
        FOLDER, "data.txt", seconds, "14ops.txt",
        polyfit_deg=settings["polynomial_degree"],
        NN_epochs=settings["network_epochs"], test_percentage=0,
    )
    monitor.update()
    monitor.finish("finished")


if __name__ == "__main__":
    main()
