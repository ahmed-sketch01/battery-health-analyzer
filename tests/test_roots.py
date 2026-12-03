"""Root finding: known roots, convergence rates, failure modes, SciPy cross-check."""

import math

import pytest
from scipy import optimize as sp_opt

from batterysim.numerics import roots as R

f = lambda x: x**3 - 2 * x - 5  # noqa: E731  classic Wallis example
df = lambda x: 3 * x**2 - 2  # noqa: E731
ROOT = sp_opt.brentq(f, 2, 3, xtol=1e-15)


@pytest.mark.parametrize(
    "res",
    [
        R.bisection(f, 2, 3),
        R.newton(f, 2.5, df),
        R.newton(f, 2.5),
        R.secant(f, 2, 3),
    ],
)
def test_all_converge(res):
    assert res.converged and res.status == "converged"
    assert res.root == pytest.approx(ROOT, abs=1e-9)
    assert res.history


def test_speed_ranking():
    res = R.compare_solvers(f, 2, 3, df=df, tol=1e-12)
    assert res["newton"].iterations < res["secant"].iterations < res["bisection"].iterations


def test_sqrt2():
    assert R.newton(lambda x: x * x - 2, 1.0, lambda x: 2 * x).root == pytest.approx(math.sqrt(2))


def test_invalid_bracket():
    r = R.bisection(lambda x: x * x + 1, -1, 1)
    assert not r.converged and r.status == "invalid_bracket"


def test_zero_derivative():
    r = R.newton(lambda x: x * x - 1, 0.0, lambda x: 2 * x)
    assert r.status == "zero_derivative"


def test_divergence_reported():
    # Newton on arctan from x0=1.5 diverges (overshoots further each step)
    r = R.newton(math.atan, 1.5, lambda x: 1 / (1 + x * x), max_iter=100)
    assert not r.converged and r.status in {"diverged", "max_iter", "non_finite"}


def test_max_iter():
    r = R.bisection(f, 2, 3, tol=1e-15, max_iter=5)
    assert r.status == "max_iter" and r.iterations == 5


def test_find_bracket():
    br = R.find_bracket(f, 0, 10)
    assert br is not None and br[0] <= ROOT <= br[1]
