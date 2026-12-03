r"""Least-squares fitting and smoothing for noisy measurements.

Linear least squares
    Minimise :math:`\|A c - y\|_2`. We solve via a Householder QR factorisation implemented here
    (:func:`householder_qr`), :math:`A=QR`, then back-substitute :math:`Rc=Q^Ty`. QR avoids
    forming :math:`A^TA`, whose condition number is the square of :math:`A`'s.

Smoothing
    Centered moving average and a robust running median (for outlier spikes such as capacity
    "regeneration" jumps after rest periods in NASA data).

These are the appropriate tools for *noisy* trends; exact interpolation of noisy data with a
high-degree polynomial is explicitly avoided (see :mod:`batterysim.numerics.interpolation`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def householder_qr(a: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Reduced QR factorisation of an m x n matrix (m >= n) by Householder reflections."""
    r = np.array(a, dtype=float)
    m, n = r.shape
    if m < n:
        raise ValueError("householder_qr requires m >= n.")
    q = np.eye(m)
    for k in range(n):
        x = r[k:, k]
        norm = np.linalg.norm(x)
        if norm == 0.0:
            continue
        v = x.copy()
        v[0] += np.copysign(norm, x[0])
        v /= np.linalg.norm(v)
        r[k:, :] -= 2.0 * np.outer(v, v @ r[k:, :])
        q[:, k:] -= 2.0 * np.outer(q[:, k:] @ v, v)
    return q[:, :n], np.triu(r[:n, :])


def back_substitute(r: ArrayLike, b: ArrayLike) -> FloatArray:
    """Solve the upper-triangular system R x = b."""
    ra = np.asarray(r, dtype=float)
    ba = np.asarray(b, dtype=float)
    n = ra.shape[0]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if abs(ra[i, i]) < 1e-14 * max(1.0, np.abs(ra).max()):
            raise np.linalg.LinAlgError("Matrice de conception de rang déficient (moindres carrés).")
        x[i] = (ba[i] - ra[i, i + 1 :] @ x[i + 1 :]) / ra[i, i]
    return x


def least_squares(a: ArrayLike, y: ArrayLike) -> FloatArray:
    """Solve min ||A c - y||_2 via Householder QR."""
    q, r = householder_qr(a)
    return back_substitute(r, q.T @ np.asarray(y, dtype=float))


def polyfit_ls(x: ArrayLike, y: ArrayLike, degree: int) -> FloatArray:
    """Low-degree polynomial least-squares fit; returns coefficients c0 + c1 x + ... (ascending).

    ``x`` is centred and scaled internally for conditioning; coefficients are returned in the
    original variable.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if degree < 0 or xa.size <= degree:
        raise ValueError("Il faut plus de points que le degré du polynôme.")
    mu, s = xa.mean(), (xa.std() or 1.0)
    z = (xa - mu) / s
    cz = least_squares(np.vander(z, degree + 1, increasing=True), ya)
    # expand sum cz_k ((x-mu)/s)^k into powers of x
    coef = np.zeros(degree + 1)
    for k, ck in enumerate(cz):
        # ((x - mu)/s)^k = sum_j C(k,j) x^j (-mu)^(k-j) / s^k
        for j in range(k + 1):
            coef[j] += ck * _binom(k, j) * (-mu) ** (k - j) / s**k
    return coef


def _binom(n: int, k: int) -> float:
    from math import comb

    return float(comb(n, k))


def polyval_asc(coef: ArrayLike, x: ArrayLike) -> FloatArray:
    """Evaluate ascending-coefficient polynomial with Horner's scheme."""
    c = np.asarray(coef, dtype=float)
    xa = np.asarray(x, dtype=float)
    p = np.full_like(xa, c[-1], dtype=float)
    for ck in c[-2::-1]:
        p = p * xa + ck
    return p


def moving_average(y: ArrayLike, window: int) -> FloatArray:
    """Centered moving average with shrinking windows at the edges (same length as input)."""
    ya = np.asarray(y, dtype=float)
    if window < 1:
        raise ValueError("la fenêtre doit être >= 1")
    half = window // 2
    out = np.empty_like(ya)
    for i in range(ya.size):
        lo, hi = max(0, i - half), min(ya.size, i + half + 1)
        out[i] = ya[lo:hi].mean()
    return out


def running_median(y: ArrayLike, window: int) -> FloatArray:
    """Centered running median (robust to isolated spikes)."""
    ya = np.asarray(y, dtype=float)
    half = max(window, 1) // 2
    return np.array([np.median(ya[max(0, i - half) : i + half + 1]) for i in range(ya.size)])


def r_squared(y: ArrayLike, y_fit: ArrayLike) -> float:
    """Coefficient of determination."""
    ya = np.asarray(y, dtype=float)
    ss_res = float(np.sum((ya - np.asarray(y_fit, dtype=float)) ** 2))
    ss_tot = float(np.sum((ya - ya.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
