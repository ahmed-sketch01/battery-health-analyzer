"""Numerical methods lab: analytical demonstrations, convergence studies and method comparisons."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from batterysim.numerics import integration as I
from batterysim.numerics import interpolation as P
from batterysim.numerics import roots as R
from batterysim.numerics.errors import observed_order
from batterysim.numerics.ode import forward_euler, rk4
from batterysim.ui.components import BLUE, GREEN, GREY, _layout, fmt_df


def render_lab() -> None:
    st.caption(
        "Each method is demonstrated on functions with known exact answers before it is trusted "
        "with battery data."
    )
    t = st.tabs(["Integration", "Interpolation & Runge", "Root finding", "Euler vs RK4"])
    with t[0]:
        _integration()
    with t[1]:
        _interpolation()
    with t[2]:
        _roots()
    with t[3]:
        _ode()


def _integration() -> None:
    st.latex(r"\int_0^\pi \sin x\,dx = 2 \qquad T_h:\ O(h^2)\qquad S_h:\ O(h^4)")
    ns = [4, 8, 16, 32, 64, 128, 256]
    rows = []
    for n in ns:
        et = abs(I.trapezoid_fn(np.sin, 0, math.pi, n) - 2)
        es = abs(I.simpson_fn(np.sin, 0, math.pi, n) - 2)
        rows.append({"n": n, "h": math.pi / n, "trapezoid error": et, "Simpson error": es})
    df = pd.DataFrame(rows)
    pt = observed_order(df["h"], df["trapezoid error"])
    ps = observed_order(df["h"][:5], df["Simpson error"][:5])
    fig = go.Figure()
    fig.add_scatter(
        x=df["h"], y=df["trapezoid error"], name=f"Trapezoid (slope {pt:.2f})", line=dict(color=BLUE)
    )
    fig.add_scatter(
        x=df["h"], y=df["Simpson error"], name=f"Simpson (slope {ps:.2f})", line=dict(color=GREEN)
    )
    st.plotly_chart(
        _layout(fig).update_xaxes(type="log", title="step h").update_yaxes(type="log", title="|error|"),
        use_container_width=True,
    )
    st.dataframe(fmt_df(df), hide_index=True, use_container_width=True)
    st.markdown(
        "**Irregular samples.** Simpson's rule needs equal steps, so for irregular data we either use "
        "the trapezoid rule directly or resample with PCHIP first:"
    )
    rng = np.random.default_rng(int(st.number_input("random seed", 0, 999, 3)))
    x = np.sort(np.concatenate(([0, math.pi], rng.uniform(0, math.pi, 40))))
    res = I.simpson_resampled(np.sin(x), x)
    st.dataframe(
        fmt_df(
            [
                {
                    "method": "trapezoid (raw irregular)",
                    "value": I.trapezoid(np.sin(x), x),
                    "abs error": abs(I.trapezoid(np.sin(x), x) - 2),
                },
                {
                    "method": "Simpson after PCHIP resampling",
                    "value": res.value,
                    "abs error": abs(res.value - 2),
                },
            ]
        ),
        hide_index=True,
    )
    try:
        I.simpson(np.sin(x), x)
    except I.IntegrationError as e:
        st.caption(f"Direct Simpson on irregular data is rejected: _{e}_")


def _interpolation() -> None:
    n = st.slider("Number of nodes", 5, 25, 13, 2)
    xe = np.linspace(-1, 1, 801)
    fe = P.runge_function(xe)
    xu, xc = np.linspace(-1, 1, n), P.chebyshev_nodes(n)
    pu = P.newton_interpolate(xu, P.runge_function(xu), xe)
    pc = P.lagrange_eval(xc, P.runge_function(xc), xe)
    pl = P.pchip_eval(xu, P.runge_function(xu), xe)
    fig = go.Figure()
    fig.add_scatter(x=xe, y=fe, name="f(x) = 1/(1+25x²)", line=dict(color="black", width=2))
    fig.add_scatter(x=xe, y=pu, name="Newton, uniform nodes", line=dict(color="#ef4444"))
    fig.add_scatter(x=xe, y=pc, name="Lagrange, Chebyshev nodes", line=dict(color=BLUE))
    fig.add_scatter(x=xe, y=pl, name="Piecewise PCHIP, uniform", line=dict(color=GREEN, dash="dot"))
    fig.add_scatter(
        x=xu, y=P.runge_function(xu), mode="markers", name="uniform nodes", marker=dict(color="#ef4444")
    )
    st.plotly_chart(_layout(fig, 380).update_yaxes(range=[-1, 2]), use_container_width=True)
    st.dataframe(
        fmt_df(
            [
                {
                    "interpolant": "Global, uniform nodes",
                    "max error": np.max(np.abs(pu - fe)),
                    "Lebesgue constant": P.lebesgue_constant(xu, -1, 1),
                },
                {
                    "interpolant": "Global, Chebyshev nodes",
                    "max error": np.max(np.abs(pc - fe)),
                    "Lebesgue constant": P.lebesgue_constant(xc, -1, 1),
                },
                {
                    "interpolant": "Piecewise PCHIP",
                    "max error": np.max(np.abs(pl - fe)),
                    "Lebesgue constant": 1.0,
                },
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    lag_new = np.max(np.abs(P.lagrange_eval(xu, P.runge_function(xu), xe) - pu))
    st.caption(
        f"Lagrange and Newton forms give the same polynomial: max difference {lag_new:.1e} (round-off). "
        "The Lebesgue constant is how much measurement noise can be amplified, which is why noisy battery "
        "data are never fitted with high-degree global polynomials."
    )


def _roots() -> None:
    st.latex(r"f(x) = x^3 - 2x - 5,\quad x^* \approx 2.0945514815")
    exact = 2.0945514815423265
    f = lambda x: x**3 - 2 * x - 5  # noqa: E731
    df = lambda x: 3 * x**2 - 2  # noqa: E731
    res = R.compare_solvers(f, 2.0, 3.0, df=df, tol=1e-14)
    fig = go.Figure()
    for (name, r), c in zip(res.items(), (GREY, BLUE, GREEN), strict=True):
        errs = [max(abs(h.x - exact), 1e-17) for h in r.history]
        fig.add_scatter(x=list(range(len(errs))), y=errs, name=name, mode="lines+markers", line=dict(color=c))
    st.plotly_chart(
        _layout(fig).update_yaxes(type="log", title="|x_k − x*|").update_xaxes(title="k"),
        use_container_width=True,
    )
    st.dataframe(
        fmt_df(
            [
                {
                    "method": k,
                    "root": r.root,
                    "abs error": abs(r.root - exact),
                    "iterations": r.iterations,
                    "f evals": r.function_evals,
                    "status": r.status,
                    "runtime (µs)": r.runtime_s * 1e6,
                }
                for k, r in res.items()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown("**Failure cases are reported, not crashed:**")
    fails = {
        "Bisection, no sign change (x²+1 on [-1,1])": R.bisection(lambda x: x * x + 1, -1, 1),
        "Newton, zero derivative (x²−1 from x₀=0)": R.newton(lambda x: x * x - 1, 0.0, lambda x: 2 * x),
        "Newton, divergence (arctan from x₀=1.5)": R.newton(math.atan, 1.5, lambda x: 1 / (1 + x * x)),
    }
    st.dataframe(
        fmt_df([{"case": k, "status": r.status, "message": r.message} for k, r in fails.items()]),
        hide_index=True,
        use_container_width=True,
    )


def _ode() -> None:
    st.latex(r"y' = \lambda y,\ y(0)=1,\ \text{exact } y=e^{\lambda t}")
    lam = st.slider("λ (decay rate)", -60.0, -1.0, -20.0, 1.0)
    h = st.slider("step h", 0.005, 0.2, 0.09, 0.005)
    f = lambda t, y: lam * y  # noqa: E731
    e = forward_euler(f, (0, 1), [1.0], h)
    k = rk4(f, (0, 1), [1.0], h)
    tt = np.linspace(0, 1, 400)
    fig = go.Figure()
    fig.add_scatter(x=tt, y=np.exp(lam * tt), name="exact", line=dict(color="black"))
    fig.add_scatter(
        x=e.t, y=e.y[:, 0], name="Forward Euler", mode="lines+markers", line=dict(color="#ef4444")
    )
    fig.add_scatter(x=k.t, y=k.y[:, 0], name="RK4", mode="lines+markers", line=dict(color=BLUE))
    st.plotly_chart(_layout(fig).update_yaxes(range=[-1.5, 1.5]), use_container_width=True)
    z = h * lam
    st.markdown(
        f"h·λ = **{z:.2f}**. Euler is stable when |1 + hλ| ≤ 1 (h ≤ {2 / abs(lam):.3f}); "
        f"RK4 when h ≤ {2.785 / abs(lam):.3f}. "
        + (
            "✅ both stable"
            if abs(1 + z) <= 1 and abs(z) <= 2.785
            else "⚠️ Euler unstable"
            if abs(z) <= 2.785
            else "⚠️ both unstable"
        )
    )
    hs = [0.1, 0.05, 0.025, 0.0125]
    ee = [abs(forward_euler(lambda t, y: -y, (0, 2), [1.0], s).y[-1, 0] - math.exp(-2)) for s in hs]
    ek = [abs(rk4(lambda t, y: -y, (0, 2), [1.0], s).y[-1, 0] - math.exp(-2)) for s in hs]
    st.dataframe(fmt_df({"h": hs, "Euler error": ee, "RK4 error": ek}), hide_index=True)
    st.caption(
        f"Observed orders on y' = −y: Euler {observed_order(hs, ee):.2f}, RK4 {observed_order(hs, ek):.2f}. "
        "Battery models use RK4 with steps well inside the stability region (fastest time constant "
        "≈ 30 s for the RC pair, ≫ 1 s step)."
    )
