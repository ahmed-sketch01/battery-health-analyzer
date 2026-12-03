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
        "Chaque méthode est d'abord testée sur des fonctions dont la réponse exacte est connue, "
        "avant d'être utilisée sur des données de batterie."
    )
    t = st.tabs(["Intégration", "Interpolation et Runge", "Recherche de racine", "Euler vs RK4"])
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
        rows.append({"n": n, "h": math.pi / n, "erreur trapèzes": et, "erreur Simpson": es})
    df = pd.DataFrame(rows)
    pt = observed_order(df["h"], df["erreur trapèzes"])
    ps = observed_order(df["h"][:5], df["erreur Simpson"][:5])
    fig = go.Figure()
    fig.add_scatter(x=df["h"], y=df["erreur trapèzes"], name=f"Trapèzes (pente {pt:.2f})", line=dict(color=BLUE))
    fig.add_scatter(x=df["h"], y=df["erreur Simpson"], name=f"Simpson (pente {ps:.2f})", line=dict(color=GREEN))
    st.plotly_chart(
        _layout(fig).update_xaxes(type="log", title="pas h").update_yaxes(type="log", title="|erreur|"),
        width="stretch",
    )
    st.dataframe(fmt_df(df), hide_index=True, width="stretch")
    st.markdown(
        "**Échantillons irréguliers.** La méthode de Simpson exige des pas égaux : pour des données irrégulières, "
        "on utilise directement les trapèzes ou on rééchantillonne d'abord avec PCHIP :"
    )
    rng = np.random.default_rng(int(st.number_input("graine aléatoire", 0, 999, 3)))
    x = np.sort(np.concatenate(([0, math.pi], rng.uniform(0, math.pi, 40))))
    res = I.simpson_resampled(np.sin(x), x)
    st.dataframe(
        fmt_df(
            [
                {
                    "méthode": "trapèzes (brut, irrégulier)",
                    "valeur": I.trapezoid(np.sin(x), x),
                    "erreur abs.": abs(I.trapezoid(np.sin(x), x) - 2),
                },
                {
                    "méthode": "Simpson après rééchantillonnage PCHIP",
                    "valeur": res.value,
                    "erreur abs.": abs(res.value - 2),
                },
            ]
        ),
        hide_index=True,
    )
    try:
        I.simpson(np.sin(x), x)
    except I.IntegrationError as e:
        st.caption(f"Simpson direct sur données irrégulières est refusé : _{e}_")


def _interpolation() -> None:
    n = st.slider("Nombre de nœuds", 5, 25, 13, 2)
    xe = np.linspace(-1, 1, 801)
    fe = P.runge_function(xe)
    xu, xc = np.linspace(-1, 1, n), P.chebyshev_nodes(n)
    pu = P.newton_interpolate(xu, P.runge_function(xu), xe)
    pc = P.lagrange_eval(xc, P.runge_function(xc), xe)
    pl = P.pchip_eval(xu, P.runge_function(xu), xe)
    fig = go.Figure()
    fig.add_scatter(x=xe, y=fe, name="f(x) = 1/(1+25x²)", line=dict(color="black", width=2))
    fig.add_scatter(x=xe, y=pu, name="Newton, nœuds uniformes", line=dict(color="#ef4444"))
    fig.add_scatter(x=xe, y=pc, name="Lagrange, nœuds de Tchebychev", line=dict(color=BLUE))
    fig.add_scatter(x=xe, y=pl, name="PCHIP par morceaux, uniforme", line=dict(color=GREEN, dash="dot"))
    fig.add_scatter(x=xu, y=P.runge_function(xu), mode="markers", name="nœuds uniformes", marker=dict(color="#ef4444"))
    st.plotly_chart(_layout(fig, 380).update_yaxes(range=[-1, 2]), width="stretch")
    st.dataframe(
        fmt_df(
            [
                {
                    "interpolant": "Global, nœuds uniformes",
                    "erreur max": np.max(np.abs(pu - fe)),
                    "constante de Lebesgue": P.lebesgue_constant(xu, -1, 1),
                },
                {
                    "interpolant": "Global, nœuds de Tchebychev",
                    "erreur max": np.max(np.abs(pc - fe)),
                    "constante de Lebesgue": P.lebesgue_constant(xc, -1, 1),
                },
                {
                    "interpolant": "PCHIP par morceaux",
                    "erreur max": np.max(np.abs(pl - fe)),
                    "constante de Lebesgue": 1.0,
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    lag_new = np.max(np.abs(P.lagrange_eval(xu, P.runge_function(xu), xe) - pu))
    st.caption(
        f"Les formes de Lagrange et de Newton donnent le même polynôme : écart max {lag_new:.1e} (arrondi). "
        "La constante de Lebesgue mesure l'amplification du bruit de mesure : c'est pourquoi les données "
        "bruitées ne sont jamais ajustées par des polynômes globaux de haut degré."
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
        width="stretch",
    )
    st.dataframe(
        fmt_df(
            [
                {
                    "méthode": k,
                    "racine": r.root,
                    "erreur abs.": abs(r.root - exact),
                    "itérations": r.iterations,
                    "évaluations de f": r.function_evals,
                    "statut": r.status,
                    "durée (µs)": r.runtime_s * 1e6,
                }
                for k, r in res.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("**Les cas d'échec sont signalés, sans planter :**")
    fails = {
        "Dichotomie, pas de changement de signe (x²+1 sur [-1,1])": R.bisection(lambda x: x * x + 1, -1, 1),
        "Newton, dérivée nulle (x²−1 depuis x₀=0)": R.newton(lambda x: x * x - 1, 0.0, lambda x: 2 * x),
        "Newton, divergence (arctan depuis x₀=1,5)": R.newton(math.atan, 1.5, lambda x: 1 / (1 + x * x)),
    }
    st.dataframe(
        fmt_df([{"cas": k, "statut": r.status, "message": r.message} for k, r in fails.items()]),
        hide_index=True,
        width="stretch",
    )


def _ode() -> None:
    st.latex(r"y' = \lambda y,\ y(0)=1,\ \text{exact } y=e^{\lambda t}")
    lam = st.slider("λ (taux de décroissance)", -60.0, -1.0, -20.0, 1.0)
    h = st.slider("pas h", 0.005, 0.2, 0.09, 0.005)
    f = lambda t, y: lam * y  # noqa: E731
    e = forward_euler(f, (0, 1), [1.0], h)
    k = rk4(f, (0, 1), [1.0], h)
    tt = np.linspace(0, 1, 400)
    fig = go.Figure()
    fig.add_scatter(x=tt, y=np.exp(lam * tt), name="exacte", line=dict(color="black"))
    fig.add_scatter(x=e.t, y=e.y[:, 0], name="Euler explicite", mode="lines+markers", line=dict(color="#ef4444"))
    fig.add_scatter(x=k.t, y=k.y[:, 0], name="RK4", mode="lines+markers", line=dict(color=BLUE))
    st.plotly_chart(_layout(fig).update_yaxes(range=[-1.5, 1.5]), width="stretch")
    z = h * lam
    st.markdown(
        f"h·λ = **{z:.2f}**. Euler est stable si |1 + hλ| ≤ 1 (h ≤ {2 / abs(lam):.3f}) ; "
        f"RK4 si h ≤ {2.785 / abs(lam):.3f}. "
        + (
            "✅ les deux sont stables"
            if abs(1 + z) <= 1 and abs(z) <= 2.785
            else "⚠️ Euler instable"
            if abs(z) <= 2.785
            else "⚠️ les deux sont instables"
        )
    )
    hs = [0.1, 0.05, 0.025, 0.0125]
    ee = [abs(forward_euler(lambda t, y: -y, (0, 2), [1.0], s).y[-1, 0] - math.exp(-2)) for s in hs]
    ek = [abs(rk4(lambda t, y: -y, (0, 2), [1.0], s).y[-1, 0] - math.exp(-2)) for s in hs]
    st.dataframe(fmt_df({"h": hs, "erreur Euler": ee, "erreur RK4": ek}), hide_index=True)
    st.caption(
        f"Ordres observés sur y' = −y : Euler {observed_order(hs, ee):.2f}, RK4 {observed_order(hs, ek):.2f}. "
        "Les modèles de batterie utilisent RK4 avec des pas bien dans la zone de stabilité (constante de temps "
        "la plus rapide ≈ 30 s pour le circuit RC, pas ≪ 30 s)."
    )
