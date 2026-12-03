"""Optional first-visit tutorial: skippable, pausable, replayable; completion remembered on disk."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

PREFS = Path.home() / ".batterysim" / "prefs.json"


def load_prefs() -> dict[str, object]:
    try:
        return json.loads(PREFS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_prefs(**kw: object) -> None:
    prefs = load_prefs()
    prefs.update(kw)
    try:
        PREFS.parent.mkdir(parents=True, exist_ok=True)
        PREFS.write_text(json.dumps(prefs), encoding="utf-8")
    except OSError:
        pass  # read-only home: tutorial simply shows again next time


# (page, wizard step, title, owner text, buyer text)
STEPS = [
    (
        "Home",
        1,
        "Bienvenue",
        "Cette application vérifie la santé de la batterie de votre voiture électrique, estime combien de temps "
        "elle restera au-dessus de 80 % et vous conseille des habitudes de recharge pour la faire durer.",
        "Cette application vérifie si la batterie d'une voiture d'occasion est en meilleur ou moins bon état "
        "que la moyenne pour son âge et son kilométrage.",
    ),
    (
        "Home",
        1,
        "Le menu",
        "Le menu à gauche mène à <b>Accueil</b>, <b>Analyser</b> (votre bilan), <b>À propos</b> et "
        "<b>Aide</b>. Vous pouvez relancer cette visite depuis l'Aide à tout moment.",
        None,
    ),
    (
        "Analyze",
        1,
        "Choisissez vos données",
        "<b>Simple</b> : seulement l'âge, le kilométrage et vos habitudes. <b>Fichier de diagnostic</b> : un "
        "rapport d'application OBD ou de test. <b>Données brutes</b> : des mesures de tension et de courant. "
        "Plus de données = plus de confiance.",
        None,
    ),
    (
        "Analyze",
        1,
        "Décrivez votre voiture",
        "Un exemple réaliste est déjà rempli. Modifiez les valeurs, puis cliquez sur <b>Voir les résultats</b>.",
        "Saisissez la voiture qui vous intéresse : l'annonce du vendeur indique en général le modèle, l'année "
        "et le kilométrage.",
    ),
    (
        "Analyze",
        2,
        "Vos résultats",
        "L'<b>état de santé (SoH)</b> est la quantité d'énergie que la batterie stocke par rapport à neuve. "
        "L'anneau montre l'estimation et sa fourchette ; l'étiquette indique notre niveau de confiance.",
        None,
    ),
    (
        "Analyze",
        2,
        "Durée de vie et incertitude",
        "Nous donnons une <b>fourchette d'années</b> avant 80 % de santé, jamais une promesse. Les cartes de "
        "scénarios montrent ce qu'une recharge plus douce peut apporter.",
        "Le <b>verdict</b> compare cette batterie aux voitures typiques du même âge et kilométrage.",
    ),
    (
        "Analyze",
        3,
        "Comment c'est calculé",
        "Curieux ? L'étape <b>Détails</b> montre les formules, méthodes numériques, erreurs et hypothèses "
        "derrière chaque chiffre, et permet de télécharger le rapport.",
        None,
    ),
]


def tour_active() -> bool:
    return bool(st.session_state.get("tour_on")) and not st.session_state.get("tour_paused")


def start_tour() -> None:
    st.session_state.update(tour_on=True, tour_paused=False, tour_step=0, page="Home", tour_offer=False)


def _finish() -> None:
    st.session_state.update(tour_on=False, tour_paused=False)
    save_prefs(tutorial_done=True)


def init() -> None:
    if "tour_on" not in st.session_state:
        done = bool(load_prefs().get("tutorial_done"))
        st.session_state.update(tour_on=False, tour_offer=not done, tour_paused=False, tour_step=0)


def render_offer() -> None:
    """First-visit invitation (never forced)."""
    if not st.session_state.get("tour_offer") or st.session_state.get("tour_on"):
        return
    with st.container(border=True):
        a, b, c = st.columns([4, 1.1, 1.1], vertical_alignment="center")
        a.markdown(
            "**👋 Première visite ?** Faites une visite guidée d'une minute avec une batterie de démonstration "
            "(facultatif)."
        )
        if b.button("Lancer la visite", type="primary", key="offer_start", width="stretch"):
            st.session_state.tour_offer = False
            start_tour()
            st.rerun()
        if c.button("Non merci", key="offer_skip", width="stretch"):
            st.session_state.tour_offer = False
            save_prefs(tutorial_done=True)
            st.rerun()


def render(page: str) -> None:
    """Show the current tour card if it belongs to this page; keeps pages and wizard in sync."""
    if not tour_active():
        return
    k = int(st.session_state.tour_step)
    pg, wstep, title, owner, buyer = STEPS[k]
    if pg != page:
        return
    persona = st.session_state.get("persona", "owner")
    text = buyer if (persona == "buyer" and buyer) else owner
    st.markdown(
        f'<div class="tour"><div class="p">Visite guidée · étape {k + 1} sur {len(STEPS)}</div>'
        f'<div class="t">{title}</div>{text}</div>',
        unsafe_allow_html=True,
    )
    c = st.columns([1, 1, 1, 1.2, 3])
    if c[0].button("← Retour", disabled=k == 0, key=f"tour_back_{k}"):
        _goto(k - 1)
    if c[1].button("Suivant →" if k < len(STEPS) - 1 else "Terminer", type="primary", key=f"tour_next_{k}"):
        if k == len(STEPS) - 1:
            _finish()
            st.rerun()
        _goto(k + 1)
    if c[2].button("Pause", key=f"tour_pause_{k}"):
        st.session_state.tour_paused = True
        st.rerun()
    if c[3].button("Passer la visite", key=f"tour_skip_{k}"):
        _finish()
        st.rerun()


def _goto(k: int) -> None:
    pg, wstep, *_ = STEPS[k]
    st.session_state.tour_step = k
    st.session_state.page = pg
    if pg == "Analyze":
        rep = st.session_state.get("report")
        if wstep >= 2 and (rep is None or rep.input_level == 3):  # tour explains the vehicle demo
            from batterysim.advisor.service import demo_report

            st.session_state.report = demo_report(st.session_state.get("persona", "owner"))
        st.session_state.wizard_step = wstep
    st.rerun()
