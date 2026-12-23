"""Erster Blick auf eine geladene Datei: Flugzeug oder Quadrocopter, und in welcher Lage?"""
from __future__ import annotations

from . import drohne, geometrie
from .propeller import verschmolzene_trennen
from .step_lader import RohModell

FLUGZEUG, DROHNE = "flugzeug", "drohne"


def erkenne(m: RohModell) -> tuple[RohModell, tuple[str, str], str]:
    """Liefert (Modell, (vorne, unten), Art).

    Propellerscheiben, die mit Motor oder Rumpf zu einem Körper verschmolzen sind, werden dabei abgetrennt. Ohne solche Scheiben kommt
    das Modell unverändert zurück.
    """
    getrennt, neue = verschmolzene_trennen(m)
    if len(neue) >= 4 and (q := drohne.lage_vorschlagen(getrennt)):
        R = geometrie.drehmatrix(*(geometrie.ACHSEN[x] for x in q))
        rot, _ = drohne.rotoren_suchen(getrennt.dreiecke @ R.T * 0.001, getrennt.koerper, getrennt, R, 0.001, messen=False)
        if any(k in neue for r in rot for k in r.koerper):
            return getrennt, q, DROHNE
    if q := drohne.lage_vorschlagen(m):
        return m, q, DROHNE
    m, lage = geometrie.flugzeug_erkennen(m)
    return m, lage, FLUGZEUG
