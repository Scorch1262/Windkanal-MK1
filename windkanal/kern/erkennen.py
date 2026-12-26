"""Erster Blick auf eine geladene Datei: Flugzeug oder Quadrocopter, und in welcher Lage?"""
from __future__ import annotations

from . import drohne, geometrie
from .aussen import lose_ausrichten
from .propeller import am_flugzeug_suchen, lose_teile, verschmolzene_trennen
from .step_lader import RohModell

FLUGZEUG, DROHNE = "flugzeug", "drohne"


def erkenne(m: RohModell) -> tuple[RohModell, tuple[str, str], str]:
    """Liefert (Modell, (vorne, unten), Art).

    Propellerscheiben, die mit Motor oder Rumpf zu einem Körper verschmolzen sind, werden dabei abgetrennt, und lose Flächen werden zu
    Teilen zusammengefasst. Hilft beides nicht beim Finden der Propeller, bleibt die Aufteilung der Datei. Lose Flächen zeigen danach
    immer nach außen.
    """
    m = lose_ausrichten(m)
    ganz, lose = lose_teile(m)
    getrennt, neue = verschmolzene_trennen(ganz)
    for q, ab in ((getrennt, neue), (ganz, lose)):
        if len(ab) >= 4 and (lage := drohne.lage_vorschlagen(q)):
            R = geometrie.drehmatrix(*(geometrie.ACHSEN[x] for x in lage))
            rot, _ = drohne.rotoren_suchen(q.dreiecke @ R.T * 0.001, q.koerper, q, R, 0.001, messen=False)
            if any(k in ab for r in rot for k in r.koerper):
                return q, lage, DROHNE
    if lage := drohne.lage_vorschlagen(m):
        return m, lage, DROHNE
    q, lage = geometrie.flugzeug_erkennen(ganz)
    if q is ganz and not set(am_flugzeug_suchen(ganz, geometrie.ACHSEN[lage[0]])) & set(lose):
        q = m
    return q, lage, FLUGZEUG
