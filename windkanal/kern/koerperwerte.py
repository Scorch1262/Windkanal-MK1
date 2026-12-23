"""Kennwerte je Körper aus dem Dreiecksnetz, jeweils in einem Durchgang über alle Dreiecke."""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _spat(t, k, n, bezug, vol, moment):
    for i in range(len(t)):
        j = k[i]
        if j < 0:
            continue
        a0, a1, a2 = t[i, 0, 0] - bezug[j, 0], t[i, 0, 1] - bezug[j, 1], t[i, 0, 2] - bezug[j, 2]
        b0, b1, b2 = t[i, 1, 0] - bezug[j, 0], t[i, 1, 1] - bezug[j, 1], t[i, 1, 2] - bezug[j, 2]
        c0, c1, c2 = t[i, 2, 0] - bezug[j, 0], t[i, 2, 1] - bezug[j, 1], t[i, 2, 2] - bezug[j, 2]
        v = (a0 * (b1 * c2 - b2 * c1) + a1 * (b2 * c0 - b0 * c2) + a2 * (b0 * c1 - b1 * c0)) / 6
        vol[j] += v
        moment[j, 0] += v * (a0 + b0 + c0) / 4
        moment[j, 1] += v * (a1 + b1 + c1) / 4
        moment[j, 2] += v * (a2 + b2 + c2) / 4


@njit(cache=True, nogil=True)
def _kaesten(t, k, lo, hi):
    for i in range(len(t)):
        j = k[i]
        if j >= 0:
            for e in range(3):
                for a in range(3):
                    lo[j, a] = min(lo[j, a], t[i, e, a])
                    hi[j, a] = max(hi[j, a], t[i, e, a])


def ohne_entartete(t, k):
    """Dreiecke ohne Fläche entfernen."""
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ok = np.einsum("ij,ij->i", n, n) > 1e-24
    return (t, k) if ok.all() else (t[ok], k[ok])


def koerperwerte(t, k, n):
    """Volumen und Schwerpunkt der Körper aus ihrem Netz. Nach innen gedrehte Körper werden dabei umgestülpt."""
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    _kaesten(t, k, lo, hi)
    lo, hi = np.where(np.isfinite(lo), lo, 0), np.where(np.isfinite(hi), hi, 0)
    mitte, vol, moment = (lo + hi) / 2, np.zeros(n), np.zeros((n, 3))
    _spat(t, k, n, mitte, vol, moment)
    falsch = np.nonzero(vol < 0)[0]
    if len(falsch):
        w = np.nonzero(np.isin(k, falsch))[0]
        t[w] = t[w][:, [0, 2, 1]]
    s = mitte + moment / np.where(np.abs(vol) > 1e-12, vol, np.inf)[:, None]
    return np.abs(vol), np.where((s >= lo) & (s <= hi), s, mitte)


@njit(cache=True, nogil=True)
def _je_koerper(t, k, mitte, nah, weit, unten, oben, flaeche):
    for i in range(len(t)):
        j = k[i]
        if j < 0:
            continue
        for e in range(3):
            r = (t[i, e, 0] - mitte[j, 0]) ** 2 + (t[i, e, 1] - mitte[j, 1]) ** 2
            nah[j], weit[j] = min(nah[j], r), max(weit[j], r)
            unten[j], oben[j] = min(unten[j], t[i, e, 2]), max(oben[j], t[i, e, 2])
        flaeche[j] += abs((t[i, 1, 0] - t[i, 0, 0]) * (t[i, 2, 1] - t[i, 0, 1]) - (t[i, 1, 1] - t[i, 0, 1]) * (t[i, 2, 0] - t[i, 0, 0])) / 2


def je_koerper(t, k, mitte):
    """Abstand der Ecken von der Achse durch mitte (k, 2) entlang z: (kleinster, größter), dazu Höhe von, bis und Fläche von oben gesehen.

    Die Fläche zählt Ober- und Unterseite, ist also bei einem geschlossenen Körper mindestens doppelt so groß wie sein Schatten.
    """
    n = len(mitte)
    nah, weit, unten, oben, fl = np.full(n, np.inf), np.zeros(n), np.full(n, np.inf), np.full(n, -np.inf), np.zeros(n)
    _je_koerper(t, k, mitte, nah, weit, unten, oben, fl)
    return np.sqrt(nah), np.sqrt(weit), unten, oben, fl
