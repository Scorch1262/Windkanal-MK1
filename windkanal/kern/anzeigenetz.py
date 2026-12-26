"""Dreiecke für die Anzeige aufbereiten: Ecken zusammenlegen, glatte Schattierung, sichtbare Kanten.

Läuft ohne VTK und gibt den Python-Interpreter frei, damit das Fenster auch bei großen Modellen bedienbar bleibt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .aussen import aussenhaut
from .oberflaeche import verfeinern

KNICK = np.cos(np.radians(38.0))          # ab diesem Winkel zwischen zwei Flächen bleibt die Kante hart


@dataclass
class Anzeigenetz:
    punkte: np.ndarray        # (n, 3) float32
    normalen: np.ndarray      # (n, 3) float32
    zellen: np.ndarray        # (m, 3) int64
    kanten: np.ndarray        # (k, 2, 3) float32
    haut: np.ndarray          # (h, 3) float32, gleichmäßig verteilte Punkte auf der von außen sichtbaren Oberfläche
    haut_n: np.ndarray        # (h, 3) float32, ihre Normalen nach außen


@njit(cache=True, nogil=True)
def _mischen(x):
    x = np.uint64(x)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xff51afd7ed558ccd)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xc4ceb9fe1a85ec53)
    return x ^ (x >> np.uint64(33))


@njit(cache=True, nogil=True)
def _verschweissen(t, lo, weite):
    """Nummer des zusammengelegten Punkts je Ecke (m, 3) und je Punkt eine seiner Ecken."""
    m = len(t)
    g = 1
    while g < 4 * m + 16:
        g *= 2
    tafel, schluessel = np.full(g, -1, np.int32), np.empty(g, np.int64)
    nr, erste = np.empty((m, 3), np.int32), np.empty(3 * m, np.int64)
    n = 0
    for i in range(m):
        for e in range(3):
            q = np.int64(0)
            for a in range(3):                     # 21 Bit je Achse
                q = (q << 21) | (np.int64((t[i, e, a] - lo[a]) / weite + 0.5) & 0x1FFFFF)
            s = np.int64(_mischen(q) & np.uint64(g - 1))
            while tafel[s] >= 0 and schluessel[s] != q:
                s = (s + 1) & (g - 1)
            if tafel[s] < 0:
                tafel[s], schluessel[s] = n, q
                erste[n] = 3 * i + e
                n += 1
            nr[i, e] = tafel[s]
    return nr, erste[:n].copy()


@njit(cache=True, nogil=True)
def _flaechennormalen(t):
    aus = np.empty((len(t), 3))
    for i in range(len(t)):
        a0, a1, a2 = t[i, 1, 0] - t[i, 0, 0], t[i, 1, 1] - t[i, 0, 1], t[i, 1, 2] - t[i, 0, 2]
        b0, b1, b2 = t[i, 2, 0] - t[i, 0, 0], t[i, 2, 1] - t[i, 0, 1], t[i, 2, 2] - t[i, 0, 2]
        x, y, z = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        l = np.sqrt(x * x + y * y + z * z)                                      # noqa: E741
        l = 1 / l if l > 0 else 0.0                                             # noqa: E741
        aus[i, 0], aus[i, 1], aus[i, 2] = x * l, y * l, z * l
    return aus


@njit(cache=True, nogil=True)
def _schattieren(nr, n_punkte, nf, knick):
    """Je Ecke die gemittelte Normale der Nachbarflächen, die ohne harten Knick anschließen. Gleiche Normalen teilen sich einen Punkt."""
    m = len(nr)
    beginn = np.zeros(n_punkte + 1, np.int64)
    for i in range(m):
        for e in range(3):
            beginn[nr[i, e] + 1] += 1
    for i in range(n_punkte):
        beginn[i + 1] += beginn[i]
    frei, ecken = beginn[:-1].copy(), np.empty(3 * m, np.int64)
    for i in range(m):
        for e in range(3):
            ecken[frei[nr[i, e]]] = 3 * i + e
            frei[nr[i, e]] += 1
    zellen, herkunft, normalen = np.empty((m, 3), np.int64), np.empty(3 * m, np.int32), np.empty((3 * m, 3), np.float32)
    n = 0
    for p in range(n_punkte):
        a, b = beginn[p], beginn[p + 1]
        n0 = n
        for j in range(a, b):
            f = ecken[j] // 3
            x = y = z = 0.0
            for k in range(a, b):
                g = ecken[k] // 3
                if nf[f, 0] * nf[g, 0] + nf[f, 1] * nf[g, 1] + nf[f, 2] * nf[g, 2] > knick:
                    x, y, z = x + nf[g, 0], y + nf[g, 1], z + nf[g, 2]
            l = np.sqrt(x * x + y * y + z * z)                                  # noqa: E741
            if l == 0:
                x, y, z, l = nf[f, 0], nf[f, 1], nf[f, 2], 1.0                  # noqa: E741
            x, y, z = x / l, y / l, z / l
            ziel = -1
            for k in range(n0, n):
                if normalen[k, 0] * x + normalen[k, 1] * y + normalen[k, 2] * z > 0.9995:
                    ziel = k
                    break
            if ziel < 0:
                ziel = n
                normalen[n, 0], normalen[n, 1], normalen[n, 2] = x, y, z
                herkunft[n] = p
                n += 1
            zellen[f, ecken[j] % 3] = ziel
    return zellen, herkunft[:n].copy(), normalen[:n].copy()


@njit(cache=True, nogil=True)
def _harte_kanten(nr, nf, knick):
    """Kanten zwischen genau zwei Flächen, die um mehr als den Grenzwinkel abknicken, als Eckennummern (k, 2)."""
    m = len(nr)
    g = 1
    while g < 4 * m + 16:
        g *= 2
    schluessel, zahl, eins, zwei = np.full(g, -1, np.int64), np.zeros(g, np.int32), np.empty(g, np.int32), np.empty(g, np.int32)
    ort = np.empty(g, np.int64)
    for i in range(m):
        for e in range(3):
            a, b = np.int64(nr[i, e]), np.int64(nr[i, (e + 1) % 3])
            if a == b:
                continue
            q = (min(a, b) << 32) | max(a, b)
            s = np.int64(_mischen(q) & np.uint64(g - 1))
            while schluessel[s] >= 0 and schluessel[s] != q:
                s = (s + 1) & (g - 1)
            schluessel[s] = q
            if zahl[s] == 0:
                eins[s], ort[s] = i, 3 * i + e
            elif zahl[s] == 1:
                zwei[s] = i
            zahl[s] += 1
    aus = np.empty((3 * m, 2), np.int64)
    n = 0
    for s in range(g):
        if zahl[s] == 2:
            a, b = nf[eins[s]], nf[zwei[s]]
            if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] <= knick:
                i, e = ort[s] // 3, ort[s] % 3
                aus[n, 0], aus[n, 1] = 3 * i + e, 3 * i + (e + 1) % 3
                n += 1
    return aus[:n].copy()


def _netz(t, lo, weite):
    nr, erste = _verschweissen(t, lo, weite)
    ok = (nr[:, 0] != nr[:, 1]) & (nr[:, 1] != nr[:, 2]) & (nr[:, 0] != nr[:, 2])
    if not ok.all():
        t, nr = t[ok], nr[ok]
        nr, erste = _verschweissen(t, lo, weite)
    return t, nr, erste, _flaechennormalen(t)


def aufbereiten(t: np.ndarray, dazu: int = 700_000) -> Anzeigenetz:
    """t: Dreiecke (m, 3, 3) in Metern. dazu: So viele Dreiecke dürfen durch das Verfeinern großer Flächen entstehen.

    Der Vorrat gilt zusätzlich zum Modell. Sonst bliebe bei fein gezeichneten Einzelteilen nichts für einen Flügel aus wenigen großen
    Dreiecken übrig, und dort fehlten Druckfarben und Strömung.
    """
    if not len(t):
        leer = np.zeros((0, 3), np.float32)
        return Anzeigenetz(leer, leer, np.zeros((0, 3), np.int64), np.zeros((0, 2, 3), np.float32), leer, leer)
    t = np.ascontiguousarray(t, np.float64)
    p = t.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    weite = max(float((hi - lo).max()) / 1.0e6, 1e-12)              # passt in 21 Bit je Achse
    fein, _ = verfeinern(t, float((hi - lo).max()) / 170, len(t) + dazu)
    fein, nr, erste, nf = _netz(np.ascontiguousarray(fein), lo, weite)
    zellen, herkunft, normalen = _schattieren(nr, len(erste), nf, KNICK)
    punkte = fein.reshape(-1, 3)[erste[herkunft]].astype(np.float32)
    grob, nr, _, nf = _netz(t, lo, weite)
    k = _harte_kanten(nr, nf, KNICK)
    return Anzeigenetz(punkte, normalen, zellen, grob.reshape(-1, 3)[k].astype(np.float32), *aussenhaut(t))
