"""Was liegt außen? Freie Blickrichtungen je Punkt, lose Flächen nach außen richten, gleichmäßig verteilte Punkte auf der Außenhaut."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ANZAHL = np.array([bin(i).count("1") for i in range(64)], np.int8)          # gesetzte Bits


@njit(cache=True, nogil=True)
def _verdeckt(t, q, a, ordnung, beginn, lo, weite, n0, n1, aus):
    """Setzt je Punkt Bit 2a (in +a verdeckt) und 2a+1 (in -a verdeckt).

    Die Punkte sind nach Feldern der Ebene quer zu a sortiert und im Feld nach der zweiten Richtung.
    """
    b, c = (a + 1) % 3, (a + 2) % 3
    plus, minus = np.uint8(1 << (2 * a)), np.uint8(1 << (2 * a + 1))
    for i in range(len(t)):
        b0, b1, b2 = t[i, 0, b], t[i, 1, b], t[i, 2, b]
        c0, c1, c2 = t[i, 0, c], t[i, 1, c], t[i, 2, c]
        det = (b1 - b0) * (c2 - c0) - (b2 - b0) * (c1 - c0)
        if det == 0:
            continue
        cu, co = min(c0, c1, c2), max(c0, c1, c2)
        i0, i1 = int((min(b0, b1, b2) - lo[b]) / weite), int((max(b0, b1, b2) - lo[b]) / weite)
        j0, j1 = int((cu - lo[c]) / weite), int((co - lo[c]) / weite)
        for ii in range(max(i0, 0), min(i1, n0 - 1) + 1):
            for jj in range(max(j0, 0), min(j1, n1 - 1) + 1):
                f = ii * n1 + jj
                k, ende = beginn[f], beginn[f + 1]
                bis = ende
                while k < bis:                                     # erster Punkt des Felds ab cu
                    m = (k + bis) // 2
                    if q[ordnung[m], c] < cu:
                        k = m + 1
                    else:
                        bis = m
                for k in range(k, ende):
                    p = ordnung[k]
                    if q[p, c] > co:
                        break
                    if aus[p] & plus and aus[p] & minus:
                        continue
                    x, y = q[p, b], q[p, c]
                    u = ((x - b0) * (c2 - c0) - (b2 - b0) * (y - c0)) / det
                    v = ((b1 - b0) * (y - c0) - (x - b0) * (c1 - c0)) / det
                    if u < 0 or v < 0 or u + v > 1:
                        continue
                    h = t[i, 0, a] + u * (t[i, 1, a] - t[i, 0, a]) + v * (t[i, 2, a] - t[i, 0, a])
                    if h > q[p, a]:
                        aus[p] |= plus
                    elif h < q[p, a]:
                        aus[p] |= minus


def freie_seiten(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """In wie viele der sechs Achsrichtungen man von jedem Punkt q (n, 3) aus freie Sicht hat, ohne auf ein Dreieck zu treffen."""
    if not len(q):
        return np.zeros(0, np.int8)
    t, q = np.ascontiguousarray(t, np.float64), np.ascontiguousarray(q, np.float64)
    aus = np.zeros(len(q), np.uint8)
    lo, hi = q.min(0) - 1e-9, q.max(0) + 1e-9
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        weite = max(np.sqrt((hi - lo)[b] * (hi - lo)[c] / max(len(q) / 2, 1)), (hi - lo).max() / 1500, 1e-12)
        n0, n1 = int((hi - lo)[b] / weite) + 1, int((hi - lo)[c] / weite) + 1
        feld = ((q[:, b] - lo[b]) / weite).astype(np.int64) * n1 + ((q[:, c] - lo[c]) / weite).astype(np.int64)
        ordnung = np.lexsort((q[:, c], feld))
        beginn = np.searchsorted(feld[ordnung], np.arange(n0 * n1 + 1))
        _verdeckt(t, q, a, ordnung, beginn, lo, weite, n0, n1, aus)
    return 6 - ANZAHL[aus]


def _normalen(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-300)[:, None], a / 2


def _punkte_auf(t, wahl, rng):
    u, v = rng.random((2, len(wahl)))
    um = u + v > 1
    u[um], v[um] = 1 - u[um], 1 - v[um]
    d = t[wahl]
    return d[:, 0] + u[:, None] * (d[:, 1] - d[:, 0]) + v[:, None] * (d[:, 2] - d[:, 0])


def _stuecke(t, gr):
    """Zusammenhängende Flächenstücke mit einheitlichem Umlaufsinn: Nummer je Dreieck."""
    _, nr = np.unique(np.round(t.reshape(-1, 3) / (1e-5 * gr)).astype(np.int64), axis=0, return_inverse=True)
    nr = nr.reshape(-1, 3).astype(np.int64)
    a, b = nr.ravel(), nr[:, [1, 2, 0]].ravel()
    d = np.repeat(np.arange(len(t)), 3)
    n = nr.max() + 1
    schl = np.minimum(a, b) * n + np.maximum(a, b)
    o = np.argsort(schl, kind="stable")
    s = schl[o]
    # Kanten mit genau zwei Dreiecken, die sie gegensinnig durchlaufen
    erst = np.nonzero(np.r_[True, s[1:] != s[:-1]])[0]
    zahl = np.diff(np.r_[erst, len(s)])
    e = erst[zahl == 2]
    p, q = o[e], o[e + 1]
    gut = (a[p] == b[q]) & (a[p] != b[p])
    p, q = d[p[gut]], d[q[gut]]
    return connected_components(coo_matrix((np.ones(len(p)), (p, q)), (len(t),) * 2), directed=False)[1]


def lose_ausrichten(m):
    """Dreht lose Flächen so, dass ihre Normalen nach außen zeigen.

    Flächen, die zu keinem Volumenkörper gehören, haben in STEP-Dateien keinen verlässlichen Umlaufsinn. Zeigen sie nach innen, liegt
    die Strömung für die Anzeige unter der Haut, und ihre Fläche fehlt im Widerstand.
    """
    lose = np.nonzero(m.koerper < 0)[0]
    if not len(lose):
        return m
    alle = m.dreiecke.astype(np.float64)
    t = alle[lose]
    gr = float(np.linalg.norm(np.ptp(alle.reshape(-1, 3), axis=0)))
    n, fl = _normalen(t)
    stueck = _stuecke(t, gr)
    k = stueck.max() + 1
    # je Stück mehrere Stichproben, nach Fläche verteilt
    je = int(np.clip(60_000 // k, 3, 24))
    o = np.argsort(stueck, kind="stable")
    summe = np.cumsum(fl[o] + 1e-300)
    ende = np.searchsorted(stueck[o], np.arange(k), side="right") - 1
    unten = np.r_[0.0, summe[ende[:-1]]]
    rng = np.random.default_rng(6)
    ziel = unten[:, None] + (np.arange(je) + rng.random((k, je))) / je * (summe[ende] - unten)[:, None]
    wahl = o[np.minimum(np.searchsorted(summe, ziel.ravel()), len(o) - 1)]
    p, ab = _punkte_auf(t, wahl, rng), 1.5e-4 * gr
    frei = freie_seiten(alle, np.concatenate([p + ab * n[wahl], p - ab * n[wahl]]))
    stimme = np.bincount(stueck[wahl], np.sign(frei[:len(p)].astype(float) - frei[len(p):]), k)
    dreh = stimme[stueck] < 0
    if not dreh.any():
        return m
    neu = m.dreiecke.copy()
    neu[lose[dreh]] = neu[lose[dreh]][:, ::-1]
    return replace(m, dreiecke=neu)


def aussenhaut(t: np.ndarray, anzahl: int = 40_000):
    """Gleichmäßig nach Fläche verteilte Punkte, die von außen zu sehen sind, mit nach außen gerichteten Normalen.

    Was im Inneren liegt (Elektronik, Rippen, Innenseiten hohler Teile), bleibt weg. Bleche ohne Dicke bekommen Punkte auf beiden Seiten.
    """
    leer = np.zeros((0, 3), np.float32)
    if not len(t):
        return leer, leer
    t = np.ascontiguousarray(t, np.float64)
    gr = float(np.linalg.norm(np.ptp(t.reshape(-1, 3), axis=0)))
    n, fl = _normalen(t)
    summe = np.cumsum(fl)
    if not summe[-1] > 0:
        return leer, leer
    rng, ab = np.random.default_rng(7), 3e-4 * gr
    ps, ns, haben, probe = [], [], 0, anzahl
    for _ in range(4):
        wahl = np.minimum(np.searchsorted(summe, (np.arange(probe) + rng.random(probe)) / probe * summe[-1]), len(t) - 1)
        p = _punkte_auf(t, wahl, rng)
        frei = freie_seiten(t, np.concatenate([p + ab * n[wahl], p - ab * n[wahl]]))
        vorn, hinten = frei[:probe], frei[probe:]
        for m, s in ((vorn > 0, 1.0), ((hinten > 2) & (hinten >= vorn), -1.0)):
            ps.append(p[m])
            ns.append(s * n[wahl[m]])
            haben += int(m.sum())
        if haben > 0.4 * anzahl:
            break
        probe = int(np.clip(1.2 * probe * anzahl / max(haben, 1), 2 * probe, 8 * anzahl))
    p, n = np.concatenate(ps), np.concatenate(ns)
    if len(p) > anzahl:
        w = np.sort(rng.permutation(len(p))[:anzahl])
        p, n = p[w], n[w]
    return p.astype(np.float32), n.astype(np.float32)
