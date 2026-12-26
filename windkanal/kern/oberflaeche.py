"""Auswertung auf der Modelloberfläche, Stromlinien, Partikel und Wirbel.

Diese Funktionen laufen im Fenster-Thread, während die Simulation rechnen darf. Sie sind deshalb
bewusst nicht parallel: Nicht jede numba-Threadschicht verträgt gleichzeitige Aufrufe.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .geometrie import Flugzeug
from .simulation import Stroemungsfeld


def verfeinern(t: np.ndarray, h: float, hoechstens: int = 900_000):
    """Teilt lange Dreiecke, bis keine Kante länger als h ist. Liefert (dreiecke, herkunft)."""
    herk = np.arange(len(t))
    fertig_t, fertig_h = [], []
    for _ in range(24):
        k = np.stack([np.linalg.norm(t[:, (i + 1) % 3] - t[:, i], axis=1) for i in range(3)], 1)
        lang = k.max(1) > h
        fertig_t.append(t[~lang])
        fertig_h.append(herk[~lang])
        t, herk, k = t[lang], herk[lang], k[lang]
        if len(t) == 0 or sum(map(len, fertig_t)) + 2 * len(t) > hoechstens:
            break
        i = k.argmax(1)
        r = np.arange(len(t))
        a, b, c = t[r, i], t[r, (i + 1) % 3], t[r, (i + 2) % 3]
        m = (a + b) / 2
        t = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        herk = np.concatenate([herk, herk])
    if len(t):
        fertig_t.append(t)
        fertig_h.append(herk)
    return np.concatenate(fertig_t), np.concatenate(fertig_h)


@njit(cache=True, nogil=True)
def _abtasten(p, feld, fest, urspr, dx, spiegeln):
    """Trilinear, feste Zellen ausgenommen. feld: (q, nx, ny, nz)."""
    nq, nx, ny, nz = feld.shape
    aus = np.zeros((len(p), nq), np.float32)
    for n in range(len(p)):
        y = p[n, 1]
        vz = 1.0
        if spiegeln and y < 0:
            y, vz = -y, -1.0
        gx, gy, gz = (p[n, 0] - urspr[0]) / dx, (y - urspr[1]) / dx, (p[n, 2] - urspr[2]) / dx
        i = min(max(int(np.floor(gx)), 0), nx - 2)
        j = min(max(int(np.floor(gy)), 0), ny - 2)
        k = min(max(int(np.floor(gz)), 0), nz - 2)
        fx, fy, fz = gx - i, gy - j, gz - k
        s = 0.0
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    if fest[i + a, j + b, k + c]:
                        continue
                    w = (fx if a else 1 - fx) * (fy if b else 1 - fy) * (fz if c else 1 - fz)
                    if w <= 0:
                        continue
                    s += w
                    for q in range(nq):
                        aus[n, q] += w * feld[q, i + a, j + b, k + c]
        if s > 1e-4:
            for q in range(nq):
                aus[n, q] /= s
        if nq >= 3 and vz < 0:
            aus[n, 1] = -aus[n, 1]
    return aus


def auf_oberflaeche(f: Flugzeug, s: Stroemungsfeld, t: np.ndarray, normalen: np.ndarray):
    """Druckbeiwert und wandnahe Geschwindigkeit an den Punkten t (n,3) mit Außennormalen.

    Liefert (cp, rueckstroemung): rueckstroemung 1 = abgelöst, 0 = anliegend.
    """
    p1 = t + 1.1 * s.dx * normalen
    cp = _abtasten(p1, s.cp[None], s.fest, s.urspr, s.dx, s.halb)[:, 0]
    cp2 = _abtasten(t + 1.9 * s.dx * normalen, s.cp[None], s.fest, s.urspr, s.dx, s.halb)[:, 0]
    u = _abtasten(p1, s.u, s.fest, s.urspr, s.dx, s.halb)
    a = np.radians(s.alpha)
    r = np.array([np.cos(a), 0, np.sin(a)]) if s.v_flug > 0 else np.array([0, 0, -1.0])
    tang = r - (normalen @ r)[:, None] * normalen
    laenge = np.linalg.norm(tang, axis=1)
    tang /= np.maximum(laenge, 1e-6)[:, None]
    ut = (u * tang).sum(1)
    # Staupunkte und Kanten quer zur Strömung zählen nicht
    rueck = np.where(laenge > 0.75, np.clip((0.06 - ut) / 0.10, 0, 1), 0)
    return 1.35 * cp - 0.35 * cp2, rueck


def oberflaechenbahnen(p, n, s: Stroemungsfeld, anzahl: int, lang: float, schritte: int = 46):
    """Wege der Luft dicht über der Oberfläche (für die Animation auf dem Modell).

    p, n: gleichmäßig verteilte Punkte der Außenhaut mit Normalen (``aussen.aussenhaut``). Liefert (punkte (m, k, 3), zeit (m, k),
    gültig (m, k)); zeit ist der Weg der Bezugsgeschwindigkeit bis zu dieser Stelle in Metern.
    """
    if not len(p):
        return np.zeros((0, schritte + 1, 3), np.float32), np.zeros((0, schritte + 1), np.float32), np.zeros((0, schritte + 1), bool)
    p, n = np.asarray(p, np.float64), np.asarray(n, np.float64)
    rng = np.random.default_rng(4)
    kand = np.arange(len(p))
    # gleichmäßig über die Fläche: je Raumwürfel nur wenige Startpunkte
    kante = max(np.ptp(p, axis=0).max() / 90, 1e-6)
    wuerfel = np.floor(p[kand] / kante).astype(np.int64) @ np.array([1, 4096, 4096**2])
    seite = (np.abs(n[kand]).argmax(1) * 2 + (n[kand][np.arange(len(kand)), np.abs(n[kand]).argmax(1)] > 0)).astype(np.int64)
    misch = rng.permutation(len(kand))
    _, erst = np.unique((wuerfel * 6 + seite)[misch], return_index=True)
    i = kand[misch[erst]]
    i = i[rng.permutation(len(i))[:anzahl]]
    baum = cKDTree(p)
    h = lang / schritte
    weit = 2.5 * h + 0.012 * float(np.ptp(p, axis=0).max())
    x, nn = p[i].astype(float), n[i].astype(float)
    ab = 0.0025 * float(np.linalg.norm(np.ptp(p, axis=0)))            # knapp über der Fläche, damit nichts flimmert
    aus = np.zeros((len(i), schritte + 1, 3), np.float32)
    zeit = np.zeros((len(i), schritte + 1), np.float32)
    gut = np.zeros((len(i), schritte + 1), bool)
    lebt = np.ones(len(i), bool)
    aus[:, 0], gut[:, 0] = x + ab * nn, True
    for k in range(1, schritte + 1):
        u = _abtasten(x + 1.25 * s.dx * nn, s.u, s.fest, s.urspr, s.dx, s.halb)
        u = u - (u * nn).sum(1, keepdims=True) * nn
        t = np.linalg.norm(u, axis=1)
        lebt &= t > 0.05
        if not lebt.any():
            break
        y = x + h * u / np.maximum(t, 1e-6)[:, None]
        d, j = baum.query(y, k=8)
        passt = (n[j] * nn[:, None]).sum(2) > 0.35                    # auf derselben Seite dünner Teile bleiben
        d = np.where(passt, d, np.inf)
        b = d.argmin(1)
        r = np.arange(len(y))
        lebt &= np.isfinite(d[r, b]) & (d[r, b] < weit)
        j = np.where(np.isfinite(d[r, b]), j[r, b], 0)
        nj = n[j]
        y = y - ((y - p[j]) * nj).sum(1, keepdims=True) * nj
        x, nn = np.where(lebt[:, None], y, x), np.where(lebt[:, None], nj, nn)
        aus[:, k], gut[:, k] = x + ab * nn, lebt
        zeit[:, k] = zeit[:, k - 1] + h / np.maximum(t, 0.12)
    return aus, zeit, gut


def ablose_auswertung(f: Flugzeug, s: Stroemungsfeld) -> dict:
    """Anteil abgelöster Oberfläche je Teil und Ort der größten Ablösung."""
    if f.typ == "drohne":                    # stumpfe Rahmen lösen immer ab, das ist im Widerstand enthalten
        return {}
    t = f.dreiecke
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fl = np.linalg.norm(n, axis=1)
    n /= fl[:, None]
    fl = fl / 2
    _, r = auf_oberflaeche(f, s, t.mean(1), n)
    aus = {}
    for name, m in (("fluegel", f.dreieck_teil == 0), ("rumpf", f.dreieck_teil >= 100)):
        if not m.any():
            continue
        w = fl[m] * r[m]
        ges = fl[m].sum()
        ort = None
        if w.sum() > 0:
            p = t[m].mean(1)
            re = p[:, 1] >= -1e-6
            if w[re].sum() > 0:
                ort = (p[re] * w[re, None]).sum(0) / w[re].sum()
        aus[name] = (float(w.sum() / ges), ort)
    return aus


# ----------------------------------------------------------------- Linien und Partikel
@njit(cache=True, nogil=True, fastmath=True)
def _u(p0, p1, p2, feld, urspr, dx, spiegeln):
    vz = 1.0
    if spiegeln and p1 < 0:
        p1, vz = -p1, -1.0
    nx, ny, nz = feld.shape[1:]
    gx, gy, gz = (p0 - urspr[0]) / dx, (p1 - urspr[1]) / dx, (p2 - urspr[2]) / dx
    if gx < 0 or gy < 0 or gz < 0 or gx >= nx - 1 or gy >= ny - 1 or gz >= nz - 1:
        return 0.0, 0.0, 0.0, False
    i, j, k = int(gx), int(gy), int(gz)
    fx, fy, fz = gx - i, gy - j, gz - k
    a = np.zeros(3)
    for q in range(3):
        h = feld[q]
        a[q] = ((1 - fx) * ((1 - fy) * ((1 - fz) * h[i, j, k] + fz * h[i, j, k + 1])
                            + fy * ((1 - fz) * h[i, j + 1, k] + fz * h[i, j + 1, k + 1]))
                + fx * ((1 - fy) * ((1 - fz) * h[i + 1, j, k] + fz * h[i + 1, j, k + 1])
                        + fy * ((1 - fz) * h[i + 1, j + 1, k] + fz * h[i + 1, j + 1, k + 1])))
    return a[0], a[1] * vz, a[2], True


@njit(cache=True, nogil=True, fastmath=True)
def stromlinien(saat, feld, urspr, dx, spiegeln, schritt, n_vor, n_zurueck):
    """Verfolgt Linien von den Saatpunkten vorwärts und rückwärts (RK2). Liefert Punkte, Tempo, Gültigkeit."""
    m = len(saat)
    n = n_vor + n_zurueck + 1
    p = np.zeros((m, n, 3), np.float32)
    v = np.zeros((m, n), np.float32)
    von, bis = np.zeros(m, np.int64), np.zeros(m, np.int64)
    for i in range(m):
        x0, y0, z0 = saat[i, 0], saat[i, 1], saat[i, 2]
        a, b, c, ok = _u(x0, y0, z0, feld, urspr, dx, spiegeln)
        mitte = n_zurueck
        p[i, mitte, 0], p[i, mitte, 1], p[i, mitte, 2] = x0, y0, z0
        v[i, mitte] = np.sqrt(a * a + b * b + c * c)
        von[i], bis[i] = mitte, mitte
        for ri in (1, -1):
            x, y, z = x0, y0, z0
            for s in range(n_vor if ri > 0 else n_zurueck):
                a, b, c, ok = _u(x, y, z, feld, urspr, dx, spiegeln)
                t = np.sqrt(a * a + b * b + c * c)
                if not ok or t < 0.04:
                    break
                h = ri * schritt / max(t, 0.25)
                a2, b2, c2, ok = _u(x + h / 2 * a, y + h / 2 * b, z + h / 2 * c, feld, urspr, dx, spiegeln)
                if not ok:
                    break
                x, y, z = x + h * a2, y + h * b2, z + h * c2
                k = mitte + ri * (s + 1)
                p[i, k, 0], p[i, k, 1], p[i, k, 2] = x, y, z
                v[i, k] = np.sqrt(a2 * a2 + b2 * b2 + c2 * c2)
                if ri > 0:
                    bis[i] = k
                else:
                    von[i] = k
    return p, v, von, bis


@njit(cache=True, nogil=True, fastmath=True)
def partikel_schritt(p, alter, tempo, f0, f1, misch, urspr, dx, spiegeln, dt, saat, x_ende, zufall):
    """Bewegt Partikel um dt (in Metern bei Anströmgeschwindigkeit 1) durch das Feld (1-misch)*f0 + misch*f1."""
    for i in range(len(p)):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        a, b, c, ok = _u(x, y, z, f0, urspr, dx, spiegeln)
        if ok:
            a1, b1, c1, _ = _u(x, y, z, f1, urspr, dx, spiegeln)
            a, b, c = (1 - misch) * a + misch * a1, (1 - misch) * b + misch * b1, (1 - misch) * c + misch * c1
            x1, y1, z1 = x + dt * a, y + dt * b, z + dt * c
            a2, b2, c2, ok2 = _u(x1, y1, z1, f0, urspr, dx, spiegeln)
            if ok2:
                a, b, c = (a + a2) / 2, (b + b2) / 2, (c + c2) / 2
        t = np.sqrt(a * a + b * b + c * c)
        alter[i] += 1
        if not ok or x > x_ende or (t < 0.03 and alter[i] > 30):
            j = int(zufall[i] * len(saat)) % len(saat)
            p[i, 0] = saat[j, 0]
            p[i, 1], p[i, 2] = saat[j, 1], saat[j, 2]
            alter[i] = 0
            tempo[i] = 1.0
        else:
            p[i, 0], p[i, 1], p[i, 2] = x + dt * a, y + dt * b, z + dt * c
            tempo[i] = t


@njit(cache=True, nogil=True, fastmath=True)
def q_kriterium(u, fest, dx):
    """Wirbelstärke-Kriterium Q, mit dx² skaliert; > 0 = Wirbelkern."""
    _, nx, ny, nz = u.shape
    q = np.zeros((nx, ny, nz), np.float32)
    for i in range(1, nx - 1):
        g = np.zeros((3, 3))
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if fest[i, j, k] or fest[i - 1, j, k] or fest[i + 1, j, k] or fest[i, j - 1, k] or fest[i, j + 1, k] \
                        or fest[i, j, k - 1] or fest[i, j, k + 1]:
                    continue
                for a in range(3):
                    g[a, 0] = (u[a, i + 1, j, k] - u[a, i - 1, j, k]) / 2
                    g[a, 1] = (u[a, i, j + 1, k] - u[a, i, j - 1, k]) / 2
                    g[a, 2] = (u[a, i, j, k + 1] - u[a, i, j, k - 1]) / 2
                s = 0.0
                for a in range(3):
                    for b in range(3):
                        s -= 0.5 * g[a, b] * g[b, a]
                q[i, j, k] = s / (dx * dx)
    return q
