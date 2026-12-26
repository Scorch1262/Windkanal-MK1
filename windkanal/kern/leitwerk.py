"""Leitwerk von Hand auswählen: Die angeklickte Fläche wird von der Klickstelle aus nach innen und außen verfolgt.

Die automatische Suche in ``geometrie`` geht von den Flügelspitzen aus und lässt kleine, sehr gestreckte oder verbaute Flächen aus.
Hier ist bekannt, dass an der Klickstelle ein Leitwerk ist. Deshalb genügen viel weitere Grenzen.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from . import geometrie as G

AUTO, HOEHE, SEITE, V, KEIN = "auto", "hoehe", "seite", "vleit", "kein"
NAMEN = {AUTO: "automatisch", HOEHE: "Höhenleitwerk", SEITE: "Seitenleitwerk", V: "V-Leitwerk", KEIN: "kein Leitwerk"}
ROLLEN = {HOEHE: "Höhenleitwerk", SEITE: "Seitenleitwerk", V: "V-Leitwerk", "ente": "Entenflügel"}
FEIN = 25                              # Schnitte je Flächentiefe
TRAGFLUEGEL = "Das ist der Tragflügel. Bitte auf das Leitwerk klicken."
NICHTS = "Hier ist keine Leitwerksfläche zu erkennen. Bitte mitten auf eine Leitwerkshälfte klicken."


@dataclass
class Marke:
    """Eine angeklickte Stelle. ort: Dateikoordinaten [mm], gilt damit für jede Lage und jeden Maßstab."""
    ort: np.ndarray
    art: str = AUTO


# ----------------------------------------------------------------------- eine Fläche verfolgen
@njit(cache=True, nogil=True)
def _im_kasten(t, lo, hi):
    """Welche Dreiecke in den Kasten hineinragen."""
    aus = np.empty(len(t), np.bool_)
    for i in range(len(t)):
        drin = True
        for a in range(3):
            x, y, z = t[i, 0, a], t[i, 1, a], t[i, 2, a]
            drin &= min(x, y, z) < hi[a] and max(x, y, z) > lo[a]
        aus[i] = drin
    return aus


@njit(cache=True, nogil=True)
def _gedreht(t, p, M, weit):
    """Dreiecke mit |z'| < weit im Achsenkreuz M um die Stelle p."""
    aus, n = np.empty((1024, 3, 3)), 0
    q = np.empty((3, 3))
    for i in range(len(t)):
        for e in range(3):
            for a in range(3):
                q[e, a] = M[a, 0] * (t[i, e, 0] - p[0]) + M[a, 1] * (t[i, e, 1] - p[1]) + M[a, 2] * (t[i, e, 2] - p[2])
        if min(q[0, 2], q[1, 2], q[2, 2]) < weit and max(q[0, 2], q[1, 2], q[2, 2]) > -weit:
            if n == len(aus):
                neu = np.empty((2 * n, 3, 3))
                neu[:n] = aus
                aus = neu
            aus[n] = q
            n += 1
    return aus[:n].copy()


def _nahe(t, p, weit):
    """Dreiecke in der Umgebung der Stelle p."""
    return t[_im_kasten(t, p - weit, p + weit)]


def _zuschneiden(seg, x0, x1, z0, z1):
    """Strecken auf ein Fenster kürzen."""
    if not len(seg):
        return seg
    a, d = seg[:, 0], seg[:, 1] - seg[:, 0]
    von, bis = np.zeros(len(seg)), np.ones(len(seg))
    for i, (lo, hi) in enumerate(((x0, x1), (z0, z1))):
        q = np.where(np.abs(d[:, i]) < 1e-15, 1e-15, d[:, i])
        u, v = (lo - a[:, i]) / q, (hi - a[:, i]) / q
        von, bis = np.maximum(von, np.minimum(u, v)), np.minimum(bis, np.maximum(u, v))
    ok = von < bis
    return np.stack([a[ok] + von[ok, None] * d[ok], a[ok] + bis[ok, None] * d[ok]], 1)


def _kasten(q):
    return q[:, :, 0].min(), q[:, :, 0].max(), q[:, :, 1].min(), q[:, :, 1].max()


def _abstand(seg, p):
    """Kleinster Abstand eines Punkts von Strecken."""
    a, d = seg[:, 0], seg[:, 1] - seg[:, 0]
    f = np.clip(((p - a) * d).sum(1) / np.maximum((d**2).sum(1), 1e-30), 0, 1)
    return float(np.linalg.norm(a + f[:, None] * d - p, axis=1).min())


def _umriss(seg, kasten, punkt=None):
    """Umriss, der an den vorigen (kasten) anschließt oder dem Punkt am nächsten liegt."""
    x0, x1, z0, z1 = kasten
    best = None
    for _ in range(4):
        g = x1 - x0
        f = (x0 - 0.6 * g, x1 + 0.6 * g, z0 - 0.5 * g, z1 + 0.5 * g)
        s, d = _zuschneiden(seg, *f), g / 150
        teile = G._verbinde_ruder(G._teile(s, d), d, 0.10)
        if not teile:
            return None
        if punkt is not None:
            best = min(teile, key=lambda q: _abstand(q, punkt))
        else:
            ueber = [min(kasten[1], b) - max(kasten[0], a) for a, b, _, _ in map(_kasten, teile)]
            i = int(np.argmax(ueber))
            if ueber[i] <= 0:
                return None
            best = teile[i]
        a, b, _, _ = _kasten(best)
        links, rechts = a < f[0] + 2 * d, b > f[1] - 2 * d
        if not (links or rechts):
            break
        x0, x1 = (min(a, x0) if links else x0), (max(b, x1) if rechts else x1)
    return best


def _verdeckt(seg, kasten, d) -> bool:
    """Liegt der Umriss im Inneren eines anderen Teils, zum Beispiel im Rumpf?"""
    a, b, c, e = kasten
    m = seg.mean(1)
    seg = seg[~((m[:, 0] > a - d) & (m[:, 0] < b + d) & (m[:, 1] > c - d) & (m[:, 1] < e + d))]
    if not len(seg):
        return False
    p = np.stack([a + (b - a) * np.array([0.3, 0.5, 0.7]), np.full(3, (c + e) / 2)], 1)
    lo, hi = seg.reshape(-1, 2).min(0), seg.reshape(-1, 2).max(0)
    if ((p < lo) | (p > hi)).any(1).sum() > 1:
        return False
    lo = lo - 3 * d
    n = np.ceil((hi + 3 * d - lo) / d).astype(int) + 1
    anz = np.maximum(2, np.ceil(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) / (0.5 * d)).astype(int) + 1)
    r = np.repeat(np.arange(len(seg)), anz)
    f = (np.arange(len(r)) - np.repeat(np.cumsum(anz) - anz, anz)) / (np.repeat(anz, anz) - 1)
    ij = ((seg[r, 0] + f[:, None] * (seg[r, 1] - seg[r, 0]) - lo) / d).astype(int)
    bild = np.zeros(n, bool)
    bild[ij[:, 0], ij[:, 1]] = True
    bild = G.fuellen(G.weiten(bild))
    k = ((p - lo) / d).astype(int)
    drin = ((k >= 0) & (k < n)).all(1)
    return int(bild[k[drin, 0], k[drin, 1]].sum()) >= 2


@dataclass
class _Kette:
    schnitte: list                     # aufsteigend nach s
    unten_koerper: bool                # endet am kleinen Ende an einem Körper
    oben_koerper: bool
    M: np.ndarray
    p0: np.ndarray

    @property
    def s(self):
        return np.array([c.s for c in self.schnitte])

    @property
    def flaeche(self):
        return float(np.trapezoid([c.tiefe for c in self.schnitte], self.s))

    @property
    def tiefe(self):
        return float(np.median([c.tiefe for c in self.schnitte]))

    def stellen(self):
        """Schnitte, von denen aus sich die Fläche noch einmal verfolgen lässt: (Mitte, Tiefe, Dicke), die beste zuerst."""
        n = len(self.schnitte)
        for a in (0.5, 0.35, 0.65, 0.2, 0.8):
            c = self.schnitte[int(a * (n - 1))]
            yield np.mean(self.welt(c), 0), c.tiefe, c.dicke * c.tiefe

    def welt(self, c):
        """Nase und Ende eines Schnitts in flugzeugfesten Achsen."""
        return c.nase @ self.M + self.p0, c.ende @ self.M + self.p0

    @property
    def neigung(self):
        """Tatsächliche Neigung der Fläche gegen die Waagrechte [°], zwischen -90 und 90."""
        p = np.array([np.mean(self.welt(c), 0) for c in self.schnitte])
        _, _, v = np.linalg.svd((p - p.mean(0))[:, 1:], full_matrices=False)
        w = float(np.degrees(np.arctan2(v[0, 1], v[0, 0])))
        return w - 180 if w > 90 else w + 180 if w <= -90 else w


def _verfolge(t, p, w, laenge, fein=FEIN, mass=None) -> _Kette | None:
    """Verfolgt die Fläche an der Stelle p in Schnitten quer zur Richtung (0, cos w, sin w).

    Es gibt nur rechte Hälften: Liegende und schräge Flächen enden an der Mittelebene y = 0.
    mass: (Tiefe, Dicke), wenn p die Mitte eines schon bekannten Schnitts ist, sonst liegt p auf der Haut.
    """
    c, s = np.cos(np.radians(w)), np.sin(np.radians(w))
    M = np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])
    # Tiefe an der Klickstelle: ein Rumpfanschluss oder ein Beschlag kann den ersten Schnitt stören, deshalb mehrere Versuche
    kern = _gedreht(t, p, M, 0.12 * laenge)
    if not len(kern):
        return None
    schritt = 0.004 * laenge
    versuche = [k * schritt for k in (0.03, 1, -1, 2, -2, 4, -4, 7, -7)]
    anfang = None
    for s0, seg in zip(versuche, G.schnittfolge(kern, 1, versuche)):
        if not len(seg):
            continue
        if mass:
            u = _umriss(seg, (-0.5 * mass[0], 0.5 * mass[0], -0.6 * mass[1], 0.6 * mass[1]))
        elif _abstand(seg, np.zeros(2)) < 0.002 * laenge + 0.3 * abs(s0):
            u = _umriss(seg, (-0.05 * laenge, 0.05 * laenge, -0.01 * laenge, 0.01 * laenge), np.zeros(2))
        else:
            u = None
        if u is None:
            continue
        k = _kasten(u)
        g = k[1] - k[0]
        pr = G._profil(u, s0, False)
        if pr is None or g > 0.5 * laenge or g < 0.008 * laenge or pr.dicke > 0.45 or _verdeckt(seg, k, laenge / 250):
            continue
        if mass and not (0.7 * mass[0] < g < 1.3 * mass[0] and k[3] - k[2] < 1.8 * mass[1] + 0.03 * g):
            continue
        if anfang is None or g < 0.8 * (anfang[1][1] - anfang[1][0]):              # am Ansatz verbreitert: lieber weiter außen beginnen
            anfang = (s0, k)
            if s0 == versuche[0]:
                break
    if anfang is None:
        return None
    s0, k0 = anfang
    g0 = k0[1] - k0[0]
    weit = 1.6 * g0
    q = kern[(kern[:, :, 2].min(1) < weit) & (kern[:, :, 2].max(1) > -weit)] if weit < 0.12 * laenge else _gedreht(t, p, M, weit)
    lo, hi = float(q[:, :, 1].min()), float(q[:, :, 1].max())
    if c > 0.15:
        lo = max(lo, -p[1] / c)
    ds = max(g0 / fein, (hi - lo) / 700)
    zweige = []
    for vz, grenze in ((-1, lo), (1, hi)):
        orte = s0 + vz * ds * np.arange(0 if vz > 0 else 1, max(int(vz * (grenze - s0) / ds), 0) + 1)
        zweige.append(_zweig(q, orte, k0, laenge, fein))
    schnitte = zweige[0][0][::-1] + zweige[1][0]
    if len(schnitte) < 8 and fein < 3 * FEIN:                # niedrige, lange Flosse: enger schneiden
        return _verfolge(t, p, w, laenge, 3 * fein, mass)
    if len(schnitte) < 4:
        return None
    return _Kette(schnitte, zweige[0][1], zweige[1][1], M, p)


def _zweig(q, orte, kasten, laenge, fein):
    """Schnitte von der Klickstelle aus in eine Richtung, bis die Fläche aufhört. Liefert (schnitte, endet_an_koerper)."""
    aus, tiefen, vorher, luecke, koerper = [], [], kasten, 0, False
    weg = []                                                      # (s, Mitte der Tiefe, Mitte der Dicke) der letzten Schnitte
    schritt = abs(orte[1] - orte[0]) if len(orte) > 1 else 0.0
    hoehe = kasten[3] - kasten[2]
    for anf in range(0, len(orte), 40):
        for s, seg in zip(orte[anf:anf + 40], G.schnittfolge(q, 1, orte[anf:anf + 40])):
            u = _umriss(seg, vorher) if len(seg) else None
            stoert, gut = False, False
            if u is not None:
                a, b, c, e = _kasten(u)
                g, tol = b - a, 0.04 * (vorher[1] - vorher[0]) + 1.1 * schritt
                alt = tiefen or [kasten[1] - kasten[0]]
                erwart = alt[-1] + (np.mean(np.diff(alt[-5:])) if len(alt) > 4 else 0.0) * (luecke + 1)
                if c > vorher[3] + tol or e < vorher[2] - tol:
                    u = None                                       # ein anderes Teil darüber oder darunter
                elif g > 1.16 * max(erwart, alt[-1]) or e - c > 2.2 * hoehe + 0.06 * g or _verdeckt(seg, (a, b, c, e), laenge / 250):
                    stoert = True
                elif not _geradeaus(weg, s, (a + b) / 2, (c + e) / 2, g, schritt * (luecke + 1), luecke > 1 and abs(g / erwart - 1) > 0.15):
                    stoert = luecke > 0                            # hinter einer Kreuzung geht ein anderes Teil weiter
                elif not (len(alt) >= 5 and g < 0.6 * alt[-1]):
                    pr = G._profil(u, s, False)
                    gut = pr is not None and pr.dicke <= 0.45
            if gut:
                aus.append(pr)
                tiefen.append(g)
                weg.append((s, (a + b) / 2, (c + e) / 2))
                hoehe = 0.7 * hoehe + 0.3 * (e - c)
                vorher, luecke, koerper = (a, b, c, e), 0, False
                continue
            luecke += 1
            koerper |= stoert
            if u is None and not stoert:
                koerper = False                                    # dahinter ist nichts mehr, also ein freies Ende
            if luecke > max(2, 0.22 * fein):                       # so dick darf eine kreuzende Fläche oder ein Beschlag sein
                return aus, koerper
    return aus, koerper


def _geradeaus(weg, s, x, z, g, weit, unpassend) -> bool:
    """Setzt der Schnitt die Fläche ohne Knick fort? Sonst wechselt die Verfolgung an einem X- oder Y-Leitwerk auf den nächsten Arm."""
    if len(weg) < 6:
        return True
    if unpassend:
        return False
    w = np.array(weg[-10:])
    fx, fz = np.polyfit(w[:, 0] - s, w[:, 1], 1)[1], np.polyfit(w[:, 0] - s, w[:, 2], 1)[1]
    return abs(z - fz) < 0.05 * g + 0.6 * weit and abs(x - fx) < 0.12 * g + 0.6 * weit


def _unterschied(a, b) -> float:
    """Winkel zwischen zwei Neigungen [°]; -90 und 90 sind dieselbe."""
    return abs((a - b + 90) % 180 - 90)


def _richtungen(t, p, laenge):
    """Mögliche Neigungen der Fläche an der Stelle p [°], aus den Normalen der Umgebung."""
    aus = []
    for r in (0.008, 0.02, 0.045):
        r *= laenge
        d = _nahe(t, p, r)
        if not len(d):
            continue
        n = np.cross(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0])
        # nur der Teil der Dreiecke in der Nähe zählt: große Dreiecke mit einem Raster aus Punkten abtasten
        g = (np.stack(np.meshgrid(np.arange(6), np.arange(6)), -1).reshape(-1, 2) + 1 / 3) / 6
        g = np.where(g.sum(1, keepdims=True) > 1, 1 - g, g)
        fl = np.linalg.norm(n, axis=1)
        nah = np.zeros(len(d))
        for u, v in g:
            nah += np.linalg.norm(d[:, 0] + u * (d[:, 1] - d[:, 0]) + v * (d[:, 2] - d[:, 0]) - p, axis=1) < r
        gew = np.where(nah > 0, nah / len(g), np.minimum(1.0, r * r / np.maximum(fl, 1e-30)) * 0.02) / np.maximum(fl, 1e-30)
        yz = n[:, 1:]
        T = (yz * gew[:, None]).T @ yz
        ew, ev = np.linalg.eigh(T)
        ny, nz = ev[:, 1]
        w = float(np.degrees(np.arctan2(-ny, nz)))
        w = w - 180 if w > 90 else w + 180 if w <= -90 else w
        aus.append(w)
    aus += [0.0, 90.0]
    einzeln = []
    for w in aus:
        if all(_unterschied(w, x) > 7 for x in einzeln):
            einzeln.append(w)
    return einzeln


def _normale(t, p, weit):
    """Normale des Dreiecks an der Stelle p."""
    d = _nahe(t, p, weit)
    n = np.cross(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0])
    fl = np.linalg.norm(n, axis=1)
    d, n = d[fl > 0], n[fl > 0] / fl[fl > 0, None]
    if not len(d):
        return np.zeros(3)
    # Abstand zur Ebene, dazu der Abstand vom Dreieck, falls p daneben liegt
    hoch = ((p - d[:, 0]) * n).sum(1)
    q, neben = p - hoch[:, None] * n, np.zeros(len(d))
    for i in range(3):
        k = d[:, (i + 1) % 3] - d[:, i]
        neben = np.maximum(neben, -(np.cross(n, k) * (q - d[:, i])).sum(1) / np.linalg.norm(k, axis=1).clip(1e-30))
    return n[int(np.argmin(np.hypot(hoch, neben)))]


def _finde(t, p, laenge) -> _Kette | None:
    """Die Fläche an der Stelle p mit ihrer wahren Neigung."""
    ketten = [k for w in _richtungen(t, p, laenge) if (k := _verfolge(t, p, w, laenge, fein=10))]
    ketten = [k for k in ketten if np.ptp(k.s) > 0.12 * k.tiefe]
    if not ketten:
        return None
    k = max(ketten, key=lambda k: k.flaeche)
    n = _normale(t, p, 0.004 * laenge)
    if np.hypot(n[1], n[2]) > 0.5:                          # wo sich zwei Flächen kreuzen, zählt die angeklickte Haut
        w = np.radians([q.neigung for q in ketten])
        passt = [q for q, a in zip(ketten, np.abs(np.cos(w) * n[2] - np.sin(w) * n[1]) / np.hypot(n[1], n[2])) if a > 0.6]
        if passt and (q := max(passt, key=lambda k: k.flaeche)).flaeche > 0.2 * k.flaeche:
            k = q
    return _noch_einmal(t, k, k.neigung, laenge, fein=10) or k


def _noch_einmal(t, k, w, laenge, **kw) -> _Kette | None:
    """Verfolgt eine schon gefundene Fläche von ihrer Mitte aus neu, mit anderer Schnittrichtung oder feiner."""
    best = None
    for p, *mass in k.stellen():
        n = _verfolge(t, p, w, laenge, mass=mass, **kw)
        if n is not None and (best is None or n.flaeche > best.flaeche):
            best = n
        if best is not None and best.flaeche > 0.75 * k.flaeche:
            break
    return best


# ------------------------------------------------------------------ Flächen fürs Flugzeug daraus machen
def _ausduennen(c, hoechstens=60):
    return c if len(c) <= hoechstens else [c[i] for i in np.unique(np.linspace(0, len(c) - 1, hoechstens).astype(int))]


def _fertig(t, k: _Kette, art, laenge, seite) -> G.Flaeche | None:
    """Macht aus der gefundenen Fläche eine Auftriebsfläche. seite: +1 rechts, -1 links (t und k sind dann gespiegelt), 0 mittig."""
    w = k.neigung
    senkrecht = art == SEITE
    rahmen = 90.0 if senkrecht else 0.0 if abs(w) < 15 else w
    k = _noch_einmal(t, k, rahmen, laenge)
    if k is None:
        return None
    if rahmen not in (0.0, 90.0):                          # noch einmal mit der genaueren Neigung
        k = _noch_einmal(t, k, k.neigung, laenge) or k
        w = k.neigung
    c = []
    for q in k.schnitte:
        nase, ende = k.welt(q)
        o, u = (-q.unten, -q.oben) if senkrecht else (q.oben, q.unten)
        sp = np.array([1, seite or 1, 1])
        if senkrecht and seite < 0:
            o, u = -u, -o
        nase, ende = nase * sp, ende * sp
        c.append(replace(q, s=float(nase[2] if senkrecht else nase[1]), nase=nase, ende=ende, oben=o, unten=u))
    vz, am_koerper = seite or 1, k.unten_koerper
    if senkrecht:                                          # das freie Ende ist außen
        vz = 1
        if k.oben_koerper and not k.unten_koerper:
            vz, am_koerper, c = -1, True, c[::-1]
    f = G._rand_saeubern(G.Flaeche(_ausduennen(c), senkrecht, vz, am_koerper, art, neigung=0.0 if rahmen in (0.0, 90.0) else float(w)))
    f.von_hand = True
    return f if len(f.schnitte) >= 4 else None


def _mitten(f):
    """Punkte auf der Mittelfläche einer Auftriebsfläche."""
    n, e = np.array([c.nase for c in f.schnitte]), np.array([c.ende for c in f.schnitte])
    return np.concatenate([n + a * (e - n) for a in np.linspace(0.05, 0.95, 13)])


def _gleich(f, g) -> bool:
    """Beschreiben zwei Flächen dieselbe Stelle?"""
    a, b = _mitten(f), _mitten(g)
    nah = 0.12 * max(np.median(f.tiefen), np.median(g.tiefen))
    return max((cKDTree(b).query(a)[0] < nah).mean(), (cKDTree(a).query(b)[0] < nah).mean()) > 0.5


def treffer(fl, p) -> G.Flaeche | None:
    """Die schon erkannte Fläche an der Stelle p."""
    best, wert = None, 1.0
    for f in fl:
        d = cKDTree(_mitten(f)).query(p)[0] / (0.16 * np.median(f.tiefen))
        if d < wert:
            best, wert = f, d
    return best


def _paar(t, p, laenge, art):
    """Verfolgt die angeklickte Fläche und ihr Gegenstück. Liefert (flächen, fehlertext)."""
    s = 1 if p[1] >= 0 else -1
    t = np.ascontiguousarray(t, np.float64)
    anders_herum = t * [1.0, -1.0, 1.0]
    spiegel, gegen = (t, anders_herum) if s > 0 else (anders_herum, t)
    k = _finde(spiegel, p * [1, s, 1], laenge)
    if k is None:
        return [], NICHTS
    w = k.neigung
    y = np.array([np.mean(k.welt(c), 0)[1] for c in k.schnitte])
    mittig = abs(np.mean(y)) < 0.12 * k.tiefe + 0.004 * laenge and abs(w) > 60
    if art == HOEHE and abs(w) > 60:
        return [], "Diese Fläche steht senkrecht. Bitte „Seitenleitwerk“ oder „automatisch“ auswählen."
    if art == SEITE and abs(w) < 30:
        return [], "Diese Fläche liegt waagrecht. Bitte „Höhenleitwerk“ oder „automatisch“ auswählen."
    if art == V and not 12 <= abs(w) <= 82:
        return [], f"Diese Fläche liegt {'waagrecht' if abs(w) < 45 else 'senkrecht'}, ein V-Leitwerk steht schräg. Bitte „automatisch“ auswählen."
    anders = None                                                    # Gegenstück auf der anderen Seite
    if not mittig:
        m = np.mean(k.welt(k.schnitte[len(k.schnitte) // 2]), 0)
        nahe = nah_an(gegen, m, 0.35 * k.tiefe)
        kg = _finde(gegen, nahe, laenge) if nahe is not None else None
        if kg is not None and _unterschied(kg.neigung, w) < 12 and 0.4 < kg.flaeche / k.flaeche < 2.5:
            anders = (gegen, kg)
    if art == AUTO:
        art = HOEHE if abs(w) < 15 else SEITE if abs(w) > 78 or mittig else V if anders else HOEHE if abs(w) < 45 else SEITE
    if art == V and anders is None:
        return [], "Zu dieser Fläche fehlt auf der anderen Seite das Gegenstück. Ein V-Leitwerk braucht zwei gleiche Hälften."
    f = _fertig(spiegel, k, art, laenge, 0 if mittig else s)
    if f is None:
        return [], NICHTS
    aus = [f]
    if anders and (g := _fertig(*anders, art, laenge, -s)) is not None and not _gleich(f, g):
        aus.append(g)
    return aus, ""


def nah_an(t, p, weit):
    """Nächster Punkt des Netzes, höchstens weit entfernt."""
    d = _nahe(t, p, weit)
    if not len(d):
        return None
    r = np.random.default_rng(0).random((2, 12))
    r = np.where(r.sum(0) > 1, 1 - r, r)
    q = np.concatenate([d.mean(1), d.reshape(-1, 3), *(d[:, 0] + u * (d[:, 1] - d[:, 0]) + v * (d[:, 2] - d[:, 0]) for u, v in r.T)])
    a = np.linalg.norm(q - p, axis=1)
    i = int(a.argmin())
    return q[i] if a[i] < weit else None


def anwenden(t, fl, marken, laenge):
    """Ergänzt die automatisch gefundenen Flächen um die angeklickten.

    marken: Liste (Ort flugzeugfest [m], Art). Liefert (flächen, fehlertexte); je Marke ein Text, leer = in Ordnung.
    Flächen aus einer Marke tragen deren Nummer in ``marke``.
    """
    fehler, hand = [], []
    for nr, (p, art) in enumerate(marken):
        p = np.asarray(p, float)
        haupt = [f for f in fl if f.rolle == "fluegel"]
        trifft = treffer([*hand, *fl], p)
        if _ist(trifft, haupt):
            rest = [f for f in fl if not f.senkrecht and not _ist(f, haupt)]
            if not rest or max(f.flaeche for f in rest) < 0.3 * trifft.flaeche:
                fehler.append(TRAGFLUEGEL)
                continue
        if art == KEIN:
            if trifft is None:
                fehler.append("Diese Stelle gilt schon nicht als Leitwerk.")
                continue
            weg = [f for f in (trifft, treffer([*hand, *fl], p * [1, -1, 1])) if f is not None and not _ist(f, haupt)]
            fl, hand = ([f for f in x if not _ist(f, weg)] for x in (fl, hand))
            fehler.append("")
            continue
        neu, text = _paar(t, p, laenge, art)
        if any(_gleich(f, g) for f in haupt for g in neu) and not _ist(trifft, haupt):
            neu, text = [], TRAGFLUEGEL
        fehler.append(text)
        if neu:
            for f in neu:
                f.marke = nr
            fl = [f for f in fl if not any(_gleich(f, g) for g in neu)]
            hand = [f for f in hand if not any(_gleich(f, g) for g in neu)] + neu
    if not hand and not any(a == KEIN for _, a in marken):
        return fl, fehler
    fl = [replace(f) for f in fl]                                  # Rollen neu verteilen, ohne die Vorlage zu ändern
    G._rollen(fl, laenge)
    fluegel = [f for f in fl if f.rolle == "fluegel"]
    if fluegel:
        xh = np.mean([f.x_viertel for f in fluegel])
        for f in hand:
            if f.rolle == HOEHE and f.x_viertel < xh:
                f.rolle = "ente"
    return fl + hand, fehler


def _ist(f, menge) -> bool:
    return any(f is g for g in menge)


def klick(t, auto, marken, p, art, laenge):
    """Verarbeitet einen Klick auf die Stelle p.

    auto: automatisch gefundene Flächen, marken: bisherige Marken als (Ort flugzeugfest [m], Art).
    Liefert (Nummern der Marken, die bleiben, ob eine neue Marke dazukommt, Flächen danach, Meldung, ob es geklappt hat).
    """
    alle = list(range(len(marken)))
    fl, _ = anwenden(t, auto, marken, laenge)
    trifft = treffer(fl, p)
    bleibt = alle
    if trifft is not None and trifft.von_hand:                     # zweiter Klick: Marke wieder weg
        bleibt = [i for i in alle if i != trifft.marke]
        if art in (AUTO, KEIN, _art(trifft)):
            fl, _ = anwenden(t, auto, [marken[i] for i in bleibt], laenge)
            danach = treffer(fl, p)
            if art != KEIN or danach is None or danach.rolle == "fluegel":
                wieder = f". Das Teil gilt wieder als {ROLLEN[danach.rolle]}" if danach and danach.rolle in ROLLEN else ""
                return bleibt, False, fl, "Markierung aufgehoben" + wieder, True
    elif trifft is None and art == AUTO:                           # vorher ausgeschlossen: wieder aufnehmen
        for i in alle:
            if marken[i][1] == KEIN and (w := treffer(auto, marken[i][0])) is not None:
                if treffer([w], p) or treffer([w], p * [1, -1, 1]):
                    bleibt = [j for j in alle if j != i]
                    fl, _ = anwenden(t, auto, [marken[j] for j in bleibt], laenge)
                    return bleibt, False, fl, f"Gilt wieder als {ROLLEN.get(w.rolle, 'Tragfläche')}", True
    elif trifft is not None and trifft.rolle in ROLLEN and art in (AUTO, _art(trifft)):
        return alle, False, fl, f"Dieses Teil ist schon als {ROLLEN[trifft.rolle]} erkannt", True
    neu, fehler = anwenden(t, auto, [marken[i] for i in bleibt] + [(p, art)], laenge)
    if fehler[-1]:
        return alle, False, fl, fehler[-1], False
    if art == KEIN:
        return bleibt, True, neu, "Dieses Teil gilt nicht mehr als Leitwerk", True
    f = next(f for f in neu if f.von_hand and f.marke == len(bleibt))
    return bleibt, True, neu, f"{ROLLEN[f.rolle]} markiert", True


def _art(f):
    return HOEHE if f.rolle == "ente" else f.rolle


def _aufzaehlung(namen):
    return " und ".join([", ".join(namen[:-1]), namen[-1]] if len(namen) > 1 else namen)


def _namen(fl):
    aus = []
    for r in (HOEHE, V, SEITE, "ente"):
        n = sum(f.rolle == r for f in fl)
        if n:
            aus.append(f"{n} Seitenleitwerke" if r == SEITE and n > 1 else ROLLEN[r])
    return aus


def uebersicht(fl) -> str:
    """Leitwerke eines Flugzeugs für Bericht und Kennwerte."""
    auto, hand = _namen([f for f in fl if not f.von_hand]), _namen([f for f in fl if f.von_hand])
    return ", ".join(auto + [f"{n} (im Modell angeklickt)" for n in hand]) or "keines erkannt"


def beschreibung(fl) -> str:
    """Welche Leitwerke das Programm gefunden hat, welche von Hand kamen und was fehlt."""
    auto, hand = _namen([f for f in fl if not f.von_hand]), _namen([f for f in fl if f.von_hand])
    if not auto and not hand:
        return "Kein Leitwerk erkannt. Hat das Modell eines, hier auswählen und im 3D-Bild anklicken."
    t = f"Erkannt: {_aufzaehlung(auto)}." if auto else ""
    t += (" " if t else "") + f"Von Hand: {_aufzaehlung(hand)}." if hand else ""
    rollen = {f.rolle for f in fl}
    fehlt = [ROLLEN[r] for r, ersatz in ((HOEHE, {HOEHE, V, "ente"}), (SEITE, {SEITE, V})) if not rollen & ersatz]
    if fehlt:
        t += f" Kein {fehlt[0]} erkannt. Hat das Modell eines, hier anklicken."
    return t


# ------------------------------------------------------------------------------------ für die Anzeige
def haut(f: G.Flaeche) -> np.ndarray:
    """Punkte auf der Oberfläche einer Auftriebsfläche, aus ihren Profilschnitten."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, G.N_PROFIL)))[:, None]
    w, s = np.radians(f.neigung), f.seite
    quer = np.array([0, 1.0, 0]) if f.senkrecht else np.array([0, -np.sin(w) * s, np.cos(w)])
    aus = []
    for c in f.schnitte:
        e = c.ende - c.nase
        hoch = quer - (quer @ e) / (e @ e) * e
        hoch *= c.tiefe / np.linalg.norm(hoch)
        aus += [c.nase + x * e + c.oben[:, None] * hoch, c.nase + x * e + c.unten[:, None] * hoch]
    return np.concatenate(aus)


def punkte_auf(f: G.Flaeche, p: np.ndarray) -> np.ndarray:
    """Welche der Punkte p (n, 3) zu dieser Fläche gehören."""
    h = haut(f)
    weit = max(0.75 * f.spannweite / max(len(f.schnitte) - 1, 1) / max(np.cos(np.radians(f.neigung)), 0.2), 0.022 * float(np.median(f.tiefen)))
    lo, hi = h.min(0) - weit, h.max(0) + weit
    i = np.nonzero(((p >= lo) & (p <= hi)).all(1))[0]
    aus = np.zeros(len(p), bool)
    aus[i[cKDTree(h).query(p[i], distance_upper_bound=weit)[0] < weit]] = True
    return aus
