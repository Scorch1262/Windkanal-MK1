"""Geometrie-Auswertung: Lage, Flügel, Leitwerke, Rumpf – automatisch aus dem Dreiecksnetz.

Flugzeugfeste Achsen: x nach hinten (Nase = 0), y nach rechts, z nach oben. Längen in Metern.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import ndimage

from . import voxel
from .koerperwerte import _kaesten, je_koerper
from .propeller import am_flugzeug_suchen, ohne, rotoren_am_flugzeug, verschmolzene_trennen
from .step_lader import LadeFehler, RohModell

ACHSEN = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
N_PROFIL = 60
HOECHSTENS = 40                     # so viele Umrisse je Schnitt werden als Tragfläche verfolgt


def achse_zu_name(v) -> str:
    v = np.asarray(v, float)
    i = int(np.argmax(np.abs(v)))
    return ("+" if v[i] > 0 else "-") + "XYZ"[i]


# ------------------------------------------------------------------------------- Lage
def drehmatrix(vorne, unten) -> np.ndarray:
    """Matrix R, die Dateikoordinaten in flugzeugfeste Achsen dreht (Zeilen = neue Achsen)."""
    x = -np.asarray(vorne, float)
    x /= np.linalg.norm(x)
    z = -np.asarray(unten, float)
    z = z - x * (z @ x)
    if np.linalg.norm(z) < 1e-6:
        raise LadeFehler("„Vorne“ und „Unten“ dürfen nicht auf derselben Achse liegen.")
    z /= np.linalg.norm(z)
    return np.array([x, np.cross(z, x), z])


def lage_vorschlagen(m: RohModell) -> tuple[str, str]:
    """Schätzt „Vorne“ und „Unten“ aus Symmetrie und Flächenverteilung. Nur ein Vorschlag."""
    t = m.dreiecke
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fl = np.linalg.norm(n, axis=1) / 2
    s = t.mean(1)
    lo, hi = m.grenzen
    groesse = hi - lo
    fehler = []
    for a in range(3):
        mitte = (lo[a] + hi[a]) / 2
        h, _ = np.histogram(s[:, a] - mitte, 80, (-groesse[a] / 2, groesse[a] / 2), weights=fl)
        # zusätzlich die Verteilung der übrigen Koordinaten links/rechts vergleichen
        f = np.abs(h - h[::-1]).sum() / h.sum()
        for b in range(3):
            if b != a:
                r = (lo[b], hi[b] + 1e-9)
                li, _ = np.histogram(s[s[:, a] < mitte, b], 60, r, weights=fl[s[:, a] < mitte])
                re, _ = np.histogram(s[s[:, a] >= mitte, b], 60, r, weights=fl[s[:, a] >= mitte])
                f += np.abs(li - re).sum() / h.sum()
        fehler.append(f - 0.35 * groesse[a] / groesse.max())
    iy = int(np.argmin(fehler))
    rest = [a for a in range(3) if a != iy]
    # Hochachse: Richtung, in der die Oberflächen überwiegend zeigen (Flügel, Leitwerk)
    anteil = [np.abs(n[:, a]).sum() for a in rest]
    iz = rest[int(np.argmax(anteil))]
    ix = [a for a in rest if a != iz][0]
    # vorläufige Lage annehmen, Flächen suchen und daraus die Richtungen ableiten
    ex, ez = np.zeros(3), np.zeros(3)
    ex[ix], ez[iz] = 1.0, 1.0
    R = drehmatrix(-ex, -ez)
    q = t @ R.T
    ql, qh = q.reshape(-1, 3).min(0), q.reshape(-1, 3).max(0)
    q -= np.array([ql[0], (ql[1] + qh[1]) / 2, (ql[2] + qh[2]) / 2])
    gr = qh - ql
    fl = _ketten(q, 1, 1, gr[1] / 2, gr[0], n=60)
    if not fl:
        return achse_zu_name(-ex), achse_zu_name(-ez)
    haupt = max(fl, key=lambda f: f.flaeche)
    xp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, N_PROFIL)))
    lage, woelb = [], []
    for c in haupt.schnitte:
        d = np.maximum(c.oben - c.unten, 0)
        lage.append(np.trapezoid(d * xp, xp) / max(np.trapezoid(d, xp), 1e-12))
        woelb.append(np.trapezoid((c.oben + c.unten) / 2, xp))
    punkte_vorn = 12 * (0.5 - float(np.median(lage)))          # Profile sind vorn dicker als hinten
    for f in fl:
        if f is not haupt and f.flaeche < 0.7 * haupt.flaeche:
            punkte_vorn += np.sign(f.x_viertel - haupt.x_viertel) * 0.4
    def steigung(f):
        c = f.schnitte
        return (c[-1].nase[2] - c[0].nase[2]) / f.spannweite

    # oben: Seitenleitwerk ragt nach oben, Profile sind nach oben gewölbt, Flügel und V-Leitwerk steigen nach außen
    hoch = 0.8 * np.clip(np.median(woelb) / 0.012, -1, 1) + 0.6 * np.clip(steigung(haupt) / 0.05, -1, 1)
    v_form = 0.0                             # V-Leitwerke gibt es in beiden Richtungen, sie zählen deshalb nur wenig
    for f in fl:
        if f is not haupt and f.flaeche > 0.05 * haupt.flaeche:
            if 15 < abs(neigung(f)) < 80:
                v_form += np.sign(neigung(f))
            else:
                hoch += 0.6 * np.clip(steigung(f) / 0.3, -1, 1)
    for seite, null in ((1, -gr[2] / 2), (-1, gr[2] / 2)):
        qq = q.copy()
        qq[:, :, 2] -= null
        for f in _ketten(qq, 2, seite, gr[2], gr[0], n=60):
            tief = np.median(f.tiefen)
            if tief < 0.25 * np.median(haupt.tiefen) or f.flaeche < 0.045 * haupt.flaeche:
                continue                       # Fahrwerksbeine
            seitlich = abs(np.mean([c.nase[1] for c in f.schnitte])) > 0.25 * gr[1]
            if tief > 2.5 * np.median(haupt.tiefen) or not seitlich and abs(f.x_viertel - haupt.x_viertel) < 0.75 * np.median(haupt.tiefen):
                continue                       # Rumpfseite, Räder unter dem Flügel
            if 15 < abs(neigung(f)) < 72:
                v_form += np.sign(neigung(f))
                continue
            innen, aussen = f.schnitte[0].s + null, f.schnitte[-1].s + null
            zf = haupt.schnitte[0].nase[2]
            if abs(aussen - zf) > abs(innen - zf):       # zählt nur in der Richtung, in der die Fläche frei endet
                hoch += seite * np.clip(f.flaeche / haupt.flaeche / 0.12, 0, 1) * 1.2
            punkte_vorn += np.clip((f.x_viertel - haupt.x_viertel) / gr[0], -0.5, 0.5)
    hoch += np.clip(0.3 * v_form, -0.5, 0.5)
    return (achse_zu_name(-ex if punkte_vorn >= 0 else ex), achse_zu_name(-ez if hoch >= 0 else ez))


# -------------------------------------------------------------------------- Datentypen
@dataclass
class Schnitt:
    """Ein Profilschnitt einer Fläche."""
    s: float                 # Lage entlang der Spannweite (y bzw. z) [m]
    nase: np.ndarray         # (3,) Profilnase
    ende: np.ndarray         # (3,) Hinterkante (Mitte)
    tiefe: float
    dicke: float             # relative Dicke
    kante: float             # relative Hinterkantendicke
    oben: np.ndarray         # (N_PROFIL,) normierte Oberseite
    unten: np.ndarray        # (N_PROFIL,)

    @property
    def einstellwinkel(self) -> float:
        d = self.ende - self.nase
        return float(np.degrees(np.arctan2(-d[2], d[0])))


@dataclass
class Flaeche:
    """Auftriebsfläche einer Seite (Flügelhälfte, Leitwerkshälfte, Seitenflosse)."""
    schnitte: list            # von innen nach außen
    senkrecht: bool
    seite: int                # +1 rechts/oben, -1 links/unten
    am_rumpf: bool            # endet innen an einem Körper (dann bis zur Mitte fortgesetzt)
    rolle: str = ""           # fluegel, fluegel2, hoehe, ente, seite, vleit
    gestoert: list = field(default_factory=list)
    neigung: float = 0.0      # nur schräge Flächen (V-Leitwerk): Winkel gegen die Waagrechte [°], negativ = nach unten
    von_hand: bool = False    # im Modell angeklickt
    marke: int = -1           # Nummer der Marke, aus der die Fläche stammt

    @property
    def s(self):
        return np.array([c.s for c in self.schnitte])

    @property
    def tiefen(self):
        return np.array([c.tiefe for c in self.schnitte])

    @property
    def spannweite(self) -> float:
        return float(abs(self.schnitte[-1].s - self.schnitte[0].s))

    @property
    def flaeche(self) -> float:
        return float(abs(np.trapezoid(self.tiefen, self.s)))       # s kann bei Seitenflossen das Vorzeichen wechseln

    @property
    def x_viertel(self) -> float:
        w = self.tiefen
        x = np.array([c.nase[0] + 0.25 * (c.ende[0] - c.nase[0]) for c in self.schnitte])
        return float(np.average(x, weights=w)) if len(w) else 0.0


@dataclass
class Koerper:
    """Rumpf, Gondeln, Fahrwerk: alles, was nicht zu einer Auftriebsfläche gehört."""
    x: np.ndarray
    querschnitt: np.ndarray   # m²
    breite: np.ndarray
    hoehe: np.ndarray
    y: np.ndarray
    z: np.ndarray
    volumen: float
    oberflaeche: float
    mitte: np.ndarray

    @property
    def laenge(self):
        return float(self.x[-1] - self.x[0]) if len(self.x) > 1 else 0.0

    @property
    def durchmesser(self):
        return float(np.sqrt(4 * self.querschnitt.max() / np.pi)) if len(self.x) else 0.0


@dataclass
class Flugzeug:
    name: str
    dreiecke: np.ndarray          # Meter, flugzeugfest
    koerpernr: np.ndarray
    drehung: np.ndarray           # 3x3
    verschiebung: np.ndarray      # p_flug = drehung @ (p_datei*skala) + verschiebung
    skala: float
    flaechen: list
    koerper: list
    volumen: float
    schwerpunkt_cad: np.ndarray
    spannweite: float
    laenge: float
    hoehe: float
    asymmetrie: float             # 0..1
    hinweise: list
    voxelmass: float = 0.0
    dreieck_teil: np.ndarray | None = None    # je Dreieck: Index der Fläche, 100+Körper, -1 innen
    typ: str = "flugzeug"
    fahrwerk: bool = False                    # Räder im CAD-Modell gefunden
    rotoren: list = field(default_factory=list)      # als Propeller markierte Teile, nicht in dreiecke enthalten

    def rolle(self, *namen):
        return [f for f in self.flaechen if f.rolle in namen]

    @property
    def v_leitwerk(self) -> float:
        """Neigung der V-Leitwerkshälften gegen die Waagrechte [°], negativ = nach unten, 0 = keines vorhanden."""
        v = self.rolle("vleit")
        if not v:
            return 0.0
        gross = max(v, key=lambda f: f.flaeche).neigung                          # X-Leitwerke haben beide Richtungen
        return float(np.mean([f.neigung for f in v if f.neigung * gross > 0]))

    @property
    def fluegelflaeche(self) -> float:
        """Bezugsfläche: Hauptflügel(paar) einschließlich des vom Rumpf verdeckten Teils."""
        return sum(self._flaeche_mit_mitte(f) for f in self.rolle("fluegel", "fluegel2"))

    @staticmethod
    def _flaeche_mit_mitte(f: Flaeche) -> float:
        return f.flaeche + (abs(f.schnitte[0].s) * mitte_schnitt(f).tiefe_mittel if not f.senkrecht else 0.0)

    @property
    def bezugstiefe(self) -> float:
        z = n = 0.0
        for f in self.rolle("fluegel"):
            s, t = np.abs(f.s), f.tiefen
            z += np.trapezoid(t**2, s) + s[0] * t[0] ** 2
            n += np.trapezoid(t, s) + s[0] * t[0]
        return float(z / n) if n else 0.0


@dataclass
class _Mitte:
    nase: np.ndarray
    ende: np.ndarray
    tiefe_mittel: float


def mitte_schnitt(f: Flaeche) -> _Mitte:
    """Setzt den Flügel durch den Rumpf bis zur Mittelebene fort (übliche Bezugsflächen-Annahme)."""
    s = np.abs(f.s)
    n = max(3, int(np.searchsorted(s - s[0], 0.25 * (s[-1] - s[0]))))
    n = min(n, len(s))
    nase = np.array([c.nase for c in f.schnitte[:n]])
    ende = np.array([c.ende for c in f.schnitte[:n]])
    t0 = f.schnitte[0].tiefe
    if n >= 3 and s[0] > 0:
        pn = [np.polyfit(s[:n], nase[:, a], 1) for a in (0, 2)]
        pe = [np.polyfit(s[:n], ende[:, a], 1) for a in (0, 2)]
        na = np.array([np.polyval(pn[0], 0), 0.0, np.polyval(pn[1], 0)])
        en = np.array([np.polyval(pe[0], 0), 0.0, np.polyval(pe[1], 0)])
        t = np.hypot(*(en - na)[[0, 2]])
        if t > 1.35 * t0 or t < 0.8 * t0:
            f_ = np.clip(t, 0.8 * t0, 1.35 * t0) / t
            m = (na + en) / 2
            na, en = m + (na - m) * f_, m + (en - m) * f_
            t = np.hypot(*(en - na)[[0, 2]])
    else:
        na, en, t = nase[0].copy(), ende[0].copy(), t0
        na[1] = en[1] = 0.0
    return _Mitte(na, en, float((t + t0) / 2))


# --------------------------------------------------------------------------- Schnitte
@njit(cache=True, nogil=True)
def _schnittstrecken(t, achse, wert, u, v):
    n = 0
    for i in range(len(t)):
        k = int(t[i, 0, achse] - wert > 0) + int(t[i, 1, achse] - wert > 0) + int(t[i, 2, achse] - wert > 0)
        n += k == 1 or k == 2
    aus = np.empty((n, 2, 2))
    n = 0
    for i in range(len(t)):
        h0, h1, h2 = t[i, 0, achse] - wert, t[i, 1, achse] - wert, t[i, 2, achse] - wert
        p0, p1, p2 = h0 > 0, h1 > 0, h2 > 0
        k = int(p0) + int(p1) + int(p2)
        if k == 0 or k == 3:
            continue
        einzeln = k == 1                            # die Ecke, die allein auf einer Seite liegt
        a = 0 if p0 == einzeln else 1 if p1 == einzeln else 2
        b, c = (a + 1) % 3, (a + 2) % 3
        ha, hb, hc = (h0, h1, h2)[a], (h0, h1, h2)[b], (h0, h1, h2)[c]
        f, g = ha / (ha - hb), ha / (ha - hc)
        aus[n, 0, 0] = t[i, a, u] + f * (t[i, b, u] - t[i, a, u])
        aus[n, 0, 1] = t[i, a, v] + f * (t[i, b, v] - t[i, a, v])
        aus[n, 1, 0] = t[i, a, u] + g * (t[i, c, u] - t[i, a, u])
        aus[n, 1, 1] = t[i, a, v] + g * (t[i, c, v] - t[i, a, v])
        n += 1
    return aus


def _schneide(t, achse, wert):
    """Schnittstrecken der Dreiecke mit der Ebene p[achse] = wert, als (m, 2, 2) in den anderen Achsen."""
    return _schnittstrecken(np.ascontiguousarray(t, np.float64), achse, float(wert), 0, 2 if achse == 1 else 1)


@njit(cache=True, nogil=True)
def _beteiligte(t, achse, werte, von):
    """Welche Dreiecke die Ebenen p[achse] = werte (aufsteigend) berühren. Füllt von (Beginn je Ebene) und liefert die Nummern."""
    n = len(werte)
    liste, frei = np.empty(0, np.int64), von[:-1].copy()
    for lauf in range(2):
        for i in range(len(t)):
            lo = min(t[i, 0, achse], t[i, 1, achse], t[i, 2, achse])
            hi = max(t[i, 0, achse], t[i, 1, achse], t[i, 2, achse])
            for j in range(np.searchsorted(werte, lo), n):
                if werte[j] > hi:
                    break
                if lauf == 0:
                    von[j + 1] += 1
                else:
                    liste[frei[j]] = i
                    frei[j] += 1
        if lauf == 0:
            for j in range(n):
                von[j + 1] += von[j]
            liste, frei = np.empty(von[n], np.int64), von[:-1].copy()
    return liste


def schnittfolge(t, achse, werte) -> list:
    """Wie ``_schneide`` für viele Ebenen, aber mit nur einem Durchgang über das ganze Netz."""
    t, werte = np.ascontiguousarray(t, np.float64), np.asarray(werte, float)
    o = np.argsort(werte)
    von = np.zeros(len(werte) + 1, np.int64)
    liste = _beteiligte(t, achse, werte[o], von)
    aus = [None] * len(werte)
    for j, i in enumerate(o):
        aus[i] = _schneide(t[liste[von[j]:von[j + 1]]], achse, werte[i])
    return aus


def weiten(bild):
    """Bild um eine Zelle in alle acht Richtungen verdicken. Der äußere Rand muss frei sein."""
    a = bild.copy()
    a[1:] |= bild[:-1]
    a[:-1] |= bild[1:]
    b = a.copy()
    b[:, 1:] |= a[:, :-1]
    b[:, :-1] |= a[:, 1:]
    return b


def fuellen(bild):
    """Löcher schließen: Hintergrund ohne Verbindung zur Ecke. Der äußere Rand muss frei sein."""
    marke, _ = ndimage.label(~bild)
    return marke != marke[0, 0]


def _teile(seg, d):
    """Zerlegt Schnittstrecken in zusammenhängende Umrisse (über ein feines Raster der Weite d)."""
    if len(seg) == 0:
        return []
    lo = seg.reshape(-1, 2).min(0) - 3 * d
    gr = np.ceil((seg.reshape(-1, 2).max(0) + 3 * d - lo) / d).astype(int) + 1
    laenge = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    anz = np.maximum(2, np.ceil(laenge / (0.5 * d)).astype(int) + 1)
    r = np.repeat(np.arange(len(seg)), anz)
    beg = np.concatenate([[0], np.cumsum(anz)[:-1]])
    f = (np.arange(len(r)) - np.repeat(beg, anz)) / (np.repeat(anz, anz) - 1)
    p = seg[r, 0] + f[:, None] * (seg[r, 1] - seg[r, 0])
    ij = ((p - lo) / d).astype(int)
    bild = np.zeros(gr, bool)
    bild[ij[:, 0], ij[:, 1]] = True
    marke, k = ndimage.label(fuellen(weiten(bild)), np.ones((3, 3), int))
    m = ((seg.mean(1) - lo) / d).astype(int)
    zu = marke[m[:, 0], m[:, 1]]
    o = np.argsort(zu, kind="stable")
    grenzen = np.searchsorted(zu[o], np.arange(1, k + 2))
    return [seg[o[a:b]] for a, b in zip(grenzen[:-1], grenzen[1:]) if b > a]


@njit(cache=True, nogil=True)
def _hoechste(seg, x, o, u):
    for i in range(len(seg)):
        xa, za, dx, dz = seg[i, 0, 0], seg[i, 0, 1], seg[i, 1, 0] - seg[i, 0, 0], seg[i, 1, 1] - seg[i, 0, 1]
        x0, x1 = min(xa, seg[i, 1, 0]) - 1e-9, max(xa, seg[i, 1, 0]) + 1e-9
        if abs(dx) < 1e-12:
            dx = 1e-12
        for j in range(np.searchsorted(x, x0), len(x)):
            if x[j] > x1:
                break
            z = za + min(max((x[j] - xa) / dx, 0.0), 1.0) * dz
            o[j] = max(o[j], z)
            u[j] = min(u[j], z)


def _huelle(seg, x):
    """Obere und untere Hüllkurve der Strecken an den aufsteigenden Stellen x."""
    o, u = np.full(len(x), -np.inf), np.full(len(x), np.inf)
    _hoechste(np.ascontiguousarray(seg, np.float64), x, o, u)
    gut = np.isfinite(o) & np.isfinite(u)
    if gut.sum() < 2:
        return None
    return np.interp(x, x[gut], o[gut]), np.interp(x, x[gut], u[gut])


@njit(cache=True, nogil=True)
def _sehne(seg, nase, ende):
    """Nase, Endpunkt und das auf die Sehne gedrehte, auf Tiefe 1 gebrachte Profil. Leer, wenn es keine Ausdehnung hat."""
    p = seg.reshape(-1, 2)
    xmin, xmax = p[:, 0].min(), p[:, 0].max()
    grob = xmax - xmin
    if grob <= 1e-9:
        return seg[:0]
    lo, hi = np.inf, -np.inf
    for i in range(len(p)):
        if p[i, 0] > xmax - 0.004 * grob:
            lo, hi = min(lo, p[i, 1]), max(hi, p[i, 1])
    ende[0], ende[1] = xmax, (lo + hi) / 2
    weit = 0.0
    for i in range(len(p)):
        if p[i, 0] < xmin + 0.25 * grob:
            weit = max(weit, np.hypot(p[i, 0] - ende[0], p[i, 1] - ende[1]))
    n = 0
    for i in range(len(p)):                          # Mittel, damit stumpfe Nasen nicht auf eine Ecke springen
        if p[i, 0] < xmin + 0.25 * grob and np.hypot(p[i, 0] - ende[0], p[i, 1] - ende[1]) > 0.9992 * weit:
            nase += p[i]
            n += 1
    nase /= n
    tiefe = np.hypot(ende[0] - nase[0], ende[1] - nase[1])
    e0, e1 = (ende[0] - nase[0]) / tiefe, (ende[1] - nase[1]) / tiefe
    aus = np.empty(seg.shape)
    for i in range(len(seg)):
        for j in range(2):
            a, b = seg[i, j, 0] - nase[0], seg[i, j, 1] - nase[1]
            aus[i, j, 0] = (a * e0 + b * e1) / tiefe
            aus[i, j, 1] = (b * e0 - a * e1) / tiefe
    return aus


def _profil(seg, s, senkrecht) -> Schnitt | None:
    """Macht aus einem Umriss einen normierten Profilschnitt."""
    nase, ende = np.zeros(2), np.zeros(2)
    rot = _sehne(np.ascontiguousarray(seg, np.float64), nase, ende)
    if not len(rot):
        return None
    tiefe = float(np.hypot(*(ende - nase)))
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, N_PROFIL)))
    xs = np.clip(x, 0.0008, 0.997)
    h = _huelle(rot, xs)
    if h is None:
        return None
    o, u = h
    dick = o - u
    kante = float(max(dick[-3:].min(), 0.0))
    # Endpunkt der Profilpolare
    o = o.copy()
    u = u.copy()
    o[0] = u[0] = 0.0

    def raum(pt):
        return np.array([pt[0], pt[1], s]) if senkrecht else np.array([pt[0], s, pt[1]])
    return Schnitt(float(s), raum(nase), raum(ende), tiefe, float(dick.max()), kante, o, u)


def _verbinde_ruder(teile, d, anteil=0.05):
    """Fügt Flächenteile zusammen, die nur ein schmaler Ruderspalt trennt (höchstens dieser Anteil der Tiefe)."""
    if len(teile) < 2:
        return teile
    teile = sorted(teile, key=lambda q: q[:, :, 0].min())
    aus = [teile[0]]
    for q in teile[1:]:
        p = aus[-1]
        spalt = q[:, :, 0].min() - p[:, :, 0].max()
        ges = q[:, :, 0].max() - p[:, :, 0].min()
        ho_p, ho_q = np.ptp(p[:, :, 1]), np.ptp(q[:, :, 1])
        z_nah = q[:, :, 1].min() < p[:, :, 1].max() + 0.01 * ges and q[:, :, 1].max() > p[:, :, 1].min() - 0.01 * ges
        if spalt < anteil * ges and z_nah and max(ho_p, ho_q) < 0.3 * ges and spalt > -0.2 * ges:
            aus[-1] = np.concatenate([p, q])
        else:
            aus.append(q)
    return aus


def _ketten(t, achse, seite, s_max, laenge, n=110):
    """Verfolgt Umrisse von außen nach innen und liefert zusammenhängende Flächen."""
    senkrecht = achse == 2
    ds = s_max / n
    d = laenge / 900
    offen, fertig = [], []
    orte = [seite * (i + 0.43) * ds for i in range(n)]
    schnitte = schnittfolge(t, achse, orte)
    for i in range(n - 1, -1, -1):
        s = orte[i]
        teile = _teile(schnitte[i], d)
        if len(teile) > HOECHSTENS:                 # große Baugruppen: Kleinteile sind keine Tragflächen
            gross = np.sort(np.argsort([-np.ptp(q[:, :, 0]) for q in teile], kind="stable")[:HOECHSTENS])
            teile = [teile[j] for j in gross]
        teile = _verbinde_ruder(teile, d)
        frei = list(range(len(teile)))
        kasten = [(q[:, :, 0].min(), q[:, :, 0].max(), q[:, :, 1].min(), q[:, :, 1].max()) for q in teile]
        genutzt = set()
        for k in offen:
            x0, x1, z0, z1 = k["vorher"]
            best, wert = -1, 0.0
            for j, (a, b, c, e) in enumerate(kasten):
                ueber = min(x1, b) - max(x0, a)
                tol = max(0.03 * (x1 - x0), 1.1 * ds)               # dünne, schräge Flächen wandern je Schnitt um ihre eigene Dicke
                if ueber > 0.5 * min(x1 - x0, b - a) and c <= z1 + tol and e >= z0 - tol and ueber > wert:
                    best, wert = j, ueber
            if best < 0:
                k["luecke"] += 1
                if k["luecke"] > 2:
                    k["zu"] = True
                continue
            genutzt.add(best)
            a, b, c, e = kasten[best]
            g = b - a
            alt = k["tiefen"]
            erwart = g if not alt else alt[-1] + (np.mean(np.diff(alt[-5:])) if len(alt) > 4 else 0.0) * (k["luecke"] + 1)
            springt = len(alt) >= 3 and (g > 1.16 * max(erwart, alt[-1]) + 0.3 * d or (e - c) > 2.2 * k["hoehe"] + 0.06 * g
                                               or (len(alt) >= 5 and g < 0.6 * alt[-1]))
            if springt:
                k["luecke"] += 1
                k["gestoert"].append(s)
                k["am_koerper"] = True
                if k["luecke"] > 0.16 * n:
                    k["zu"] = True
                continue
            pr = _profil(teile[best], s, senkrecht)
            if pr is None or pr.dicke > 0.36:
                if alt:
                    k["luecke"] += 1
                continue
            k["luecke"] = 0
            k["am_koerper"] = False
            k["vorher"] = (a, b, c, e)
            k["tiefen"].append(g)
            k["hoehe"] = 0.7 * k["hoehe"] + 0.3 * (e - c) if alt else e - c
            k["schnitte"].append(pr)
        for k in [k for k in offen if k.get("zu")]:
            offen.remove(k)
            fertig.append(k)
        for j in frei:
            if j in genutzt:
                continue
            a, b, c, e = kasten[j]
            offen.append(dict(vorher=(a, b, c, e), tiefen=[], schnitte=[], luecke=0, hoehe=e - c, gestoert=[],
                              am_koerper=False))
            pr = _profil(teile[j], s, senkrecht)
            if pr is not None and pr.dicke <= 0.36:
                offen[-1]["tiefen"].append(b - a)
                offen[-1]["schnitte"].append(pr)
    aus = []
    for k in fertig + offen:
        c = k["schnitte"]
        if len(c) < 5:
            continue
        c = c[::-1]
        f = Flaeche(c, senkrecht, seite, bool(k["am_koerper"]) and abs(c[0].s) > 1.5 * ds,
                    gestoert=[g for g in k["gestoert"] if abs(g) > abs(c[0].s)])
        tief = np.median(f.tiefen)
        if f.spannweite < 0.045 * s_max or f.spannweite < 0.3 * tief:
            continue
        # Neigung prüfen: steile Flächen gehören zu den senkrechten, flache zu den waagrechten
        q0, q1 = c[0].nase, c[-1].nase
        quer = abs(q1[1] - q0[1]) if senkrecht else abs(q1[2] - q0[2])
        if quer > f.spannweite * (1.0 if senkrecht else 1.05):
            continue
        if np.median([p.dicke for p in c]) > 0.3:
            continue
        aus.append(f)
    return aus


def _bis_zum_koerper(f: Flaeche) -> Flaeche:
    """Seitenflosse: Schnitte jenseits des Rumpfs weglassen, wenn sie die Flosse nicht fortsetzen. Dort trifft die Verfolgung nur noch dessen Unterseite."""
    c = f.schnitte
    s = np.array([q.s for q in c])
    ab = np.abs(np.diff(s))
    i = int(ab.argmax()) if len(ab) else 0
    if not len(ab) or ab[i] < 3.5 * np.median(ab) or i + 1 > 0.35 * len(c) or len(c) - i < 8:
        return f
    a = slice(i + 1, i + 16)
    werte = np.array([(q.nase[0], q.ende[0]) for q in c])
    ziel = np.stack([np.polyval(np.polyfit(s[a], werte[a, k], 1), s[:i + 1]) for k in (0, 1)], 1)
    if np.median(np.abs(werte[:i + 1] - ziel).max(1)) > 0.08 * c[i + 1].tiefe:
        f.schnitte, f.am_rumpf = c[i + 1:], True
    return f


def _rumpfseite(f: Flaeche, laenge: float) -> bool:
    """Kurzer, hoher Rumpf oder Gondel, von der Seite wie eine dicke Flosse."""
    return float(np.median([c.dicke for c in f.schnitte])) > 0.12 and (np.median(f.tiefen) > 0.4 * laenge or f.tiefen.max() > 0.55 * laenge)


def _geknickt(f: Flaeche) -> bool:
    """Seitenflosse, die in Wahrheit zwei Arme eines X- oder Y-Leitwerks sind."""
    s, y = f.s, np.array([(c.nase[1] + c.ende[1]) / 2 for c in f.schnitte])
    return bool(np.abs(y - np.polyval(np.polyfit(s, y, 1), s)).max() > 0.2 * np.median(f.tiefen))


def _gleiche_flaeche(f: Flaeche, g: Flaeche) -> bool:
    a0, a1 = sorted((f.schnitte[0].s, f.schnitte[-1].s))
    b0, b1 = sorted((g.schnitte[0].s, g.schnitte[-1].s))
    ueber = min(a1, b1) - max(a0, b0)
    nah = abs(f.schnitte[0].nase[1] - g.schnitte[0].nase[1]) < 0.3 * f.schnitte[0].tiefe
    return ueber > 0.3 * min(a1 - a0, b1 - b0) and nah and abs(f.x_viertel - g.x_viertel) < f.schnitte[0].tiefe


def _rand_saeubern(f: Flaeche):
    """Winzige Randbogen-Schnitte weglassen, sie verfälschen Profil und Einstellwinkel."""
    c = f.schnitte
    ref = np.median(f.tiefen)
    for i in range(len(c) - 1, 0, -1):
        if c[i].tiefe > 0.25 * ref:
            break
        c.pop(i)
    return f


def _doppelte_weg(fl: list) -> list:
    """Leitwerksträger und Gondeln unterbrechen die Verfolgung des Flügels; dahinter wird sein Innenteil sonst zweimal gefunden."""
    aus = []
    for f in sorted(fl, key=lambda f: -f.flaeche):
        for g in aus:
            if f.senkrecht or g.senkrecht or f.seite != g.seite:
                continue
            o = np.argsort(np.abs(g.s))
            a, b = np.abs(f.s), np.abs(g.s)[o]
            drin = (a >= b[0] - 1e-9) & (a <= b[-1] + 1e-9)
            ab = [np.abs(np.array([c.nase[x] for c in f.schnitte]) - np.interp(a, b, np.array([c.nase[x] for c in g.schnitte])[o])) for x in (0, 2)]
            if (drin & (ab[0] < 0.08 * f.tiefen) & (ab[1] < 0.08 * f.tiefen)).mean() > 0.7:
                break
        else:
            aus.append(f)
    return [f for f in fl if any(f is g for g in aus)]


def neigung(f: Flaeche) -> float:
    """Winkel der Fläche gegen die Waagrechte [°]: 0 = waagrecht, + = steigt nach außen, ±90 = Seitenflosse."""
    p = np.array([(c.nase + c.ende) / 2 for c in f.schnitte])
    s = np.array([c.s for c in f.schnitte])
    y, z = np.polyfit(s, p[:, 1], 1)[0], np.polyfit(s, p[:, 2], 1)[0]
    if abs(y) < 1e-9:
        return 90.0 * float(np.sign(z * f.seite) or 1)
    aussen = np.sign(y * p[:, 1].mean()) or 1
    return float(np.degrees(np.arctan2(z * aussen, abs(y))))


def _v_haelfte(t, f: Flaeche, seite: int, laenge: float) -> Flaeche | None:
    """Verfolgt eine schräge Leitwerkshälfte quer zu ihrer eigenen Spannweite. Nur so stimmen Profil und Einstellwinkel."""
    w = np.radians(neigung(f))
    p = np.array([(c.nase + c.ende) / 2 for c in f.schnitte]) * [1, np.sign(np.mean([c.nase[1] for c in f.schnitte])) or 1, 1]
    for _ in range(2):                                   # zweiter Durchgang mit dem genaueren Winkel des ersten
        z0 = float(np.mean(p[:, 2] - np.tan(w) * p[:, 1]))
        M = np.array([[1, 0, 0], [0, np.cos(w), np.sin(w)], [0, -np.sin(w), np.cos(w)]])
        q = (t * [1, seite, 1] - [0, 0, z0]) @ M.T
        spitze = float(((p - [0, 0, z0]) @ M.T)[:, 1].max())
        tief = float(np.median(f.tiefen))
        nah = (np.abs(q[:, :, 2]) < 0.25 * tief).all(1) & (np.abs(q[:, :, 0].mean(1) - f.x_viertel) < 1.2 * tief)
        if nah.any():
            spitze = max(spitze, min(float(q[nah][:, :, 1].max()), 1.4 * spitze))
        ketten = [g for g in _ketten(q, 1, 1, spitze, laenge, n=100)
                  if abs(np.median([c.nase[2] for c in g.schnitte])) < 0.3 * tief and abs(g.x_viertel - f.x_viertel) < 0.6 * tief]
        if not ketten:
            return None
        g = max(ketten, key=lambda g: g.flaeche)
        for c in g.schnitte:
            c.nase, c.ende = (np.array([a[0], a[1], a[2]]) @ M + [0, 0, z0] for a in (c.nase, c.ende))
        p = np.array([(c.nase + c.ende) / 2 for c in g.schnitte])
        w = float(np.arctan(np.polyfit(p[:, 1], p[:, 2], 1)[0]))
    for c in g.schnitte:
        c.nase, c.ende = c.nase * [1, seite, 1], c.ende * [1, seite, 1]
        c.s = float(c.nase[1])
    innen = [c for c in g.schnitte if c.s * seite >= 0]              # an der Spitze des V nicht über die Mitte hinaus
    innen = innen if len(innen) > 4 else g.schnitte
    while len(innen) > 25:                                            # an der Wurzel hängt noch ein Stück Rumpf am Umriss
        c, r = innen[0], innen[3:12]
        ab = max(np.abs(getattr(c, a) - np.median([getattr(q, a) for q in r], 0)).max() for a in ("oben", "unten"))
        if ab < 0.012 and abs(c.tiefe / np.median([q.tiefe for q in r]) - 1) < 0.1:
            break
        innen = innen[1:]
    return Flaeche(innen, False, seite, g.am_rumpf, "vleit", neigung=float(np.degrees(w)))


def _v_leitwerk(t, fl: list, laenge: float) -> list:
    """Ersetzt schräge Flächen hinter dem Flügel durch ein V-Leitwerk, wenn beide Hälften da sind (V nach oben oder nach unten)."""
    waag = [f for f in fl if not f.senkrecht]
    if not waag:
        return fl
    haupt = max(waag, key=lambda f: f.flaeche)
    grenze = haupt.x_viertel + 0.75 * float(np.median(haupt.tiefen))
    mitte = lambda f: float(np.mean([c.nase[1] for c in f.schnitte]))                    # noqa: E731
    schraeg = [f for f in fl if f is not haupt and f.x_viertel > grenze and 15 < abs(neigung(f)) < 78 and
               abs(mitte(f)) > 0.03 * f.spannweite]
    if not schraeg:
        return fl
    # die beiden größten Gegenstücke mit gleicher Neigung und Lage
    paar = None
    for f in sorted(schraeg, key=lambda f: -f.flaeche):
        g = [g for g in schraeg if mitte(g) * mitte(f) < 0 and abs(neigung(g) - neigung(f)) < 8 and abs(g.x_viertel - f.x_viertel) < 0.3 * np.median(f.tiefen)]
        if g:
            paar = (f, max(g, key=lambda g: g.flaeche))
            break
    if paar is None:
        return fl
    neu = []
    for f in paar:
        h = _v_haelfte(t, f, int(np.sign(mitte(f))), laenge)
        if h is None:
            return fl
        neu.append(_rand_saeubern(h))
    # was dieselbe Stelle beschreibt, fällt weg (bei 45° wird jede Hälfte zweimal gefunden)
    aus = []
    for f in fl:
        doppelt = False
        for h in neu:
            a, b = (np.array([(c.nase + c.ende) / 2 for c in g.schnitte]) for g in (f, h))
            o = np.argsort(np.abs(b[:, 1]))
            z = np.interp(np.abs(a[:, 1]), np.abs(b[o, 1]), b[o, 2])
            ab = np.abs(a[:, 2] - z) * np.cos(np.radians(h.neigung))
            nah = (ab < 0.3 * np.median(h.tiefen)) & (a[:, 1] * h.seite > -0.05 * np.median(h.tiefen)) & \
                (np.abs(a[:, 0] - np.interp(np.abs(a[:, 1]), np.abs(b[o, 1]), b[o, 0])) < 0.6 * np.median(h.tiefen))
            doppelt |= f.x_viertel > grenze and abs(neigung(f)) < 85 and nah.mean() > 0.5
        if not doppelt:
            aus.append(f)
    return aus + neu


def _rollen(fl: list, laenge: float):
    waag = [f for f in fl if not f.senkrecht and f.rolle != "vleit"]
    for f in fl:
        if f.senkrecht:
            f.rolle = "seite"
    if not waag:
        return
    # linke und rechte Hälfte paaren
    haupt = max(waag, key=lambda f: f.flaeche)
    xh, th = haupt.x_viertel, float(np.median(haupt.tiefen))
    for f in waag:
        x = f.x_viertel
        if abs(x - xh) < 0.75 * th:
            if f is haupt or (f.seite != haupt.seite and abs(f.flaeche - haupt.flaeche) < 0.35 * haupt.flaeche
                              and abs(f.schnitte[0].nase[2] - haupt.schnitte[0].nase[2]) < 0.4 * th):
                f.rolle = "fluegel"
            else:
                f.rolle = "fluegel2"
        elif x > xh:
            f.rolle = "hoehe" if f.flaeche < 0.75 * haupt.flaeche else "fluegel2"
        else:
            f.rolle = "ente"


def _koerper_bestimmen(dx, urspr, fest, sdf, flaechen):
    """Alles Feste, das nicht zu einer Auftriebsfläche gehört."""
    nx, ny, nz = fest.shape
    x = urspr[0] + np.arange(nx) * dx
    y = urspr[1] + np.arange(ny) * dx
    z = urspr[2] + np.arange(nz) * dx
    gehoert = np.zeros(fest.shape, bool)
    for f in flaechen:
        s = f.s
        o = np.argsort(s)
        xn = np.array([c.nase[0] for c in f.schnitte])
        xe = np.array([c.ende[0] for c in f.schnitte])
        q = np.array([(c.nase + c.ende) / 2 for c in f.schnitte])[:, 1 if f.senkrecht else 2]
        dk = np.array([c.dicke * c.tiefe for c in f.schnitte])
        lauf = z if f.senkrecht else y
        quer = y if f.senkrecht else z
        g0, g1 = s.min() - 0.5 * dx, s.max() + 2.5 * dx
        if f.seite < 0:
            g0, g1 = s.min() - 2.5 * dx, s.max() + 0.5 * dx
        if not f.am_rumpf and not f.senkrecht:
            if f.seite > 0:
                g0 = min(g0, -dx)
            else:
                g1 = max(g1, dx)
        for i in np.nonzero((lauf >= g0) & (lauf <= g1))[0]:
            a = np.interp(lauf[i], s[o], xn[o])
            b = np.interp(lauf[i], s[o], xe[o])
            m = np.interp(lauf[i], s[o], q[o])
            h = np.interp(lauf[i], s[o], dk[o]) * 0.9 + 2.5 * dx + 0.06 * (b - a)
            if f.neigung:                              # schräge Fläche: im waagrechten Schnitt dicker, und sie steigt je Zelle
                h = h / np.cos(np.radians(f.neigung)) + dx * abs(np.tan(np.radians(f.neigung)))
            ix = (x >= a - 2 * dx) & (x <= b + 2 * dx)
            iq = np.abs(quer - m) <= h
            if f.senkrecht:
                gehoert[np.ix_(ix, iq, [i])] = True
            else:
                gehoert[np.ix_(ix, [i], iq)] = True
    rest = fest & ~gehoert
    # hohle Rümpfe mit Öffnungen (Haube, Kabeldurchlass) zählen nach außen als voller Querschnitt
    haut = (np.abs(sdf) < 0.8) & ~gehoert
    for i in np.nonzero(haut.any((1, 2)))[0]:
        voll = ndimage.binary_fill_holes(haut[i] | rest[i])
        rest[i] |= ndimage.binary_erosion(voll)
    marke, k = ndimage.label(rest, ndimage.generate_binary_structure(3, 2))
    aus = []
    if k:
        groesse = ndimage.sum_labels(rest, marke, np.arange(1, k + 1))
        for i in np.argsort(-groesse):
            if groesse[i] < max(30, 0.004 * groesse.max()):
                break
            m = marke == i + 1
            fx = m.sum((1, 2))
            ix = np.nonzero(fx)[0]
            ix = np.arange(ix[0], ix[-1] + 1)
            mx = m[ix]
            br = mx.any(2).sum(1) * dx
            ho = mx.any(1).sum(1) * dx
            sy = (mx.sum(2) * y[None]).sum(1) / np.maximum(fx[ix], 1)
            sz = (mx.sum(1) * z[None]).sum(1) / np.maximum(fx[ix], 1)
            vol = fx.sum() * dx**3
            aus.append((m, Koerper(x[ix], fx[ix] * dx**2, br, ho, sy, sz, vol, 0.0,
                                   np.array([np.average(x[ix], weights=fx[ix]), np.average(sy, weights=fx[ix]),
                                             np.average(sz, weights=fx[ix])]))))
    return aus, gehoert


def raeder_suchen(m: RohModell, t, R, f_mm) -> int:
    """Zahl der Räder: flache Scheiben mit Achse quer zum Flug, die das Modell unten tragen."""
    p = t.reshape(-1, 3)
    unten, laenge = p[:, 2].min(), float(np.ptp(p[:, 0]))
    kand = []
    n = m.anzahl_koerper
    zahl = np.bincount(m.koerper[m.koerper >= 0], minlength=n)
    klo, khi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    _kaesten(t, m.koerper, klo, khi)
    leer = ~np.isfinite(klo[:, 0])                          # als Propeller entfernte Körper
    klo[leer] = khi[leer] = 0.0
    weit = je_koerper(t[:, :, [0, 2, 1]], m.koerper, (klo + khi)[:, [0, 2]] / 2)[1]
    for k in np.nonzero(zahl >= 12)[0]:
        lo, hi = klo[k], khi[k]
        d = hi - lo
        rund = weit[k] / max(d[0], d[2], 1e-9)
        if abs(d[0] / max(d[2], 1e-9) - 1) < 0.08 and d[1] < 0.8 * d[0] and rund < 0.54:
            kand.append(((lo + hi) / 2, d[0] / 2))
    versch = p.min(0) - (m.dreiecke.reshape(-1, 3) @ R.T * f_mm).min(0)
    quer = np.abs(m.zylinder[:, 3:6] @ R[1]) > 0.97
    for z in m.zylinder[quer]:                             # Räder, die mit dem Rumpf ein Körper sind
        a, r = R @ z[3:6], z[6] * f_mm
        if abs(a[1]) > 0.97 and z[7] * f_mm < 1.6 * r and z[8] > 5.0:
            kand.append((R @ z[:3] * f_mm + versch, r))
    orte = []
    for c, r in kand:
        if not 0.008 * laenge < r < 0.13 * laenge or c[2] - r > unten + 0.7 * r:
            continue
        if all(np.linalg.norm(c - o) > r for o in orte):
            orte.append(c)
    return len(orte)


def flugzeug_erkennen(m: RohModell) -> tuple[RohModell, tuple[str, str]]:
    """Lage eines Flugzeugs, ohne sich von Propellerscheiben täuschen zu lassen. Mit dem Rumpf verschmolzene Scheiben werden abgetrennt."""
    getrennt, neue = verschmolzene_trennen(m)
    frei = am_flugzeug_suchen(getrennt)
    lage = lage_vorschlagen(ohne(getrennt, frei))
    prop = am_flugzeug_suchen(getrennt, ACHSEN[lage[0]])
    if set(prop) != set(frei):
        lage = lage_vorschlagen(ohne(getrennt, prop))
    return (getrennt if set(prop) & set(neue) else m), lage


def flaechen_suchen(t) -> list:
    """Flügel und Leitwerke eines flugzeugfesten Netzes [m], mit ihren Rollen."""
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    laenge, spann, hoehe = hi - lo
    fl = []
    for seite in (1, -1):
        fl += _ketten(t, 1, seite, spann / 2, laenge)
    # senkrechte Flächen: einmal von oben und einmal von unten bis zum Rumpf verfolgen
    for seite, nullz in ((1, lo[2]), (-1, hi[2])):
        tt = t.copy()
        tt[:, :, 2] -= nullz
        for f in map(_bis_zum_koerper, _ketten(tt, 2, seite, hoehe, laenge, n=100)):
            for c in f.schnitte:
                c.s += nullz
                c.nase[2] += nullz
                c.ende[2] += nullz
            if not _geknickt(f) and not _rumpfseite(f, laenge) and not any(g.senkrecht and _gleiche_flaeche(f, g) for g in fl):
                fl.append(f)
    fl = [_rand_saeubern(f) for f in fl]
    fl = _v_leitwerk(t, _doppelte_weg(fl), laenge)
    if fl:                                      # Räder, Beine und Streben sind keine Auftriebsflächen
        gr = max(f.flaeche for f in fl)
        fl = [f for f in fl if f.flaeche > (0.045 if f.senkrecht else 0.02) * gr]
    _rollen(fl, laenge)
    return fl


def analysiere(m: RohModell, vorne="-X", unten="-Z", skala: float = 1.0, fortschritt=None, propeller=(), durchmesser=None,
               leitwerk=()) -> Flugzeug:
    """Komplette Geometrie-Auswertung. ``skala``: Maßstabsfaktor auf die Dateimaße. propeller: Nummern der Körper, die Propeller sind.

    durchmesser: eingegebener Propellerdurchmesser [m], gilt vor dem gezeichneten. leitwerk: im Modell angeklickte Stellen (``leitwerk.Marke``).
    """
    melde = fortschritt or (lambda *_: None)
    alles, m = m, ohne(m, propeller)
    if not len(m.dreiecke):
        raise LadeFehler("Außer den Propellern enthält das Modell nichts.")
    v = ACHSEN[vorne] if isinstance(vorne, str) else vorne
    u = ACHSEN[unten] if isinstance(unten, str) else unten
    R = drehmatrix(v, u)
    f_mm = 0.001 * skala
    t = m.dreiecke @ R.T * f_mm
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    versch = np.array([-lo[0], -(lo[1] + hi[1]) / 2, 0.0])
    t = t + versch
    laenge, spann, hoehe = hi - lo
    hinweise = []

    melde(0.1, "Suche Flügel und Leitwerke")
    fl = flaechen_suchen(t)
    if leitwerk:
        from .leitwerk import anwenden              # erst hier, das Modul baut auf diesem auf
        fl, fehler = anwenden(t, fl, [(R @ q.ort * f_mm + versch, q.art) for q in leitwerk], laenge)
        hinweise += [q for q in fehler if q]

    melde(0.45, "Raster für Rumpf und Volumen")
    dx = max(laenge, spann) / 260
    dx = max(dx, (laenge * spann * max(hoehe, 0.05 * laenge) / 6e6) ** (1 / 3))
    n = np.ceil((hi - lo) / dx).astype(int) + 9
    urspr = np.array([0.0, -spann / 2, lo[2]]) - 4 * dx
    fest, sdf = voxel.rastern(t, urspr, dx, n)

    melde(0.7, "Rumpf und Oberflächen")
    teile, gehoert = _koerper_bestimmen(dx, urspr, fest, sdf, fl)
    # Dreiecke zuordnen; innen liegende Flächen (Flügel im Rumpf, Hohlräume) zählen nicht zur Oberfläche
    s = t.mean(1)
    nv = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(nv, axis=1)
    nv /= a[:, None]
    a = a / 2
    aussen = np.zeros(len(t), bool)
    voll = fest.copy()                          # hohle Körper von außen gesehen: Innenflächen zählen nicht
    for maske, _ in teile:
        voll |= maske
    for vz in (1.0, 1.7):
        p = np.clip(np.rint((s + vz * dx * nv - urspr) / dx).astype(int), 0, n - 1)
        aussen |= ~voll[p[:, 0], p[:, 1], p[:, 2]]
    zell = np.clip(np.rint((s - 0.5 * dx * nv - urspr) / dx).astype(int), 0, n - 1)
    teil = np.full(len(t), -1, np.int32)
    in_fl = gehoert[zell[:, 0], zell[:, 1], zell[:, 2]]
    teil[aussen & in_fl] = 0
    for i, (maske, k) in enumerate(teile):
        d = ndimage.binary_dilation(maske, iterations=2)
        w = d[zell[:, 0], zell[:, 1], zell[:, 2]] & aussen & ~in_fl
        teil[w] = 100 + i
        k.oberflaeche = float(a[w].sum())
    koerper = [k for _, k in teile]

    vol = float(m.volumen.sum() * f_mm**3) if m.volumen.sum() > 0 else float(fest.sum() * dx**3)
    if m.volumen.sum() > 0:
        c = (m.schwerpunkte * m.volumen[:, None]).sum(0) / m.volumen.sum()
        schwer = R @ c * f_mm + versch
    else:
        ii = np.argwhere(fest)
        schwer = urspr + ii.mean(0) * dx
        hinweise.append("Die Datei enthält nur Flächen, keine Volumenkörper. Volumen und CAD-Schwerpunkt sind geschätzt.")

    # Symmetrie links/rechts über das Raster
    j = np.arange(n[1])
    sp = np.rint((-(urspr[1] + j * dx) - urspr[1]) / dx).astype(int)
    ok = (sp >= 0) & (sp < n[1])
    links = fest[:, j[ok]]
    spiegel = fest[:, sp[ok]]
    rand = np.logical_xor(ndimage.binary_erosion(links), spiegel & ndimage.binary_erosion(links)) | \
        np.logical_xor(ndimage.binary_erosion(spiegel), links & ndimage.binary_erosion(spiegel))
    asym = float(rand.sum() / max(1, fest.sum()))
    melde(1.0, "Geometrie fertig")
    return Flugzeug(m.name, t, m.koerper, R, versch, f_mm, fl, koerper, vol, schwer, float(spann), float(laenge),
                    float(hoehe), asym, hinweise, dx, teil, fahrwerk=raeder_suchen(m, t, R, f_mm) >= 2,
                    rotoren=rotoren_am_flugzeug(alles, propeller, R, f_mm, versch, (durchmesser or 0) / 2))
