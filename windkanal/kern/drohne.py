"""Quadrocopter: Rotoren im CAD-Modell finden, Widerstand des Rahmens, Schweben und Horizontalflug.

Flugzeugfeste Achsen wie beim Flugzeug (x nach hinten, y nach rechts, z nach oben), Nullpunkt in der Mitte
der vier Motoren. Längen in Metern.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import start, voxel
from .aero import G, RechenFehler, Vorgaben
from .antrieb import Luftschraube, Motor, Vollgas, blattzahl_annahme, vollgas, zellen_waehlen
from .geometrie import ACHSEN, _huelle, _schneide, _teile, achse_zu_name, drehmatrix, schnittfolge
from .koerperwerte import je_koerper
from .propeller import DICK, VOLL, Rotor, blattsteigung
from .step_lader import RohModell

SCHUB_ANNAHME = 2.0          # angenommenes Schub-Gewicht-Verhältnis, wenn kein Schub angegeben ist


# ------------------------------------------------------------------------------ Datentypen
@dataclass
class Drohne:
    name: str
    dreiecke: np.ndarray           # alles, Meter
    koerpernr: np.ndarray
    ist_propeller: np.ndarray      # je Dreieck: Rotornummer oder -1
    drehung: np.ndarray
    verschiebung: np.ndarray
    skala: float
    rotoren: list
    quelle: str                    # woran die Motoren erkannt wurden
    volumen: float
    schwerpunkt_cad: np.ndarray
    spannweite: float
    laenge: float
    hoehe: float
    achsabstand: float             # Diagonale Motor zu Motor
    asymmetrie: float
    a_vorn: float                  # Projektionsflächen des Rahmens [m²]
    a_seite: float
    a_oben: float
    cwa: np.ndarray                # Widerstandsflächen cw*A längs, quer, von oben [m²]
    teile_x: list                  # größte Beiträge längs: (Anteil, Ort)
    hinweise: list
    flaechen: list = field(default_factory=list)
    koerper: list = field(default_factory=list)
    typ: str = "drohne"

    @property
    def rahmen(self) -> np.ndarray:
        return self.dreiecke[self.ist_propeller < 0]


# ------------------------------------------------------------------------- Motoren erkennen
def _gruppieren(p, tol):
    """Einfache Verkettung: Punkte näher als tol gehören zusammen."""
    q, zu = p, np.arange(len(p))
    if len(p) > 2000:                          # viele Bohrungen auf engem Raum: fast gleiche Orte vorher zusammenlegen
        _, erste, zu = np.unique(np.round(p / (0.05 * tol)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        q, zu = p[erste], zu.ravel()
    paare = cKDTree(q).query_pairs(tol, output_type="ndarray")
    _, nr = connected_components(coo_matrix((np.ones(len(paare)), (paare[:, 0], paare[:, 1])), (len(q), len(q))), directed=False)
    nr = nr[zu]
    o = np.argsort(nr, kind="stable")
    gruppen = np.split(o, np.nonzero(np.diff(nr[o]))[0] + 1)
    return sorted(gruppen, key=lambda g: g[0])


def _viererguete(p, r, groesse):
    """Bewertet vier Punkte als Motoranordnung; > 0 = brauchbar. p: (4,2)."""
    m = p.mean(0)
    d = p - m
    ab = np.linalg.norm(d, axis=1)
    if ab.min() < 0.22 * groesse or ab.max() > 1.6 * ab.min():
        return -1.0
    w = np.sort(np.degrees(np.arctan2(d[:, 1], d[:, 0])))
    luecke = np.diff(np.append(w, w[0] + 360))
    if luecke.min() < 45 or luecke.max() > 135:
        return -1.0
    fehl = []
    for a in (0, 1):
        s = d.copy()
        s[:, a] *= -1
        q = np.linalg.norm(d[:, None] - s[None], axis=2)
        fehl.append(q.min(1).max())
    schief = min(fehl) / groesse
    if schief > 0.05:
        return -1.0
    return ab.mean() / groesse - 4 * schief - 0.4 * np.ptp(r) / max(r.max(), 1e-9)


def _auf_einem_ring(p) -> int:
    """Zahl der Punkte, die gleichmäßig verteilt auf einem Kreis um ihre Mitte liegen, sonst 0."""
    if len(p) < 3:
        return 0
    d = p - p.mean(0)
    ab = np.linalg.norm(d, axis=1)
    w = np.sort(np.arctan2(d[:, 1], d[:, 0]))
    luecke = np.diff(np.append(w, w[0] + 2 * np.pi)) * len(p) / (2 * np.pi)
    return len(p) if ab.min() > 0.85 * ab.max() and luecke.min() > 0.7 else 0


def _freier_radius(t, c, z, ab_hier) -> float:
    """Abstand von der Motorachse c zum nächsten Rahmenteil in der Höhe z, ohne den Motor selbst."""
    seg = _schneide(t, 2, z)
    if not len(seg):
        return np.inf
    a, b = seg[:, 0, :2] - c, seg[:, 1, :2] - c
    d = b - a
    u = np.clip(-(a * d).sum(1) / np.maximum((d**2).sum(1), 1e-18), 0, 1)
    w = np.linalg.norm(a + u[:, None] * d, axis=1)
    w = w[w > ab_hier]
    return float(w.min()) if len(w) else np.inf


def _bester_vierer(p, r, groesse):
    """Sucht unter Kandidaten die beste Viererkombination."""
    if len(p) < 4:
        return None
    m = (p.min(0) + p.max(0)) / 2
    o = np.argsort(-(np.linalg.norm(p - m, axis=1) / groesse + 2 * r / groesse))[:14]
    bester, wert = None, 0.0
    for k in combinations(o, 4):
        k = list(k)
        g = _viererguete(p[k], r[k], groesse)
        if g > 0:
            g += 1.5 * r[k].min() / groesse
        if g > wert:
            bester, wert = k, g
    return bester


def _muster(rot) -> np.ndarray:
    """Übliche Drehrichtungen: Nachbarn laufen gegeneinander. X-Form: vorn rechts gegen den Uhrzeigersinn, +-Form: vorn im Uhrzeigersinn."""
    d = np.array([r.mitte[:2] for r in rot])
    d = d - d.mean(0)
    if (np.abs(d).min(1) > 0.1 * np.abs(d).max(1)).all():
        return np.where(d[:, 0] * d[:, 1] < 0, 1, -1)
    return np.where(np.abs(d[:, 0]) > np.abs(d[:, 1]), -1, 1)


def drehrichtungen(rot, vorn_rechts=None) -> bool:
    """Legt die Drehrichtungen fest: immer zwei rechts und zwei links herum, sonst dreht sich der Copter um die Hochachse.

    Die gezeichneten Blätter entscheiden nur, welches der beiden möglichen Muster gilt. Vier gleich gewundene Propeller (im CAD viermal
    dasselbe Teil) gibt es am fliegenden Copter nicht. vorn_rechts: gewünschte Richtung des vorderen rechten bzw. vorderen Motors (±1).
    Liefert False, wenn die Blätter im CAD nicht zu einem Muster passen.
    """
    muster = _muster(rot)
    gebaut = np.array([r.gewunden for r in rot])
    passt = int((muster * gebaut).sum())
    sinn = 1 if passt >= 0 else -1
    if vorn_rechts:
        d = np.array([r.mitte[:2] for r in rot])
        d = d - d.mean(0)
        i = int(np.argmin(d[:, 0] - 0.5 * d[:, 1]))                         # vorn (x negativ) und rechts (y positiv)
        sinn = vorn_rechts * muster[i]
    for r, q in zip(rot, muster):
        r.drehsinn = int(sinn * q)
    return not gebaut.any() or abs(passt) == np.abs(gebaut).sum()


def rotoren_suchen(t, knr, m: RohModell, R, f_mm, hand=None, messen=True, marken=None, vorn_rechts=None):
    """Sucht vier Rotoren. t: Dreiecke gedreht (Meter), z oben. Liefert (Liste Rotor, Quelle).

    hand: vom Benutzer angeklickte Motoren (4, 2) in denselben Achsen. marken: als Propeller markierte Körper, eine leere Liste
    bedeutet ausdrücklich keine. vorn_rechts: Drehrichtung des vorderen rechten Motors (±1), None = übliche oder aus dem CAD.
    """
    p = t.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    groesse = float((hi - lo)[:2].max())

    # 1. Propeller als eigene Körper: flach, durchbrochen oder als volle Scheibe, viermal gleich groß. Hohle Ringe sind Schutzringe.
    kand, ringe = [], []
    mitten = m.schwerpunkte @ R.T * f_mm
    nah, weit, von, bis, schatten = je_koerper(t, knr, mitten[:, :2])
    for k in np.nonzero(weit > 0.05 * groesse)[0]:
        c, rad, h = mitten[k], float(weit[k]), float(bis[k] - von[k])
        belegt = schatten[k] / 2 / (np.pi * rad**2)
        if nah[k] > 0.6 * rad and belegt < 0.65:
            ringe.append((c[0], c[1], (von[k] + bis[k]) / 2, float(nah[k])))
            continue
        voll = belegt > VOLL and h < DICK * 2 * rad and rad > 0.09 * groesse
        if marken is not None:
            if k in marken:
                kand.append((c[0], c[1], (von[k] + bis[k]) / 2, rad, int(k), belegt > VOLL))
        elif (h < 0.36 * 2 * rad and belegt < 0.6 or voll) and rad < 0.45 * groesse:
            kand.append((c[0], c[1], (von[k] + bis[k]) / 2, rad, int(k), voll))
    propeller = None
    if marken is not None and len(kand) == 4 and _viererguete(np.array(kand)[:, :2], np.array(kand)[:, 3], groesse) > 0:
        propeller = np.array(kand)
    elif len(kand) >= 4:
        a, geprueft = np.array(kand), set()
        for i in np.argsort(-a[:, 3]):
            gleich = np.nonzero((np.abs(a[:, 3] / a[i, 3] - 1) < 0.08) & (a[:, 5] == a[i, 5]))[0]
            if gleich.tobytes() in geprueft:
                continue
            geprueft.add(gleich.tobytes())
            if (n_ring := _auf_einem_ring(a[gleich, :2])) > 4:
                return [], f"{n_ring} Propeller"
            b = _bester_vierer(a[gleich, :2], a[gleich, 3], groesse)
            if b is None:
                continue
            q = a[gleich[b]]
            weit = np.linalg.norm(q[:, None, :2] - q[None, :, :2], axis=2) + np.eye(4)
            if 2 * q[0, 3] > 1.15 * weit.min():       # Arme reichen bis zur Mitte und überdecken sich, Propeller nicht
                continue
            # Einzelne Arme sehen ähnlich aus, sitzen aber weiter innen. Volle Scheiben gehen vor.
            if propeller is None or q[0, 5] > propeller[0, 5] or q[0, 5] == propeller[0, 5] and q[0, 3] > 0.5 * propeller[0, 3] and \
                    np.linalg.norm(q[:, :2] - q[:, :2].mean(0), axis=1).mean() > 1.2 * np.linalg.norm(propeller[:, :2] - propeller[:, :2].mean(0), axis=1).mean():
                propeller = q

    # 2. senkrechte Zylinder: Motoren, Motorbohrungen, Schutzringe
    zyl = np.zeros((0, 5))
    if len(m.zylinder):
        d = m.zylinder[:, 3:6] @ R.T
        w = np.abs(d[:, 2]) > 0.995
        c = m.zylinder[w, :3] @ R.T * f_mm
        zyl = np.column_stack([c, m.zylinder[w, 6] * f_mm, m.zylinder[w, 7] * f_mm])

    def motor_bei(xy, umkreis, hoechstens=0.12 * groesse):
        """Größter Zylinder in der Nähe: Mitte und Radius."""
        if len(zyl):
            ab = np.linalg.norm(zyl[:, :2] - xy, axis=1)
            w = np.nonzero((ab < umkreis) & (zyl[:, 3] < hoechstens))[0]
            if len(w):
                i = w[np.argmax(zyl[w, 3])]
                return zyl[i, :2], float(zyl[i, 3])
        return np.asarray(xy, float), 0.0

    quelle = ""
    if hand is not None:
        punkte, quelle = [], "von Hand angeklickt"
        for xy in np.asarray(hand, float):
            punkte.append(motor_bei(xy, 0.07 * groesse))
    elif propeller is not None:
        punkte = [(np.array(q[:2]), motor_bei(q[:2], 0.03 * groesse, min(0.12 * groesse, 0.6 * q[3]))[1]) for q in propeller]
        quelle = "Propellerscheiben im CAD-Modell" if propeller[:, 5].all() else "Propeller im CAD-Modell"
    else:
        punkte = None
        if len(zyl) >= 4:
            gr = _gruppieren(zyl[:, :2], 0.07 * groesse)
            mi, ra = [], []
            for g in gr:
                i = g[np.argmax(zyl[g, 3])]
                gross = zyl[i, 3] > 0.022 * groesse
                mi.append(zyl[i, :2] if gross else (zyl[g, :2].min(0) + zyl[g, :2].max(0)) / 2)
                ra.append(zyl[i, 3])
            b = _bester_vierer(np.array(mi), np.array(ra), groesse)
            if b is not None:
                mi_, ra_ = np.array(mi), np.array(ra)
                c = mi_[b].mean(0)
                ab = np.linalg.norm(mi_ - c, axis=1)
                gleich = (np.abs(ab / ab[b].mean() - 1) < 0.10) & (np.abs(ra_ / max(ra_[b].mean(), 1e-9) - 1) < 0.15)
                if (n_ring := _auf_einem_ring(mi_[gleich])) > 4:
                    return [], f"{n_ring} Motoren"
                punkte = [(mi[i], min(ra[i], 0.1 * groesse)) for i in b]
                quelle = "Motoren (Zylinder im CAD-Modell)"
        if punkte is None:                 # 3. äußerste Enden in den vier Ecken
            c = (lo + hi)[:2] / 2
            d = p[:, :2] - c
            ab = np.linalg.norm(d, axis=1)
            enden = []
            for dreh in (0.0, np.pi / 4):
                w = np.mod(np.arctan2(d[:, 1], d[:, 0]) - dreh, 2 * np.pi)
                e = []
                for s in range(4):
                    i = np.nonzero((w >= s * np.pi / 2) & (w < (s + 1) * np.pi / 2))[0]
                    if len(i):
                        nah = i[ab[i] > 0.93 * ab[i].max()]
                        e.append([*(d[nah].mean(0) * 0.96 + c), ab[i].max(), np.ptp(d[nah], axis=0).max()])
                if len(e) == 4:
                    enden.append(np.array(e))
            if enden:
                e = min(enden, key=lambda q: q[:, 3].max())             # die Teilung, bei der je Viertel nur ein Arm liegt
                if _viererguete(e[:, :2], np.ones(4), groesse) > 0.25:
                    punkte = [(q[:2], 0.0) for q in e]
                    quelle = "Enden der Arme"
    if not punkte:
        return [], ""

    xy = np.array([q[0] for q in punkte])
    ab = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(4) * 1e9
    aus = []
    for i, (c, rm) in enumerate(punkte):
        koerper, voll = [], False
        if propeller is not None:
            j = int(np.argmin(np.linalg.norm(propeller[:, :2] - c, axis=1)))
            z, rad = propeller[j, 2], propeller[j, 3]
            koerper, voll = [int(propeller[j, 4])], bool(propeller[j, 5])
        else:
            rad = 0.42 * float(ab.min())
            um = np.linalg.norm(p[:, :2] - c, axis=1) < max(rm * 1.2, 0.03 * groesse)
            z = (p[um, 2].max() if um.any() else hi[2]) + 0.03 * rad
            ring = [q for q in ringe if np.hypot(q[0] - c[0], q[1] - c[1]) < 0.03 * groesse and q[3] > 1.5 * rm]
            innen = [q[3] for q in ring] + [
                q[3] for q in zyl if np.hypot(q[0] - c[0], q[1] - c[1]) < 0.02 * groesse and max(2.2 * rm, 0.05 * groesse) < q[3] < 0.6 * ab.min()]
            if innen:                                         # Schutzring: der Propeller läuft darin
                rad = 0.96 * min(innen)
            else:                                             # angenommener Propeller soll nicht am Rahmen anschlagen
                rad = max(min(rad, 0.94 * _freier_radius(t, c, z, max(1.7 * rm, 0.03 * groesse))), 0.22 * float(ab.min()))
        aus.append(Rotor(np.array([c[0], c[1], z]), float(rad), 1, rm or 0.12 * rad, koerper, scheibe=voll))
    if messen:
        for r in aus:
            if r.koerper and not r.scheibe:
                r.steigung, r.gewunden, r.blaetter = blattsteigung(t[np.isin(knr, r.koerper)], r.mitte, r.radius)
    drehrichtungen(aus, vorn_rechts)
    return aus, quelle


def _schiefe(m, R, rot, achse) -> float:
    """Wie unsymmetrisch das Modell beiderseits der Motormitte entlang einer Dateiachse ist (0 = symmetrisch)."""
    t = m.dreiecke[~np.isin(m.koerper, [k for r in rot for k in r.koerper])]
    fl = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    mot = np.array([R.T @ r.mitte * 1000 for r in rot])
    mitte = mot[:, achse].mean()
    lo, hi = t[:, :, achse].min(), t[:, :, achse].max()
    spiegel = mot.copy()
    spiegel[:, achse] = 2 * mitte - spiegel[:, achse]
    versatz = np.linalg.norm(mot[:, None] - spiegel[None], axis=2).min(1).max()
    # jeder Körper sollte auf der anderen Seite ein Gegenstück haben oder selbst mittig sitzen
    k = m.koerper[~np.isin(m.koerper, [k for r in rot for k in r.koerper])] + 1           # 0: lose Flächen, sie zählen zusammen als ein Teil
    s = np.stack([np.bincount(k, fl * t[:, :, i].mean(1)) for i in range(3)], 1)
    a = np.bincount(k, fl)
    gross = np.argsort(-a)[:300]
    gross = gross[a[gross] > 0]
    s, a = s[gross] / a[gross, None], a[gross]
    g = s.copy()
    g[:, achse] = 2 * mitte - g[:, achse]
    w = np.linalg.norm(g[:, None] - s[None], axis=2) + (hi - lo) * (abs(a[:, None] / a[None] - 1) > 0.05)
    ohne_paar = np.average(np.minimum(w.min(1), hi - lo), weights=a)
    return float((abs((lo + hi) / 2 - mitte) + abs(np.average(t[:, :, achse].mean(1), weights=fl) - mitte) + versatz + ohne_paar) / (hi - lo))


def lage_vorschlagen(m: RohModell):
    """Prüft, ob das Modell ein Quadrocopter ist. Liefert (vorne, unten) oder None."""
    if len(m.dreiecke) == 0:
        return None
    lo, hi = m.grenzen
    gr = hi - lo
    beste, guete = None, 0.0
    for a in range(3):
        z = np.zeros(3)
        z[a] = 1
        x = np.zeros(3)
        x[(a + 1) % 3] = 1
        R = drehmatrix(-x, -z)
        t = m.dreiecke @ R.T * 0.001
        rot, quelle = rotoren_suchen(t, m.koerper, m, R, 0.001, messen=False)
        if quelle and not rot and beste is None:            # mehr als vier: trotzdem als Copter behandeln, mit klarer Meldung
            beste = (max((q for q in range(3) if q != a), key=lambda q: gr[q]), z)
        if not rot or quelle == "Enden der Arme":
            continue
        p = t.reshape(-1, 3)
        c = np.mean([r.mitte for r in rot], 0)
        ab = np.linalg.norm(rot[0].mitte[:2] - c[:2])
        # Motoren müssen weit außen liegen und das Modell quer zur Hochachse flach sein
        ohne = p[~np.isin(np.repeat(m.koerper, 3), [k for r in rot for k in r.koerper])]
        weit = np.linalg.norm(ohne[:, :2] - c[:2], axis=1).max()
        g = ab / weit * min(1.5, np.delete(gr, a).max() / gr[a])
        if ab < 0.62 * weit or g < guete:
            continue
        # oben ist, wo die Propeller bzw. Motoren über dem Rahmen sitzen
        zr = np.mean([r.mitte[2] for r in rot])
        if quelle.startswith("Propeller"):
            nah = np.min([np.linalg.norm(ohne[:, :2] - r.mitte[:2], axis=1) for r in rot], 0) < 1.5 * rot[0].motor + 0.004
            zm = ohne[nah, 2].mean() if nah.any() else ohne[:, 2].mean()
            oben = zr > zm
        else:
            d = m.zylinder[:, 3:6] @ R.T
            c3 = m.zylinder[:, :3] @ R.T * 0.001
            w = (np.abs(d[:, 2]) > 0.995) & (np.min([np.linalg.norm(c3[:, :2] - r.mitte[:2], axis=1) for r in rot], 0) < 1e-3 + rot[0].motor)
            um = np.min([np.linalg.norm(ohne[:, :2] - r.mitte[:2], axis=1) for r in rot], 0) < 2.2 * rot[0].motor
            zm = (ohne[um, 2].min() + ohne[um, 2].max()) / 2 if um.any() else 0.0
            oben = (c3[w, 2].mean() if w.any() else 1.0) >= zm
        zz = z if oben else -z
        # vorne lässt sich nicht sicher erkennen: Längsachse ist die Symmetrieachse, sonst die längere
        quer = [q for q in range(3) if q != a]
        ix = min(quer, key=lambda q: (round(_schiefe(m, R, rot, next(w for w in quer if w != q)), 2), -gr[q]))
        beste, guete = (ix, zz), g
    if beste is None:
        return None
    ix, zz = beste
    v = np.zeros(3)
    v[ix] = -1
    return achse_zu_name(v), achse_zu_name(-zz)


# --------------------------------------------------------------------- Widerstand des Rahmens
_CH = np.array([0.02, 0.1, 0.2, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 30.0])
_CW_ECK = np.array([1.98, 2.0, 2.1, 2.5, 2.8, 2.1, 1.75, 1.5, 1.25, 1.1, 0.95, 0.9, 1.0])       # Rechteckquerschnitt
_CW_RUND = np.array([1.98, 1.95, 1.9, 1.6, 1.4, 1.15, 0.8, 0.6, 0.45, 0.35, 0.28, 0.22, 0.25])   # Ellipse


def widerstandsflaeche(t, n=90):
    """cw*A eines stumpfen Körpers bei Anströmung längs +x, streifenweise nach Hoerner.

    Jeder Schnitt quer zur Spannweite zerfällt in Teilquerschnitte; deren cw folgt aus Schlankheit und
    Rundung. Teile im Windschatten eines anderen zählen zu zwei Dritteln.
    Liefert (cw*A, Projektionsfläche, Beiträge [(cwa, x, y, z)]).
    """
    p = t.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    b = hi[1] - lo[1]
    dy = b / n
    lang = float((hi - lo).max())
    cwa = proj = 0.0
    teile = []
    orte = [lo[1] + (i + 0.47) * dy for i in range(n)]
    for y, seg in zip(orte, schnittfolge(t, 1, orte)):
        stuecke = _teile(seg, lang / 700)
        stuecke.sort(key=lambda q: q[:, :, 0].min())
        belegt = []
        for q in stuecke:
            x0, x1 = q[:, :, 0].min(), q[:, :, 0].max()
            z0, z1 = q[:, :, 1].min(), q[:, :, 1].max()
            c, h = x1 - x0, z1 - z0
            if h < 1e-6 or c < 1e-6:
                continue
            xs = x0 + (np.linspace(0.02, 0.98, 25)) * c
            hu = _huelle(q, xs)
            voll = float(np.clip((hu[0] - hu[1]).mean() / h, 0.3, 1.0)) if hu else 1.0
            eckig = np.clip((voll - 0.80) / 0.17, 0, 1)
            ch = c / h
            cw = eckig * np.interp(ch, _CH, _CW_ECK) + (1 - eckig) * np.interp(ch, _CH, _CW_RUND)
            # endliche Breite senkt den Widerstand kurzer Teile auf die Hälfte (Würfel 1,05 statt 2,1), lange weniger
            cw *= np.clip(0.5 + 0.018 * b / h, 0.5, 0.72) + np.clip(0.10 * (ch - 1), 0, 0.20)
            schatten = sum(max(0.0, min(z1, e) - max(z0, a)) for a, e in belegt) / h
            wert = cw * h * dy * (1 - 0.35 * min(schatten, 1.0))
            cwa += wert
            teile.append((wert, (x0 + x1) / 2, y, (z0 + z1) / 2))
            belegt.append((z0, z1))
        # Projektion ohne Doppelzählung
        if belegt:
            belegt.sort()
            a, e = belegt[0]
            for z0, z1 in belegt[1:]:
                if z0 > e:
                    proj += (e - a) * dy
                    a, e = z0, z1
                else:
                    e = max(e, z1)
            proj += (e - a) * dy
    return float(cwa), float(proj), np.array(teile).reshape(-1, 4)


# --------------------------------------------------------------------------------- Geometrie
def analysiere(m: RohModell, vorne="-X", unten="-Z", skala: float = 1.0, fortschritt=None, hand=None,
               durchmesser: float | None = None, marken=None, vorn_rechts=None) -> Drohne:
    """hand: angeklickte Motoren (4, 3) in flugzeugfesten Achsen vor der Verschiebung (Meter). marken, vorn_rechts: siehe rotoren_suchen."""
    melde = fortschritt or (lambda *_: None)
    R = drehmatrix(ACHSEN[vorne] if isinstance(vorne, str) else vorne, ACHSEN[unten] if isinstance(unten, str) else unten)
    f_mm = 0.001 * skala
    t = m.dreiecke @ R.T * f_mm
    melde(0.1, "Suche Motoren und Propeller")
    rot, quelle = rotoren_suchen(t, m.koerper, m, R, f_mm, None if hand is None else np.asarray(hand)[:, :2],
                                 marken=marken, vorn_rechts=vorn_rechts)
    if quelle and not rot:
        raise RechenFehler(f"Das Modell hat {quelle}. Berechnet werden nur Quadrocopter mit vier Motoren.")
    if len(rot) != 4:
        raise RechenFehler("Es wurden keine vier Motoren gefunden. Bitte „Unten“ prüfen oder die Motoren mit "
                           "„Motoren anklicken“ selbst festlegen.")
    c = np.mean([r.mitte for r in rot], 0)
    versch = np.array([-c[0], -c[1], 0.0])
    t = t + versch
    for r in rot:
        r.mitte = r.mitte + versch
        if durchmesser:
            r.radius = durchmesser / 2
    knr = m.koerper
    prop = np.full(len(t), -1, np.int32)
    for i, r in enumerate(rot):
        for k in r.koerper:
            prop[knr == k] = i
    rahmen = t[prop < 0]
    if len(rahmen) == 0:
        raise RechenFehler("Außer den Propellern enthält das Modell keinen Rahmen.")
    p = rahmen.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    hinweise = []

    melde(0.3, "Raster des Rahmens")
    gr = hi - lo
    dx = float(max(gr.max() / 260, (np.prod(np.maximum(gr, 0.03 * gr.max())) / 5e6) ** (1 / 3)))
    n = np.ceil(gr / dx).astype(int) + 7
    urspr = lo - 3 * dx
    fest, sdf = voxel.rastern(rahmen, urspr, dx, n)
    x, y, z = (urspr[a] + np.arange(n[a]) * dx for a in range(3))
    oben = fest.any(2)
    X, Y = np.meshgrid(x, y, indexing="ij")
    for r in rot:
        ab = np.hypot(X - r.mitte[0], Y - r.mitte[1])
        ring = (ab < r.radius) & (ab > max(1.25 * r.motor, 0.12 * r.radius))
        frei = max(1, int(ring.sum()))
        r.versperrt = float((oben & ring).sum() / (np.pi * (r.radius / dx) ** 2)) if frei else 0.0
        k = np.abs(z - r.mitte[2]) < max(0.03 * r.radius, 1.2 * dx)
        r.beruehrt = bool((fest[:, :, k].any(2) & ring).sum() > 0.004 * frei) if k.any() else False
    j = np.arange(n[1])
    sp = np.rint((-y - urspr[1]) / dx).astype(int)
    ok = (sp >= 0) & (sp < n[1])
    a, b = fest[:, j[ok]], fest[:, sp[ok]]
    # eine Zelle Toleranz, sonst zählt schon das Raster als Unterschied
    un = (ndimage.binary_erosion(a) & ~ndimage.binary_dilation(b)) | (ndimage.binary_erosion(b) & ~ndimage.binary_dilation(a))
    asym = float(un.sum() / max(1, fest.sum()) + (~ok).sum() / n[1] * 0.5 * (fest[:, ~ok].any()))

    melde(0.55, "Widerstand des Rahmens")
    cx, ax, tx = widerstandsflaeche(rahmen)
    cy, ay, _ = widerstandsflaeche(rahmen[:, :, [1, 0, 2]])
    cz, az, _ = widerstandsflaeche(np.stack([-rahmen[:, :, 2], rahmen[:, :, 1], rahmen[:, :, 0]], -1))
    v = m.volumen.copy()
    v[[k for r in rot if r.scheibe for k in r.koerper]] = 0.0                # Platzhalter-Scheiben wiegen nichts
    vol = float(v.sum() * f_mm**3) if v.sum() > 0 else float(fest.sum() * dx**3)
    if v.sum() > 0:
        s = (m.schwerpunkte * v[:, None]).sum(0) / v.sum()
        schwer = R @ s * f_mm + versch
    else:
        schwer = urspr + np.argwhere(fest).mean(0) * dx
        hinweise.append("Die Datei enthält nur Flächen, keine Volumenkörper. Volumen und CAD-Schwerpunkt sind geschätzt.")
    alle = t.reshape(-1, 3)
    ausd = np.ptp(alle, axis=0)
    for i in range(3):                    # Rotorkreise gehören zur Baugröße
        if i < 2:
            ausd[i] = max(alle[:, i].max(), max(r.mitte[i] + r.radius for r in rot)) - \
                min(alle[:, i].min(), min(r.mitte[i] - r.radius for r in rot))
    diag = max(np.linalg.norm(p.mitte[:2] - q.mitte[:2]) for p, q in combinations(rot, 2))
    melde(1.0, "Geometrie fertig")
    return Drohne(m.name, t, knr, prop, R, versch, f_mm, rot, quelle, vol, schwer, float(ausd[1]), float(ausd[0]), float(ausd[2]),
                  float(diag), asym, ax, ay, az, np.array([cx, cy, cz]), _groesste_teile(tx), hinweise)


def _groesste_teile(t, zahl=3):
    """Fasst die Widerstandsbeiträge zu wenigen Orten zusammen."""
    if not len(t):
        return []
    ges = t[:, 0].sum()
    breite = max(np.ptp(t[:, 1:], axis=0).max(), 1e-6)
    rest, aus = t.copy(), []
    while len(rest) and len(aus) < zahl:
        i = int(np.argmax(rest[:, 0]))
        m = np.linalg.norm(rest[:, 1:] - rest[i, 1:], axis=1) < 0.2 * breite
        aus.append((float(rest[m, 0].sum() / ges), np.average(rest[m, 1:], axis=0, weights=rest[m, 0])))
        rest = rest[~m]
    aus.sort(key=lambda q: -q[0])
    return aus


# ------------------------------------------------------------------------------ Flugrechnung
@dataclass
class DrohnenErgebnis:
    f: Drohne
    v: Vorgaben
    schub_max: float                   # N, alle vier zusammen, Stand
    schub_angenommen: bool
    schub_netto: float                 # N nach Abzug der Verluste durch Rahmenteile im Strahl
    verlust: float
    steigung: float                    # m
    drehzahl_max: float                # 1/s
    reserve: float                     # Schub-Gewicht-Verhältnis
    v_i: float                         # induzierte Geschwindigkeit im Schweben [m/s]
    last_schweben: float               # Anteil des Höchstschubs im Schweben
    leistung_schweben: float           # W an den Wellen
    motorlast: np.ndarray              # Anteil jedes Motors am Gewicht (4,)
    sp: np.ndarray                     # Schwerpunkt (x, y) gegenüber der Motormitte
    sp_vorgegeben: bool
    # Horizontalflug
    v_reihe: np.ndarray = None         # m/s
    neigung: np.ndarray = None         # ° Nase nach unten
    schub: np.ndarray = None           # nötiger Schub [N]
    schub_verf: np.ndarray = None      # verfügbarer Schub [N]
    leistung: np.ndarray = None        # W
    anteile: np.ndarray = None         # (n, 3) Widerstand: Rahmen längs, Rahmen von oben, Rotoren [N]
    v_max: float = 0.0
    v_max_bereich: tuple = (0.0, 0.0)
    neigung_max: float = 0.0
    grenze_text: str = ""
    v_reise: float = 0.0
    neigung_reise: float = 0.0
    steigen: float = 0.0
    masse_empf: float = 0.0
    masse_max: float = 0.0
    steigung_art: str = ""
    blaetter: int = 2
    blaetter_art: str = "angenommen"
    motor: Motor | None = None
    vollgas: Vollgas | None = None
    start: object = None               # start.Quadstart
    typ: str = "drohne"

    def schraube(self, faktor=1.0) -> Luftschraube:
        """Einer der vier Propeller; faktor verändert den Schub (Unsicherheit)."""
        return Luftschraube(self.schub_max * faktor / 4, self.v.dichte, self.c_ref, self.steigung, self.blaetter, self.motor, faktor)

    @property
    def c_ref(self) -> float:
        return 2 * self.f.rotoren[0].radius

    @property
    def drehmoment(self) -> np.ndarray:
        """Drehmoment, mit dem jeder Propeller den Rahmen im Schweben gegen seine Laufrichtung dreht [Nm]."""
        ls = self.schraube()
        t = self.motorlast * self.v.masse * G / max(1 - self.verlust, 0.3)
        return np.array([ls.leistung(x, 0.0, 0.0) / (2 * np.pi * max(float(ls.drehzahl(x, 0.0)), 1e-6)) for x in t])

    @property
    def rotorflaeche(self) -> float:
        return sum(r.flaeche for r in self.f.rotoren)

    @property
    def x_sp(self):
        return float(self.sp[0])


def schraeg(th):
    """Widerstandsfaktoren (längs, von oben) bei der Neigung th [rad], bezogen auf die gerade Anströmung.

    Angepasst an die 3D-Simulation zweier Rahmen bei 0 bis 88°: Flache Rahmen erreichen schon bei 45° fast die volle Kraft
    der senkrechten Anströmung, und mit der Neigung verschwindet der Windschatten hinter den vorderen Teilen.
    """
    s, c = np.sin(th), np.cos(th)
    return c * (1 + 1.2 * s), 1.35 * s / (1 + (1.27 * s) ** 6) ** (1 / 6)


def _gleichgewicht(v, W, rho, cwa, rm: Luftschraube):
    """Neigung und Schub für den Horizontalflug mit Geschwindigkeit v. Liefert (theta, T, Anteile)."""
    q = 0.5 * rho * v**2

    def kraefte(th):
        x, z = schraeg(th)
        return q * x * cwa[0], q * z * cwa[2]                             # in Rahmenachsen, nach hinten / nach unten

    lo, hi = 0.0, np.radians(89)
    T = H = 0.0
    for _ in range(46):
        th = (lo + hi) / 2
        fx, fz = kraefte(th)
        # Kräfte quer zur Flugrichtung geben den Schub, längs die Neigung
        T = (W + fz * np.cos(th) - fx * np.sin(th)) / np.cos(th)
        T = max(T, 0.02 * W)
        for _k in range(3):
            n = rm.drehzahl(T / 4, v * np.sin(th))
            H = 0.40 * T * v * np.cos(th) / max(np.pi * n * rm.d, 1e-6)
            T = max((W + fz * np.cos(th) - (fx + H) * np.sin(th)) / np.cos(th), 0.02 * W)
        laengs = T * np.sin(th) - (fx + H) * np.cos(th) - fz * np.sin(th)
        if laengs > 0:
            hi = th
        else:
            lo = th
    fx, fz = kraefte(th)
    return th, T, np.array([fx * np.cos(th), fz * np.sin(th), H * np.cos(th)])


def _hoechstgeschwindigkeit(W, rho, cwa, rm, eta, grenze=None, reihe=None):
    """Größte Geschwindigkeit, bei der der Schub im Horizontalflug noch reicht."""
    v = 0.5
    letzte, art = 0.0, "Schub"
    while v < 200:
        th, T, ant = _gleichgewicht(v, W, rho, cwa, rm)
        verf = 4 * rm.verfuegbar(v * np.sin(th)) * eta
        if reihe is not None:
            reihe.append((v, np.degrees(th), T, verf, 4 * rm.leistung(T / 4 / eta, v, v * np.sin(th)), *ant))
        if grenze and np.degrees(th) > grenze:
            art = "Neigung"
            break
        if T > verf:
            break
        letzte = v
        v += max(0.25, 0.01 * v)
    return letzte, art


def propellerdaten(rotoren, v: Vorgaben):
    """Durchmesser, Steigung und Blattzahl mit ihrer Herkunft: angegeben, aus dem CAD oder angenommen."""
    d = 2 * rotoren[0].radius
    cad = not v.durchmesser
    gemessen = float(np.median([r.steigung for r in rotoren])) if cad else 0.0
    gezaehlt = max((r.blaetter for r in rotoren), default=0) if cad else 0
    herkunft = lambda a, b: "angegeben" if a else "aus dem CAD" if b else "angenommen"          # noqa: E731
    return (d, float(v.steigung or gemessen or 0.6 * d), herkunft(v.steigung, gemessen),
            int(v.blaetter or gezaehlt or blattzahl_annahme(d)), herkunft(v.blaetter, gezaehlt))


def rechne(f: Drohne, v: Vorgaben, fortschritt=None) -> DrohnenErgebnis:
    melde = fortschritt or (lambda *_: None)
    if v.masse <= 0:
        raise RechenFehler("Bitte ein Gewicht größer als 0 eingeben.")
    rho = v.dichte
    W = v.masse * G
    d, steig, steigung_art, blaetter, blaetter_art = propellerdaten(f.rotoren, v)
    motor = zellen_waehlen(v.motor, d, steig, blaetter, rho) if v.motor is not None else None
    annahme = motor is None and not v.schub
    schub = 4 * vollgas(motor, rho, d, steig, blaetter).schub if motor else v.schub or SCHUB_ANNAHME * W
    rm = Luftschraube(schub / 4, rho, d, steig, blaetter, motor)
    # Rahmenteile im Propellerstrahl: Staudruck des Strahls mal Fläche, bezogen auf den Schub
    verlust = float(np.mean([0.45 * r.versperrt for r in f.rotoren]))
    eta = 1 - verlust
    netto = schub * eta
    v_i = float(np.sqrt(W / eta / 4 / (2 * rho * rm.a)))
    P = float(W / eta * v_i / rm.fm)
    sp = f.schwerpunkt_cad[:2].copy()
    vorgegeben = v.schwerpunkt is not None
    if vorgegeben:
        sp = np.array([v.schwerpunkt, 0.0])
    last = _motorlast(f, sp)
    e = DrohnenErgebnis(f, v, float(schub), annahme, float(netto), verlust, float(steig), rm.n0, float(schub / W), v_i,
                        float(W / netto), P, last, sp, vorgegeben)
    e.motor, e.blaetter = motor, blaetter
    e.vollgas = vollgas(motor, rho, d, steig, blaetter) if motor else None
    e.blaetter_art, e.steigung_art = blaetter_art, steigung_art
    if netto <= 1.02 * W:
        e.v_max_bereich = (0.0, 0.0)
        e.grenze_text = "Schub reicht nicht zum Schweben"
        e.v_reihe = np.zeros(1)
        e.neigung, e.schub, e.schub_verf = np.zeros(1), np.array([W]), np.array([netto])
        e.leistung, e.anteile = np.array([P]), np.zeros((1, 3))
        e.masse_empf, e.masse_max = netto / 2.0 / G, netto / 1.5 / G
        return e
    melde(0.4, "Horizontalflug")
    reihe = []
    e.v_max, art = _hoechstgeschwindigkeit(W, rho, f.cwa, rm, eta, v.neigung_max, reihe)
    r = np.array(reihe)
    e.v_reihe, e.neigung, e.schub, e.schub_verf, e.leistung, e.anteile = r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5:]
    e.grenze_text = "begrenzt durch den Schub" if art == "Schub" else "begrenzt durch die Neigung"
    # Widerstand stumpfer Rahmen ist auf etwa +30/-25 % bekannt
    s = 0.15 if motor else 0.0                       # Schub aus der Motorbezeichnung trifft auf etwa 15 %
    e.v_max_bereich = tuple(_hoechstgeschwindigkeit(W, rho, f.cwa * k, e.schraube(t), eta, v.neigung_max)[0]
                            for k, t in ((1.3, 1 - s), (0.75, 1 + s)))
    e.neigung_max = float(np.interp(e.v_max, e.v_reihe, e.neigung))
    k = e.v_reihe <= max(0.85 * e.v_max, 2.0)
    e.v_reise = v.geschwindigkeit or float(e.v_reihe[k][np.argmin((e.leistung / e.v_reihe)[k])])
    e.v_reise = min(e.v_reise, e.v_max) if e.v_max > 0 else e.v_reise
    e.neigung_reise = float(np.interp(e.v_reise, e.v_reihe, e.neigung))
    # senkrechtes Steigen
    w = 0.0
    while w < 100 and 4 * rm.verfuegbar(w + 0.1) * eta > W + 0.5 * rho * (w + 0.1) ** 2 * f.cwa[2]:
        w += 0.1
    e.steigen = w
    e.masse_empf, e.masse_max = netto / 2.0 / G, netto / 1.5 / G
    melde(0.8, "Startphase")
    e.start = start.quadstart(e)
    melde(1.0, "Beiwerte fertig")
    return e


def _motorlast(f: Drohne, sp) -> np.ndarray:
    """Verteilung des Gewichts auf die vier Motoren im Schweben (kleinste Quadrate, Giermoment null)."""
    p = np.array([r.mitte[:2] for r in f.rotoren])
    s = np.array([r.drehsinn for r in f.rotoren], float)
    gr = np.abs(p).max()
    A = np.stack([np.ones(4), p[:, 0] / gr, p[:, 1] / gr, 0.05 * s])
    return np.linalg.lstsq(A, np.array([1.0, sp[0] / gr, sp[1] / gr, 0.0]), rcond=None)[0]


def hoechstgeschwindigkeit_fuer_masse(e: DrohnenErgebnis, masse) -> np.ndarray:
    rho = e.v.dichte
    rm = e.schraube()
    return np.array([_hoechstgeschwindigkeit(m * G, rho, e.f.cwa, rm, 1 - e.verlust, e.v.neigung_max)[0]
                     if (1 - e.verlust) * e.schub_max > 1.02 * m * G else 0.0 for m in np.atleast_1d(masse)])
