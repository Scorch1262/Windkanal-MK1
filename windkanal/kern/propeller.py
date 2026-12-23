"""Propeller im CAD-Modell: echte Propeller und einfache Scheiben als Platzhalter.

Viele Modelle enthalten statt des Propellers nur eine Scheibe mit seinem Durchmesser. Sie soll keinen Widerstand erzeugen,
sondern als Antrieb gelten. Hier werden solche Scheiben gefunden, vermessen und, falls sie mit Motor oder Rumpf zu einem Körper
verschmolzen sind, abgetrennt. Koordinaten wie in der STEP-Datei [mm], solange nichts anderes dabeisteht.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .koerperwerte import koerperwerte
from .step_lader import RohModell

DICK = 0.15                    # eine Scheibe ist höchstens so dick, bezogen auf den Durchmesser
VOLL = 0.86                    # und füllt mindestens diesen Anteil ihrer Kreisfläche
GROESSTER = 0.25               # Propellerradius am Flugzeug höchstens, bezogen auf die Diagonale des Modells


@dataclass
class Rotor:
    """Ein Propeller im gedrehten Modell [m]."""
    mitte: np.ndarray              # Mitte der Propellerebene
    radius: float
    drehsinn: int                  # +1 / -1, gegen / im Uhrzeigersinn, von der Spitze der Schubachse aus gesehen
    motor: float                   # Motorradius
    koerper: list = field(default_factory=list)      # Körpernummern des Propellers
    versperrt: float = 0.0         # Anteil der Kreisfläche über oder unter Rahmenteilen
    beruehrt: bool = False         # Rahmen ragt in die Propellerebene
    steigung: float = 0.0          # aus dem CAD-Propeller gemessen [m], 0 = unbekannt
    blaetter: int = 0              # aus dem CAD-Propeller gezählt, 0 = unbekannt
    scheibe: bool = False          # im CAD nur als Scheibe gezeichnet
    achse: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))      # Richtung des Schubs
    gewunden: int = 0              # Drehsinn, für den die CAD-Blätter gebaut sind, 0 = unbekannt

    @property
    def flaeche(self) -> float:
        return float(np.pi * self.radius**2)

    @property
    def spiegeln(self) -> bool:
        """Die CAD-Blätter sind für die andere Drehrichtung gebaut."""
        return self.gewunden * self.drehsinn < 0


@dataclass
class Scheibe:
    """Form eines Körpers, betrachtet als Propeller."""
    koerper: int
    mitte: np.ndarray
    achse: np.ndarray              # Einheitsvektor, Vorzeichen offen
    radius: float
    dicke: float
    fuellung: float                # Anteil der Kreisfläche, den der Körper abdeckt

    @property
    def voll(self) -> bool:
        return self.fuellung > VOLL and self.dicke < DICK * 2 * self.radius

    def gleicht(self, q: "Scheibe") -> bool:
        return abs(self.radius / q.radius - 1) < 0.02 and abs(self.dicke - q.dicke) < 0.02 * q.radius and \
            abs(self.fuellung - q.fuellung) < 0.05 and abs(self.achse @ q.achse) > 0.97


# ------------------------------------------------------------------------------- Vermessen
@njit(cache=True, nogil=True)
def _momente(t, k, fl, s, q):
    """Oberfläche, Flächenschwerpunkt und zweite Momente je Körper."""
    for i in range(len(t)):
        j = k[i]
        if j < 0:
            continue
        a, b, c = t[i, 0], t[i, 1], t[i, 2]
        ux, uy, uz, vx, vy, vz = b[0] - a[0], b[1] - a[1], b[2] - a[2], c[0] - a[0], c[1] - a[1], c[2] - a[2]
        f = np.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2) / 2
        fl[j] += f
        for x in range(3):
            sx = a[x] + b[x] + c[x]
            s[j, x] += f * sx / 3
            for y in range(3):
                q[j, x, y] += f / 12 * (a[x] * a[y] + b[x] * b[y] + c[x] * c[y] + sx * (a[y] + b[y] + c[y]))


@njit(cache=True, nogil=True)
def _um_achse(t, k, mitte, achse, weit, unten, oben, schatten):
    for i in range(len(t)):
        j = k[i]
        if j < 0:
            continue
        m, a = mitte[j], achse[j]
        for e in range(3):
            x, y, z = t[i, e, 0] - m[0], t[i, e, 1] - m[1], t[i, e, 2] - m[2]
            h = x * a[0] + y * a[1] + z * a[2]
            weit[j] = max(weit[j], x * x + y * y + z * z - h * h)
            unten[j], oben[j] = min(unten[j], h), max(oben[j], h)
        p, q, r = t[i, 0], t[i, 1], t[i, 2]
        ux, uy, uz, vx, vy, vz = q[0] - p[0], q[1] - p[1], q[2] - p[2], r[0] - p[0], r[1] - p[1], r[2] - p[2]
        schatten[j] += abs((uy * vz - uz * vy) * a[0] + (uz * vx - ux * vz) * a[1] + (ux * vy - uy * vx) * a[2]) / 2


def vermessen(t, k, n, richtung=None) -> list[Scheibe]:
    """Beschreibt jeden der n Körper als Scheibe um seine flachste Achse, oder um die Hauptachse nahe ``richtung``."""
    if n == 0:
        return []
    fl, s, q = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3))
    t = np.ascontiguousarray(t, np.float64)
    k = np.ascontiguousarray(k, np.int64)
    _momente(t, k, fl, s, q)
    ok = fl > 0
    f = np.where(ok, fl, 1.0)
    m = s / f[:, None]
    kov = q / f[:, None, None] - m[:, :, None] * m[:, None, :]
    _, vek = np.linalg.eigh(kov)
    achse = vek[:, :, 0].copy()
    if richtung is not None:
        treffer = np.abs(np.einsum("nab,a->nb", vek, np.asarray(richtung, float)))
        i = np.argmax(treffer, 1)
        nah = treffer[np.arange(n), i] > 0.9
        achse[nah] = vek[np.arange(n), :, i][nah]
    weit, unten, oben, schatten = np.zeros(n), np.full(n, np.inf), np.full(n, -np.inf), np.zeros(n)
    _um_achse(t, k, m, np.ascontiguousarray(achse), weit, unten, oben, schatten)
    r = np.sqrt(np.maximum(weit, 0))
    aus = []
    for j in range(n):
        if not ok[j] or r[j] <= 0:
            aus.append(Scheibe(j, m[j], achse[j], 0.0, 0.0, 0.0))
            continue
        aus.append(Scheibe(j, m[j] + achse[j] * (unten[j] + oben[j]) / 2, achse[j], float(r[j]), float(oben[j] - unten[j]),
                           float(schatten[j] / 2 / (np.pi * r[j] ** 2))))
    return aus


def ausrichten(achse) -> np.ndarray:
    """Matrix, deren Zeilen die Achsen eines Systems mit z = achse sind (dreht Punkte in dieses System)."""
    z = np.asarray(achse, float) / np.linalg.norm(achse)
    x = np.cross([0, 1.0, 0] if abs(z[1]) < 0.9 else [1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def blattsteigung(t, mitte, radius):
    """Misst Steigung und Drehsinn am CAD-Propeller bei 70 bis 80 % des Radius. Liefert (Steigung [m], ±1, Blattzahl) oder (0, 0, 0).

    t: Dreiecke in einem System, dessen z-Achse die Drehachse ist.
    """
    fl = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    i = rng.choice(len(t), 60_000, p=fl / fl.sum())
    a, b = rng.random((2, len(i)))
    um = a + b > 1
    a[um], b[um] = 1 - a[um], 1 - b[um]
    p = (t[i, 0] + a[:, None] * (t[i, 1] - t[i, 0]) + b[:, None] * (t[i, 2] - t[i, 0])) - mitte
    r = np.hypot(p[:, 0], p[:, 1])
    m = (r > 0.70 * radius) & (r < 0.80 * radius)
    if m.sum() < 200:
        return 0.0, 0, 0
    w, z, r = np.arctan2(p[m, 1], p[m, 0]), p[m, 2], r[m]
    o = np.argsort(w)
    w, z, r = w[o], z[o], r[o]
    lu = np.diff(np.append(w, w[0] + 2 * np.pi))
    schnitt = np.nonzero(lu > 0.25)[0]                                # Lücken zwischen den Blättern
    if not 1 < len(schnitt) < 9:
        return 0.0, 0, 0
    w, z, r = (np.roll(q, -schnitt[0] - 1) for q in (w, z, r))
    w = np.where(w < w[0], w + 2 * np.pi, w)
    aus, ort, schlank = [], [], []
    for k in np.split(np.arange(len(w)), np.nonzero(np.diff(w) > 0.25)[0] + 1):
        s = np.stack([(w[k] - w[k].mean()) * r[k], z[k] - z[k].mean()])
        wert, vek = np.linalg.eigh(s @ s.T)
        x, y = vek[:, 1]
        aus.append(np.arctan2(y * np.sign(x or 1), abs(x)))
        ort.append((w[k][0] + w[k][-1]) / 2)
        schlank.append(np.sqrt(wert[1] / max(wert[0], 1e-30)))
    b = float(np.median(aus))
    teilung = np.diff(np.append(ort, ort[0] + 2 * np.pi)) * len(ort) / (2 * np.pi)
    # Blätter sind gleichmäßig verteilt, flach und alle gleich gewunden. Bei Flügeln sind links und rechts gespiegelt, runde Teile sind nicht flach.
    if not 0.03 < abs(b) < 1.0 or np.ptp(aus) > 0.15 or abs(teilung - 1).max() > 0.15 or np.median(schlank) < 1.8:
        return 0.0, 0, len(aus)
    return 2 * np.pi * 0.75 * radius * np.tan(abs(b)), int(np.sign(b)), len(aus)


# ------------------------------------------------------------------- Scheiben abtrennen
def _abtrennen(m: RohModell, k: int, mitte, achse, radius, von, bis) -> RohModell | None:
    """Schneidet aus Körper k die Scheibe heraus, die zwischen den Höhen von und bis auf der Achse liegt. Die Schnittstellen werden geschlossen."""
    i = np.nonzero(m.koerper == k)[0]
    t = m.dreiecke[i]
    d = t - mitte
    h = d @ achse
    r = np.sqrt(np.maximum((d**2).sum(2) - h**2, 0))
    tol = 0.004 * radius
    drin = ((h > von - tol) & (h < bis + tol) & (r < radius + tol)).all(1)
    if drin.sum() < 12 or drin.all():
        return None
    n = np.cross(t[drin, 1] - t[drin, 0], t[drin, 2] - t[drin, 0])
    if np.abs(n @ achse).sum() / 4 < 0.75 * np.pi * radius**2:              # Ober- und Unterseite müssen da sein
        return None
    # offene Ränder zwischen Scheibe und Rest mit einem Fächer schließen
    _, nr = np.unique(np.round(t.reshape(-1, 3) / (1e-5 * radius)).astype(np.int64), axis=0, return_inverse=True)
    nr = nr.reshape(-1, 3)
    kanten = np.concatenate([nr[drin][:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    ecken = np.concatenate([t[drin][:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    gegen = {(a, b) for a, b in kanten.tolist()}
    rand = np.array([(b, a) not in gegen for a, b in kanten.tolist()])
    deckel = []
    if rand.any():
        gruppe = {}

        def wurzel(a):
            while gruppe.setdefault(a, a) != a:
                a = gruppe[a]
            return a
        for a, b in kanten[rand].tolist():
            gruppe[wurzel(a)] = wurzel(b)
        zu = np.array([wurzel(a) for a, _ in kanten[rand].tolist()])
        for g in np.unique(zu):
            e = ecken[rand][zu == g]
            c = np.broadcast_to(e.reshape(-1, 3).mean(0), (len(e), 3))
            deckel.append(np.stack([e[:, 0], e[:, 1], c], 1))
    deckel = np.concatenate(deckel) if deckel else np.zeros((0, 3, 3))
    neu = m.anzahl_koerper
    koerper = m.koerper.copy()
    koerper[i[drin]] = neu
    dreiecke = np.concatenate([m.dreiecke, deckel, deckel[:, ::-1]])         # Rest und Scheibe werden beide wieder dicht
    koerper = np.concatenate([koerper, np.full(len(deckel), k), np.full(len(deckel), neu)]).astype(m.koerper.dtype)
    vol, schwer = koerperwerte(dreiecke, koerper, neu + 1)
    vol[:neu][np.arange(neu) != k] = np.delete(m.volumen, k)
    schwer[:neu][np.arange(neu) != k] = np.delete(m.schwerpunkte, k, 0)
    return replace(m, dreiecke=dreiecke, koerper=koerper, volumen=vol, schwerpunkte=schwer)


def _runde_raender(m: RohModell):
    """Flache, rundum laufende Zylinderflächen: (Mitte, Achse, Radius, Dicke). In Hälften geteilte Zylinder zählen zusammen."""
    z = m.zylinder
    z = z[(z[:, 7] < DICK * 2 * z[:, 6]) & (z[:, 6] > 0)] if len(z) else z
    aus, offen = [], list(range(len(z)))
    if len(offen) > 3000:                                                  # riesige Baugruppen: nur die größten Ränder
        offen = np.argsort(-z[:, 6])[:3000].tolist()
    while offen:
        i = offen.pop(0)
        gl = [j for j in offen if abs(z[j, 6] / z[i, 6] - 1) < 1e-3 and np.linalg.norm(z[j, :3] - z[i, :3]) < max(z[i, 7], 1e-3 * z[i, 6])
              and abs(z[j, 3:6] @ z[i, 3:6]) > 0.999]
        if z[[i, *gl], 8].sum() > 6.0:
            aus.append((z[i, :3], z[i, 3:6] / np.linalg.norm(z[i, 3:6]), float(z[i, 6]), float(z[i, 7])))
        offen = [j for j in offen if j not in gl]
    return aus


def verschmolzene_trennen(m: RohModell) -> tuple[RohModell, list[int]]:
    """Trennt Propellerscheiben ab, die mit Motor, Welle oder Rumpf ein Körper sind. Liefert (Modell, neue Körpernummern)."""
    raender = _runde_raender(m)
    if not raender or not m.anzahl_koerper:
        return m, []
    gross = float(np.linalg.norm(np.subtract(*m.grenzen)))
    raender = sorted((q for q in raender if q[2] > 0.03 * gross), key=lambda q: -q[2])[:24]
    ganz = {s.koerper for s in vermessen(m.dreiecke, m.koerper, m.anzahl_koerper) if s.voll}
    neue = []
    for c, a, r, dicke in raender:
        d = m.dreiecke - c
        h = d @ a
        ab = np.sqrt(np.maximum((d**2).sum(2) - h**2, 0))
        am_rand = (np.abs(ab - r) < 0.004 * r).all(1) & (np.abs(h) < 1.05 * dicke).all(1) & (m.koerper >= 0)
        if not am_rand.any():
            continue
        k = int(np.bincount(m.koerper[am_rand]).argmax())
        if k in ganz or k in neue:
            continue
        w = am_rand & (m.koerper == k)
        q = _abtrennen(m, k, c, a, r, float(h[w].min()), float(h[w].max()))
        if q is not None:
            m = q
            neue.append(m.anzahl_koerper - 1)
    return m, neue


def _ebene_scheibe(m: RohModell, i: int):
    """Scheibe, zu der das angeklickte Dreieck i gehört: (Mitte, Achse, Radius, von, bis) oder None."""
    k = m.koerper[i]
    t = m.dreiecke[m.koerper == k]
    e = m.dreiecke[i]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fl = np.linalg.norm(n, axis=1)
    n = n / np.maximum(fl, 1e-30)[:, None]
    a = np.cross(e[1] - e[0], e[2] - e[0])
    a /= np.linalg.norm(a)
    gr = float(np.linalg.norm(np.ptp(t.reshape(-1, 3), axis=0)))
    h = (t - e[0]) @ a
    eben = (np.abs(h) < 1e-4 * gr).all(1) & (n @ a > 0.999)
    p = t[eben].reshape(-1, 3)
    R = ausrichten(a)
    q = p @ R.T
    c = (q.min(0) + q.max(0)) / 2
    ab = np.hypot(q[:, 0] - c[0], q[:, 1] - c[1])
    r = float(ab.max())
    aussen = ab > 0.985 * r
    sektor = np.unique(np.floor(np.arctan2(q[aussen, 1] - c[1], q[aussen, 0] - c[0]) / (np.pi / 6)))
    if len(sektor) < 12 or fl[eben].sum() / 2 < 0.6 * np.pi * r**2:
        return None
    m0 = R.T @ c
    d = t - m0
    hh = d @ a
    ab = np.sqrt(np.maximum((d**2).sum(2) - hh**2, 0))
    rueck = (n @ a < -0.99) & (ab < 1.01 * r).all(1) & (hh < 1e-4 * gr).all(1) & (hh > -2 * DICK * 2 * r).all(1)
    if not rueck.any():
        return None
    tief = np.round(hh[rueck].mean(1) / (2e-3 * r))
    lagen, zu = np.unique(tief, return_inverse=True)
    f = np.bincount(zu, fl[rueck]) / 2
    j = int(np.argmax(f))
    if f[j] < 0.5 * np.pi * r**2:
        return None
    return m0, a, r, float(lagen[j] * 2e-3 * r), 0.0


def lose_teile(m: RohModell) -> tuple[RohModell, list[int]]:
    """Macht aus zusammenhängenden Flächen, die zu keinem Körper gehören, eigene Körper. Liefert (Modell, neue Körpernummern).

    Ihr Volumen bleibt 0, denn offene Flächen umschließen keins. Als Schwerpunkt gilt der ihrer Oberfläche.
    """
    lose = np.nonzero(m.koerper < 0)[0]
    if not len(lose):
        return m, []
    t = m.dreiecke[lose].astype(np.float64)
    gr = float(np.ptp(m.dreiecke.reshape(-1, 3), axis=0).max())
    _, nr = np.unique(np.round(t.reshape(-1, 3) / (1e-5 * gr)).astype(np.int64), axis=0, return_inverse=True)
    nr = nr.reshape(-1, 3)
    a, b = np.concatenate([nr[:, 0], nr[:, 1]]), np.concatenate([nr[:, 1], nr[:, 2]])
    _, teil = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (nr.max() + 1,) * 2), directed=False)
    _, zu = np.unique(teil[nr[:, 0]], return_inverse=True)
    n, zu = int(zu.max()) + 1, zu.ravel().astype(np.int64)
    fl, s, q = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3))
    _momente(np.ascontiguousarray(t), zu, fl, s, q)
    neu = m.anzahl_koerper
    koerper = m.koerper.copy()
    koerper[lose] = neu + zu
    return replace(m, koerper=koerper, volumen=np.append(m.volumen, np.zeros(n)),
                   schwerpunkte=np.concatenate([m.schwerpunkte.reshape(-1, 3), s / np.maximum(fl, 1e-30)[:, None]])), list(range(neu, neu + n))


def _naechstes_dreieck(t, p) -> int:
    """Dreieck, das dem Punkt p am nächsten liegt (Abstand zur Fläche, nicht nur zur Mitte)."""
    lo, hi = t.min(1), t.max(1)
    kasten = np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0), axis=1)
    w = np.nonzero(kasten <= np.partition(kasten, min(200, len(t) - 1))[min(200, len(t) - 1)] + 1e-9)[0]
    a, u, v = t[w, 0], t[w, 1] - t[w, 0], t[w, 2] - t[w, 0]
    best, wert = int(w[0]), np.inf
    for gx in np.linspace(0, 1, 9):                                     # fein genug, das Dreieck selbst ist getroffen worden
        for gy in np.linspace(0, 1 - gx, 9):
            d = np.linalg.norm(a + gx * u + gy * v - p, axis=1)
            j = int(np.argmin(d))
            if d[j] < wert:
                best, wert = int(w[j]), d[j]
    n = np.cross(u, v)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    # Lot auf die Ebene, wenn der Fußpunkt im Dreieck liegt
    q = p - a
    ho = np.abs((q * n).sum(1))
    uu, vv, uv, qu, qv = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1), (q * u).sum(1), (q * v).sum(1)
    de = np.maximum(uu * vv - uv**2, 1e-30)
    s, r = (vv * qu - uv * qv) / de, (uu * qv - uv * qu) / de
    innen = (s >= -1e-6) & (r >= -1e-6) & (s + r <= 1 + 1e-6)
    if innen.any():
        j = np.nonzero(innen)[0][int(np.argmin(ho[innen]))]
        if ho[j] <= wert:
            best = int(w[j])
    return best


def _auf_motorachse(m: RohModell, s: Scheibe) -> bool:
    """Läuft die Achse durch einen kleineren Zylinder (Motor, Welle, Nabe)?"""
    z = m.zylinder
    if not len(z):
        return False
    d = z[:, :3] - s.mitte
    h = d @ s.achse
    ab = np.sqrt(np.maximum((d**2).sum(1) - h**2, 0))
    return bool(((ab < 0.03 * s.radius) & (np.abs(z[:, 3:6] @ s.achse) > 0.99) & (z[:, 6] < 0.6 * s.radius) & (np.abs(h) < 1.5 * s.radius)).any())


def _wie_propeller(m: RohModell, s: Scheibe, streng=False) -> bool:
    """Ein Körper mit mehreren Blättern, die alle im selben Sinn gewunden sind.

    streng=False lässt auch ungewundene Blätter auf einer Motorachse gelten. Ein Flügel mit einem Bohrloch in der Mitte sieht genauso aus.
    """
    if s.radius <= 0 or s.dicke > 0.36 * 2 * s.radius or not 0.02 < s.fuellung < 0.7:
        return False
    R = ausrichten(s.achse)
    _, sinn, blaetter = blattsteigung(m.dreiecke[m.koerper == s.koerper] @ R.T, R @ s.mitte, s.radius)
    return bool(sinn) or not streng and blaetter > 1 and _auf_motorachse(m, s)


def anklicken(m: RohModell, punkt, richtung) -> tuple[RohModell, list[int], str]:
    """Der Benutzer hat an ``punkt`` auf einen Propeller oder eine Scheibe geklickt. richtung: übliche Schubachse.

    Liefert (Modell, Körpernummern, Fehlertext). Gleich große Scheiben mit gleicher Achse gelten als weitere Propeller.
    """
    i = _naechstes_dreieck(m.dreiecke, np.asarray(punkt, float))
    if m.koerper[i] < 0:
        m, _ = lose_teile(m)
    k = int(m.koerper[i])
    alle = vermessen(m.dreiecke, m.koerper, m.anzahl_koerper, richtung)
    s = alle[k]
    if not (s.voll or _wie_propeller(m, s)):
        q = _ebene_scheibe(m, i)
        m2 = None
        if q is not None:
            m2 = _abtrennen(m, k, *q)
        if m2 is None:                                                     # auf den Rand geklickt?
            m3, neue = verschmolzene_trennen(m)
            if neue:
                j = m3.koerper[_naechstes_dreieck(m3.dreiecke, np.asarray(punkt, float))]
                m2 = m3 if j in neue else None
                k = int(j)
        else:
            k = m2.anzahl_koerper - 1
        if m2 is not None:
            m = m2
            m3, neue = verschmolzene_trennen(m)                            # die übrigen Scheiben sind vermutlich ebenso gebaut
            alle = vermessen(m3.dreiecke, m3.koerper, m3.anzahl_koerper, richtung)
            s = alle[k]
            if any(q.gleicht(s) for q in alle if q.koerper in neue):
                m = m3
            else:
                alle = [q for q in alle if q.koerper < m.anzahl_koerper]
        elif not (s.fuellung > VOLL and s.dicke < 0.3 * 2 * s.radius):      # sehr dicke Scheibe: auf ausdrücklichen Wunsch
            return m, [], "Dieses Teil ist weder eine flache Scheibe noch ein Propeller."
    if abs(s.achse @ np.asarray(richtung, float)) < 0.8:
        return m, [], "Diese Scheibe steht quer zur Schubrichtung. Bitte zuerst „Vorne“ und „Unten“ prüfen."
    return m, [k] + [q.koerper for q in alle if q.koerper != k and q.radius > 0 and q.gleicht(s)], ""


# ------------------------------------------------------------------------- Flugzeug
def _ragt_frei(m: RohModell, s: Scheibe) -> bool:
    """Steht der Rand der Scheibe im Freien? Spanten, Hauben und Rückenplatten liegen in oder an einem ebenso dicken Körper."""
    R = ausrichten(s.achse)
    d = (m.dreiecke[(m.koerper != s.koerper)] - s.mitte) @ R.T
    nah = (d[:, :, 2].min(1) < 0.45 * s.radius) & (d[:, :, 2].max(1) > -0.45 * s.radius)
    d = d[nah]
    if not len(d):
        return True
    p = np.concatenate([d.reshape(-1, 3), (d + np.roll(d, 1, 1)).reshape(-1, 3) / 2, d.mean(1)])
    p = p[(np.abs(p[:, 2]) < 0.45 * s.radius) & (np.hypot(p[:, 0], p[:, 1]) > 0.85 * s.radius)]
    winkel = np.unique(np.floor(np.arctan2(p[:, 1], p[:, 0]) / (np.pi / 36)))
    return len(winkel) < 26                                                 # weniger als etwa ein Drittel des Umfangs


def am_flugzeug_suchen(m: RohModell, vorne=None) -> list[int]:
    """Körper, die am Flugzeug Propeller sind: Scheiben oder Blätter quer zur Flugrichtung, die frei herausragen. vorne=None: jede Richtung."""
    gross = float(np.linalg.norm(np.subtract(*m.grenzen)))
    aus = []
    for s in vermessen(m.dreiecke, m.koerper, m.anzahl_koerper):
        if (vorne is None or abs(s.achse @ np.asarray(vorne, float)) > 0.96) and 0.02 * gross < s.radius < GROESSTER * gross and \
                (s.voll or _wie_propeller(m, s, streng=True)) and _ragt_frei(m, s):
            aus.append(s)
    # Nabe, Spinnerplatte oder zweite Scheibe auf derselben Achse: nur die größte zählt
    aus.sort(key=lambda s: -s.radius)
    gut = []
    for s in aus:
        d = [s.mitte - q.mitte for q in gut]
        if not any(np.linalg.norm(x - s.achse * (x @ s.achse)) < 0.5 * s.radius and abs(x @ s.achse) < s.radius for x in d):
            gut.append(s)
    return [s.koerper for s in gut]


def passend(m: RohModell, koerper, richtung) -> list[int]:
    """Nur die markierten Körper, deren Achse in Schubrichtung liegt (nach einem Wechsel von „Vorne“ kann das anders sein)."""
    if not len(koerper):
        return []
    alle = vermessen(m.dreiecke, m.koerper, m.anzahl_koerper, richtung)
    return [k for k in koerper if abs(alle[k].achse @ np.asarray(richtung, float)) > 0.8]


def ohne(m: RohModell, koerper) -> RohModell:
    """Modell ohne die genannten Körper. Die Nummern der übrigen bleiben gleich."""
    if not len(koerper):
        return m
    w = ~np.isin(m.koerper, koerper)
    vol = m.volumen.copy()
    vol[np.asarray(koerper, int)] = 0.0
    return replace(m, dreiecke=m.dreiecke[w], koerper=m.koerper[w], volumen=vol)


def rotoren_am_flugzeug(m: RohModell, koerper, R, f_mm, versch, prop_radius=None) -> list[Rotor]:
    """Rotoren aus den markierten Körpern in flugzeugfesten Achsen [m]. Der Schub zeigt nach vorn."""
    if not len(koerper):
        return []
    aus = []
    alle = vermessen(m.dreiecke, m.koerper, m.anzahl_koerper, R.T @ np.array([-1.0, 0, 0]))
    for k in koerper:
        s = alle[k]
        a = R @ s.achse
        a = a if a[0] < 0 else -a
        mitte = R @ s.mitte * f_mm + versch
        motor, z = 0.12 * s.radius, m.zylinder
        if len(z):
            d = z[:, :3] - s.mitte
            ab = np.sqrt(np.maximum((d**2).sum(1) - (d @ s.achse) ** 2, 0))
            w = (ab < 0.04 * s.radius) & (np.abs(z[:, 3:6] @ s.achse) > 0.99) & (z[:, 6] < 0.5 * s.radius) & (np.abs(d @ s.achse) < 1.2 * s.radius)
            motor = float(max(motor, z[w, 6].max())) if w.any() else motor
        r = Rotor(mitte, prop_radius or s.radius * f_mm, 1, motor * f_mm, [int(k)], scheibe=s.voll or s.fuellung > VOLL, achse=a)
        if not r.scheibe:
            M = ausrichten(a) @ R
            r.steigung, r.gewunden, r.blaetter = blattsteigung(m.dreiecke[m.koerper == k] @ M.T * f_mm, M @ s.mitte * f_mm, s.radius * f_mm)
            r.drehsinn = r.gewunden or 1
        elif mitte[1] < -0.3 * r.radius:                                    # zwei Motoren am Flügel laufen gegeneinander
            r.drehsinn = -1
        aus.append(r)
    return sorted(aus, key=lambda r: (round(r.mitte[1], 3), r.mitte[0]))
