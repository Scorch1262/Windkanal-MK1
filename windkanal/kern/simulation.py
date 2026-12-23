"""Ablauf der räumlichen Simulation: Gitter, Randströmung, Zeitschritte, Aufzeichnung, Auswertung."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy import ndimage

from . import lbm, vlm, voxel
from .aero import Ergebnis
from .wirkscheibe import Wirkscheiben

QUALITAET = {"Schnell": 1.0e6, "Normal": 3.0e6, "Fein": 8.0e6, "Sehr fein": 20.0e6}
U0 = 0.075            # Anströmung in Gittereinheiten
CSM = 0.11            # Smagorinsky-Konstante
REISE, VMAX, SCHWEBEN, START = "Reiseflug", "Höchstgeschwindigkeit", "Schwebeflug", "Start"
GLEITEN = 0.92        # Anteil der Tangentialgeschwindigkeit an der Wand (hohe Reynoldszahl)


@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _verfeinern(g, s, n):
    """Trilinear vom groben Raster (Abstand s Zellen) auf das volle Raster."""
    aus = np.empty((g.shape[0], n[0], n[1], n[2]), np.float32)
    for i in prange(n[0]):
        a = min(i // s, g.shape[1] - 2)
        fa = i / s - a
        for j in range(n[1]):
            b = min(j // s, g.shape[2] - 2)
            fb = j / s - b
            for k in range(n[2]):
                c = min(k // s, g.shape[3] - 2)
                fc = k / s - c
                for q in range(g.shape[0]):
                    h = g[q]
                    aus[q, i, j, k] = (1 - fa) * (
                        (1 - fb) * ((1 - fc) * h[a, b, c] + fc * h[a, b, c + 1])
                        + fb * ((1 - fc) * h[a, b + 1, c] + fc * h[a, b + 1, c + 1])) + fa * (
                        (1 - fb) * ((1 - fc) * h[a + 1, b, c] + fc * h[a + 1, b, c + 1])
                        + fb * ((1 - fc) * h[a + 1, b + 1, c] + fc * h[a + 1, b + 1, c + 1]))
    return aus


@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _druck_an(p, feld, fest, urspr, dx, spiegeln):
    """Trilinear an den Punkten p, feste Zellen ausgenommen."""
    nx, ny, nz = feld.shape
    aus = np.zeros(len(p), np.float32)
    for n in prange(len(p)):
        y = abs(p[n, 1]) if spiegeln else p[n, 1]
        gx, gy, gz = (p[n, 0] - urspr[0]) / dx, (y - urspr[1]) / dx, (p[n, 2] - urspr[2]) / dx
        i = min(max(int(np.floor(gx)), 0), nx - 2)
        j = min(max(int(np.floor(gy)), 0), ny - 2)
        k = min(max(int(np.floor(gz)), 0), nz - 2)
        fx, fy, fz = gx - i, gy - j, gz - k
        s = w = 0.0
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    if not fest[i + a, j + b, k + c]:
                        g = (fx if a else 1 - fx) * (fy if b else 1 - fy) * (fz if c else 1 - fz)
                        if g > 0:
                            w += g
                            s += g * feld[i + a, j + b, k + c]
        aus[n] = s / w if w > 1e-4 else 0.0
    return aus


@dataclass
class Aufzeichnung:
    """Geschwindigkeitsfelder für die Animation (jede zweite Zelle), bezogen auf die Anströmung."""
    urspr: np.ndarray
    dx: float
    bilder: np.ndarray = None         # (n, 3, nx, ny, nz)
    fest: np.ndarray = None
    nah: np.ndarray = None            # wandnahe Zellen (für die Wirbelanzeige ausgeblendet)
    dt: float = 0.0                   # Zeit zwischen zwei Bildern in Sekunden (wirkliche Zeit)
    halb: bool = True
    v: float = 1.0                    # Bezugsgeschwindigkeit [m/s]
    ruhe: float = 1.0                 # Tempo der ungestörten Luft, bezogen auf v (Schweben: 0)
    alpha: float = 0.0
    cp: np.ndarray = None             # (n, Punkte) Druckbeiwert auf dem angezeigten Netz, float16
    kraft: np.ndarray = None          # (n, 3) Luftkraft auf das Modell, flugzeugfest [N]
    start: "Startfilm | None" = None  # nur beim Zustand „Start“: Flugzustand je Bild


@dataclass
class Startfilm:
    """Flugzustand zu jedem Bild der Startsimulation."""
    t: np.ndarray                     # s seit dem Einschalten der Motoren
    hoehe: np.ndarray                 # m über dem Boden
    weg: np.ndarray                   # m nach vorn
    vx: np.ndarray                    # m/s
    vz: np.ndarray
    neigung: np.ndarray               # °
    schub: np.ndarray                 # N, alle Motoren zusammen
    phase: np.ndarray                 # Index in start.PHASEN
    bezug: np.ndarray                 # Bezugsgeschwindigkeit der Rechnung im Bild, geteilt durch die der Anzeige
    luftweg: np.ndarray               # m, die Luft mit der Anzeige-Bezugsgeschwindigkeit bis zum nächsten Bild zurücklegt
    boden: float = 0.0                # Höhe des Bodens in Modellachsen, solange das Modell steht [m]


@dataclass
class Stroemungsfeld:
    """Zeitlich gemitteltes Ergebnis in flugzeugfesten Achsen, Geschwindigkeit bezogen auf V."""
    urspr: np.ndarray
    dx: float
    u: np.ndarray                     # (3, nx, ny, nz)
    cp: np.ndarray                    # (nx, ny, nz)
    fest: np.ndarray
    sdf: np.ndarray
    halb: bool
    alpha: float
    v: float
    ca: float = 0.0
    cw: float = 0.0
    zellen: int = 0
    dauer: float = 0.0
    schritte: int = 0
    aufz: Aufzeichnung = None
    zellen_je_tiefe: float = 0.0
    zustand: str = ""
    v_flug: float = 0.0               # Fluggeschwindigkeit [m/s]
    kraft: np.ndarray = None          # mittlere Luftkraft auf das Modell, flugzeugfest [N]

    @property
    def start(self):
        return self.aufz.start if self.aufz is not None else None


class Abbruch(Exception):
    pass


class Simulation:
    """Strömung um ein Flugzeug. ``v``: Fluggeschwindigkeit, zugleich Bezugsgeschwindigkeit aller Beiwerte."""
    hinten_offen, unten_offen = True, False
    ruhe = 1.0
    scheiben = None                # Propeller des Flugzeugs, falls im CAD markiert

    def __init__(self, e: Ergebnis, alpha: float, zellen: float = 3e6, ganz: bool | None = None, melde=None,
                 gleiten: float = GLEITEN, csm: float = CSM, v: float | None = None, zustand: str = ""):
        self.e, self.alpha, self.zustand = e, alpha, zustand
        self.melde = melde or (lambda *_: None)
        self._bezug(v)
        self.netz = self._netz()
        lo, hi = self._gebiet(ganz)
        if self.halb:
            lo[1] = 0.0
        self.dx = float((np.prod(hi - lo) / zellen) ** (1 / 3))
        self.n = np.maximum(np.ceil((hi - lo) / self.dx).astype(int) + 2, 16)
        self.urspr = lo - self.dx / 2                          # Mitte der Randzelle 0
        self.melde(0.02, "Modell in Zellen zerlegen")
        fest, sdf = voxel.rastern(self.netz, self.urspr, self.dx, self.n, mindestdicke=False)
        for a in range(3):                                      # Randschichten bleiben Luft
            s = [slice(None)] * 3
            for q in ((0, -1) if not (a == 1 and self.halb) else (-1,)):
                s[a] = q
                fest[tuple(s)] = False
        if self.halb:
            fest[:, 0], sdf[:, 0] = fest[:, 1], sdf[:, 1]
        self.fest, self.sdf = fest, sdf
        self.gleiten, self.csm = gleiten, csm
        self._rand_und_anfang()
        self._waende()
        if self.scheiben is not None:
            self.prop_zellen, kraft = self.scheiben.zellen(self.urspr, self.dx, self.n, self.fest, self.halb)
            self.prop_du = (self.scheiben.schub * U0**2 / (e.v.dichte * self.v**2) * kraft).astype(np.float32)
        self.t = 0

    # ------------------------------------------------------------------ je Flugobjekt verschieden
    def _bezug(self, v):
        self.v = self.v_flug = float(v or self.e.v_reise)
        self.re = self.v * self.e.c_ref / self.e.v.nue
        if self.e.f.rotoren:
            self.scheiben = Wirkscheiben(self.e, self.v, self.alpha)

    def _netz(self):
        return self.e.f.dreiecke

    def _gebiet(self, ganz):
        f, c = self.e.f, self.e.c_ref
        self.halb = (f.asymmetrie < 0.03 and (self.scheiben is None or self.scheiben.spiegelbar)) if ganz is None else not ganz
        lo, hi = self.netz.reshape(-1, 3).min(0), self.netz.reshape(-1, 3).max(0)
        if self.scheiben is not None:
            lo, hi = self.scheiben.grenzen(lo, hi)
        vorn, seite, hoch = 0.7 * c, 0.6 * c, 0.9 * c
        hinten = max(1.6 * c, 0.25 * f.laenge)
        lo = lo - [vorn, seite, hoch]
        return lo, hi + [hinten, seite, hoch + np.sin(np.radians(max(self.alpha, 0))) * 0.6 * hinten]

    def _fernfeld(self, p):
        """Ungestörte Strömung plus Fernwirkung des Modells an den Punkten p, bezogen auf v. Liefert (feld, u)."""
        e = self.e
        u = e.gitter.anstroemung(self.alpha)
        g, _, self.ae, *_ = e.gitter.loesen(u)
        q, st = [], []
        for k in e.f.koerper:
            if len(k.x) > 6:
                m = max(1, len(k.x) // 40)
                a = ndimage.gaussian_filter1d(np.pad(k.querschnitt, 6), 2.0)
                x = k.x[0] + (np.arange(len(a)) - 6) * (k.x[1] - k.x[0])
                d = np.diff(a)
                for i in range(0, len(d) - m, m):
                    s = d[i:i + m].sum()
                    if abs(s) > 1e-9:
                        xm = x[i] + m / 2 * (x[1] - x[0])
                        q.append((xm, np.interp(xm, k.x, k.y), np.interp(xm, k.x, k.z), k.querschnitt.max() / np.pi))
                        st.append(s)
        q = np.array(q).reshape(-1, 4)
        st = np.array(st, float)
        kern = max(1.5 * self.dx, 0.03 * e.c_ref)
        v = vlm.feld(p, e.gitter.a, e.gitter.b, g, kern**2, q, st)
        # an Rändern hinter dem Modell gelten Störungen von mehr als 40 % als Artefakt des dünnen Nachlaufs
        v = np.clip(v, -0.6, 0.6) + u
        if self.scheiben is None:
            return v
        sog, strahl = self.scheiben.fernfeld(p)
        self._ohne_strahl = v + sog
        return self._ohne_strahl + strahl

    def _aussenfeld(self, p, v):
        """Der Teil des Fernfelds, für den Bernoulli gilt (ohne Propellerstrahl)."""
        return v if self.scheiben is None else self._ohne_strahl

    # ------------------------------------------------------------------ Vorbereitung
    def _rand_und_anfang(self):
        n = self.n
        self.melde(0.05, "Fernfeld vorbereiten")
        s = 4
        gn = [int(np.ceil((m - 1) / s)) + 1 for m in n]
        achs = [self.urspr[a] + np.arange(gn[a]) * s * self.dx for a in range(3)]
        p = np.stack(np.meshgrid(*achs, indexing="ij"), -1).reshape(-1, 3)
        v = self._fernfeld(p)
        druck = (self.ruhe**2 - (self._aussenfeld(p, v) ** 2).sum(1)) * 1.5 * U0**2
        feld = _verfeinern(v.T.reshape(3, *gn).astype(np.float32), s, np.array(n)) * np.float32(U0)
        self.fern = np.empty((4, *n), np.float32)
        self.fern[0] = _verfeinern(druck.reshape(1, *gn).astype(np.float32), s, np.array(n))[0]
        self.fern[1:] = feld
        self.r_aus = self.fern[0, -1].copy()
        self.r_unten = self.fern[0, :, :, 0].copy() if self.unten_offen else None
        self.rand = dict(uxa=np.moveaxis(feld[:, 0], 0, -1).copy(), uxe=np.moveaxis(feld[:, -1], 0, -1).copy(),
                         uya=np.moveaxis(feld[:, :, 0], 0, -1).copy(), uye=np.moveaxis(feld[:, :, -1], 0, -1).copy(),
                         uza=np.moveaxis(feld[:, :, :, 0], 0, -1).copy(), uze=np.moveaxis(feld[:, :, :, -1], 0, -1).copy())
        feld[:, self.fest] = 0
        self.f = np.empty((19, *n), np.float32)
        lbm.anfang(self.f, feld)
        self.g = np.zeros_like(self.f)
        self.m = np.zeros((4, *n), np.float32)
        self.m[1:] = feld
        # Randzonen, in denen die Lösung an das Fernfeld herangeführt wird
        def zone(m, vorn=True, hinten=True, d=9, staerke=0.12):
            r = np.arange(m)
            a = np.zeros(m)
            if vorn:
                a = np.maximum(a, np.clip(1 - r / d, 0, 1) ** 2)
            if hinten:
                a = np.maximum(a, np.clip(1 - (m - 1 - r) / d, 0, 1) ** 2)
            return (staerke * a).astype(np.float32)
        self.sr_x, self.su_x = zone(n[0]), zone(n[0], hinten=not self.hinten_offen)      # an offenen Rändern nur der Druck
        self.sy, self.sz, self.su_z = zone(n[1], not self.halb), zone(n[2]), zone(n[2], vorn=not self.unten_offen)
        self.su_y = self.sy

    def _waende(self):
        self.melde(0.1, "Wände vorbereiten")
        self.kn, self.st, self.ri, self.qa, self.zw, self.nor, klar = lbm.wandverbindungen(
            self.netz, self.urspr, self.dx, self.fest, self.sdf, self.halb)
        self.wert = np.zeros(len(self.ri), np.float32)
        k = self.kn
        # Gleiten nur, wo die Wandrichtung eindeutig ist; in Spalten und Ecken haftet die Strömung
        self.gl = (self.gleiten * np.clip((klar - 0.45) / 0.35, 0, 1)).astype(np.float32)
        self._abriss_haftung(k)
        self.kraft = np.zeros((len(k), 3), np.float32)
        innen = self.fest & ~ndimage.binary_dilation(~self.fest, ndimage.generate_binary_structure(3, 3))
        self.innen = np.argwhere(innen)
        nue = U0 * (self.e.c_ref / self.dx) / max(self.re, 1e3)
        self.tau0 = np.float32(0.5 + 3 * nue)

    def _abriss_haftung(self, k):
        """Wo die Profilpolare auf der Oberseite eine Ablösung vorhersagt, haftet die Strömung an der Wand.

        Das Gleiten steht für eine dünne anliegende Grenzschicht. Hinter dem Ablösepunkt gilt das nicht mehr;
        mit Haftung bildet sich dort auch in der Simulation ein Totwasser.
        """
        x = self.urspr + k * self.dx
        for rolle in {s.rolle for s in self.e.streifen if not s.senkrecht}:
            for seite in (1, -1):
                idx = [i for i, s in enumerate(self.e.streifen) if s.rolle == rolle and s.seite == seite and not s.verdeckt]
                if not idx:
                    continue
                st = [self.e.streifen[i] for i in idx]
                abl = np.array([np.interp(self.ae[i], s.polare.alpha, s.polare.abloesung) for i, s in zip(idx, st)])
                if abl.min() > 0.9:
                    continue
                y = np.array([s.s for s in st])
                o = np.argsort(y)
                n, h = (np.array([getattr(s, a).mean(0) for s in st])[o] for a in ("nase", "ende"))
                wo = x[:, 1]
                x0, x1 = np.interp(wo, y[o], n[:, 0]), np.interp(wo, y[o], h[:, 0])
                zm = np.interp(wo, y[o], (n[:, 2] + h[:, 2]) / 2)
                tief = x1 - x0
                grenze = x0 + np.interp(wo, y[o], abl[o]) * tief
                m = (wo > y.min() - self.dx) & (wo < y.max() + 2 * self.dx) & (x[:, 0] > grenze) & \
                    (x[:, 0] < x1 + self.dx) & (np.abs(x[:, 2] - zm) < 0.2 * tief + 2 * self.dx) & (self.nor[:, 2] > 0.2)
                self.gl[m] = 0.0

    # --------------------------------------------------------------------- Rechnen
    def schritt(self, speichern=False):
        lbm.waende(self.f, self.kn, self.st, self.ri, self.qa, self.zw, self.nor, self.gl,
                   np.float32(1.9 * U0), self.wert, self.kraft)
        lbm.schritt(self.f, self.g, self.tau0, np.float32(self.csm), self.sr_x, self.su_x, self.sy, self.su_y, self.sz, self.su_z,
                    self.fern, self.m, speichern)
        self.f, self.g = self.g, self.f
        self._antrieb()
        self._raender()
        if self.t % 20 == 0 and len(self.innen):
            lbm.feste_ruhig(self.f, self.innen)
        self.t += 1

    def _raender(self):
        r = self.rand
        lbm.raender(self.f, r["uxa"], r["uxe"], r["uya"], r["uye"], r["uza"], r["uze"], self.r_aus, self.halb,
                    self.hinten_offen, self.r_unten)

    def _antrieb(self):
        """Impuls der Propeller."""
        if self.scheiben is not None:
            lbm.rotorkraft(self.f, self.prop_zellen, self.prop_du)

    def luftkraft(self) -> np.ndarray:
        """Augenblickliche Luftkraft auf das Modell in flugzeugfesten Achsen [N]."""
        k = self.kraft.sum(0).astype(float)
        if self.halb:
            k = k * [2, 0, 2]
        return k * self.e.v.dichte * (self.v / U0) ** 2 * self.dx**2

    @property
    def film_abstand(self) -> int:
        """Nur jede n-te Zelle aufzeichnen, damit die Animation in den Speicher passt."""
        for ab in (2, 3, 4, 5):
            if np.prod(self.n) / ab**3 < 3.6e5:
                return ab
        return 6

    def momentan(self) -> "Aufzeichnung":
        """Augenblickliches Feld für die Live-Anzeige."""
        ab = self.film_abstand
        u = self.m[1:, ::ab, ::ab, ::ab] / U0
        return Aufzeichnung(self.urspr.copy(), self.dx * ab, u[None].astype(np.float32),
                            self.fest[::ab, ::ab, ::ab].copy(), None, 1.0, self.halb, self.v, self.ruhe, self.alpha)

    @property
    def durchlauf(self) -> float:
        """Zeitschritte, die die Luft einmal durch das Rechengebiet braucht."""
        return self.n[0] / U0

    @property
    def zeitschritt(self) -> float:
        """Dauer eines Rechenschritts in wirklicher Zeit [s]."""
        return U0 * self.dx / self.v

    # ------------------------------------------------------------------ Gesamtablauf
    def laufen(self, bilder: int = 60, abbruch=None, live=None, punkte=None) -> Stroemungsfeld:
        """Einschwingen, dann mitteln und Bilder aufzeichnen. ``live(sim)`` wird gelegentlich aufgerufen.

        punkte: (Punkte, Normalen) des angezeigten Netzes; dort wird der Druck über die Zeit mitgeschrieben.
        """
        t0 = time.time()
        durchlauf = self.durchlauf
        n_ein, n_auf = int(0.75 * durchlauf), int(0.65 * durchlauf)
        abstand = max(1, n_auf // bilder)
        n_auf = abstand * bilder
        gesamt = n_ein + n_auf
        naechste, ab_hier = 0.0, None

        def meldung(i, text):
            nonlocal naechste, ab_hier
            jetzt = time.time()
            if i == 70:                          # erste Schritte enthalten das Übersetzen des Rechenkerns
                ab_hier = jetzt
            if jetzt >= naechste:
                naechste = jetzt + 0.4
                rest = (jetzt - ab_hier) / (i - 70) * (gesamt - i) if i > 150 else None
                self.melde(0.12 + 0.86 * i / gesamt, text + (f" – noch ca. {_dauer(rest)}" if rest else ""))
            if abbruch is not None and abbruch():
                raise Abbruch()

        for i in range(n_ein):
            zeigen = live is not None and i % 60 == 0
            self.schritt(zeigen)
            if zeigen:
                self._pruefen()
                live(self)
            elif i % 60 == 0:
                self._pruefen()
            meldung(i, "Strömung schwingt ein")
        # Aufzeichnung: jede zweite (bei großen Gittern dritte) Zelle
        ab = self.film_abstand
        kl = self.m[1, ::ab, ::ab, ::ab].shape
        film = np.empty((bilder, 3, *kl), np.float32)
        summe = np.zeros_like(self.m)
        kraft, kraft_bild = [], np.zeros((bilder, 3))
        druck = None
        if punkte is not None and len(punkte[0]):
            druck = np.zeros((bilder, len(punkte[0])), np.float16)
            q1, q2 = (np.ascontiguousarray(punkte[0] + s * self.dx * punkte[1], np.float64) for s in (1.1, 1.9))
        for b in range(bilder):
            for a in range(abstand):
                letzte = a == abstand - 1
                self.schritt(letzte)
                kraft.append(self.luftkraft())
                meldung(n_ein + b * abstand + a, "Strömung wird aufgezeichnet")
            self._pruefen()
            lbm.aufsummieren(summe, self.m)
            film[b] = self.m[1:, ::ab, ::ab, ::ab] / U0
            kraft_bild[b] = np.mean(kraft[-abstand:], 0)
            if druck is not None:
                a, c = (_druck_an(q, self.m[0], self.fest, self.urspr, self.dx, self.halb) for q in (q1, q2))
                druck[b] = (1.35 * a - 0.35 * c) / 3 / (0.5 * U0**2)
            if live is not None and b % 3 == 0:
                live(self)
        summe /= bilder
        u = summe[1:] / U0
        cp = summe[0] / 3 / (0.5 * U0**2)
        u[:, self.fest] = 0
        cp[self.fest] = 0
        if self.halb:
            u[:, :, 0], cp[:, 0] = u[:, :, 1] * np.array([1, -1, 1], np.float32)[:, None, None], cp[:, 1]
        for q in (u, *(cp[None],)):                       # äußerste Schicht wird nicht gerechnet
            q[:, 0], q[:, -1] = q[:, 1], q[:, -2]
            q[:, :, -1] = q[:, :, -2]
            if not self.halb:
                q[:, :, 0] = q[:, :, 1]
            q[:, :, :, 0], q[:, :, :, -1] = q[:, :, :, 1], q[:, :, :, -2]
        kraft = np.mean(kraft, 0)
        a = np.radians(self.alpha)
        s_ref = getattr(self.e, "s_ref", None)
        ca = cw = 0.0
        if s_ref:
            ca, cw = np.array([kraft[2] * np.cos(a) - kraft[0] * np.sin(a), kraft[0] * np.cos(a) + kraft[2] * np.sin(a)]) / \
                (0.5 * self.e.v.dichte * self.v**2 * s_ref)
        fest = self.fest[::ab, ::ab, ::ab]
        nah = (np.abs(self.sdf) < 2.4)[::ab, ::ab, ::ab].copy()
        auf = Aufzeichnung(self.urspr.copy(), self.dx * ab, film, fest.copy(), nah, abstand * self.zeitschritt, self.halb,
                           self.v, self.ruhe, self.alpha, druck, kraft_bild)
        return Stroemungsfeld(self.urspr.copy(), self.dx, u, cp, self.fest, self.sdf, self.halb, self.alpha,
                              self.v, float(ca), float(cw), int(np.prod(self.n)), time.time() - t0, gesamt, auf,
                              self.e.c_ref / self.dx, self.zustand, self.v_flug, kraft)

    def _pruefen(self):
        m = float(np.abs(self.m[1:]).max())
        if not np.isfinite(m) or m > 0.45:
            raise FloatingPointError("Simulation instabil")


def _dauer(s: float) -> str:
    return f"{int(s)} s" if s < 90 else f"{s / 60:.0f} min"


def simuliere(e, zustand, zellen: float, ganz=None, melde=None, abbruch=None, live=None,
              bilder: int = 60, punkte=None) -> Stroemungsfeld:
    """Rechnet die Strömung; bei Instabilität wird mit mehr Dämpfung neu gestartet.

    zustand: „Reiseflug“, „Höchstgeschwindigkeit“, „Schwebeflug“, „Start“ (Quadrocopter) oder ein Anstellwinkel in Grad (Flugzeug, Reisetempo).
    """
    fehler = None
    for csm in (CSM, 0.17, 0.25):
        try:
            if e.typ == "drohne" and zustand == START and e.start is not None:
                from .startstroemung import StartSimulation
                sim = StartSimulation(e, zellen, ganz, melde, csm)
            elif e.typ == "drohne":
                from .rotorstroemung import DrohnenSimulation
                sim = DrohnenSimulation(e, zustand, zellen, ganz, melde, csm)
            else:
                schnell = zustand == VMAX and e.v_max > 0
                alpha = e.alpha_vmax if schnell else e.alpha_reise if isinstance(zustand, str) else float(zustand)
                sim = Simulation(e, alpha, zellen, ganz, melde, csm=csm, v=e.v_max if schnell else None,
                                 zustand=zustand if isinstance(zustand, str) else "eigener Anstellwinkel")
            return sim.laufen(bilder, abbruch, live, punkte)
        except FloatingPointError as x:
            fehler = x
            if melde:
                melde(0.1, "Neustart mit stärkerer Dämpfung")
    raise fehler
