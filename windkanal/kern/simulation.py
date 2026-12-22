"""Ablauf der räumlichen Simulation: Gitter, Randströmung, Zeitschritte, Aufzeichnung, Auswertung."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy import ndimage

from . import lbm, vlm, voxel
from .aero import Ergebnis

QUALITAET = {"Schnell": 1.0e6, "Normal": 3.0e6, "Fein": 8.0e6, "Sehr fein": 20.0e6}
U0 = 0.075            # Anströmung in Gittereinheiten
CSM = 0.11            # Smagorinsky-Konstante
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


class Abbruch(Exception):
    pass


class Simulation:
    def __init__(self, e: Ergebnis, alpha: float, zellen: float = 3e6, ganz: bool | None = None, melde=None,
                 gleiten: float = GLEITEN, csm: float = CSM):
        self.e, self.alpha = e, alpha
        self.melde = melde or (lambda *_: None)
        f = e.f
        self.halb = (f.asymmetrie < 0.03) if ganz is None else not ganz
        c = e.c_ref
        lo, hi = f.dreiecke.reshape(-1, 3).min(0), f.dreiecke.reshape(-1, 3).max(0)
        vorn, seite, hoch = 0.7 * c, 0.6 * c, 0.9 * c
        hinten = max(1.6 * c, 0.25 * f.laenge)
        lo = lo - [vorn, seite, hoch]
        hi = hi + [hinten, seite, hoch + np.sin(np.radians(max(alpha, 0))) * 0.6 * hinten]
        if self.halb:
            lo[1] = 0.0
        self.dx = float((np.prod(hi - lo) / zellen) ** (1 / 3))
        self.n = np.maximum(np.ceil((hi - lo) / self.dx).astype(int) + 2, 16)
        self.urspr = lo - self.dx / 2                          # Mitte der Randzelle 0
        self.melde(0.02, "Modell in Zellen zerlegen")
        fest, sdf = voxel.rastern(f.dreiecke, self.urspr, self.dx, self.n, mindestdicke=False)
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
        self.t = 0
        self.kraefte = []

    # ------------------------------------------------------------------ Vorbereitung
    def _rand_und_anfang(self):
        e, n = self.e, self.n
        self.melde(0.05, "Fernfeld aus dem Wirbelgitter")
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
        s = 4
        gn = [int(np.ceil((m - 1) / s)) + 1 for m in n]
        achs = [self.urspr[a] + np.arange(gn[a]) * s * self.dx for a in range(3)]
        p = np.stack(np.meshgrid(*achs, indexing="ij"), -1).reshape(-1, 3)
        kern = max(1.5 * self.dx, 0.03 * e.c_ref)
        v = vlm.feld(p, e.gitter.a, e.gitter.b, g, kern**2, q, st)
        # an Rändern hinter dem Modell gelten Störungen von mehr als 40 % als Artefakt des dünnen Nachlaufs
        v = np.clip(v, -0.6, 0.6)
        v = (v + u).T.reshape(3, *gn).astype(np.float32)
        feld = _verfeinern(v, s, np.array(n)) * np.float32(U0)
        self.anstr = u
        self.r_aus = ((U0**2 - (feld[:, -1] ** 2).sum(0)) * 1.5).astype(np.float32)
        self.rand = dict(uxa=np.moveaxis(feld[:, 0], 0, -1).copy(), uxe=np.moveaxis(feld[:, -1], 0, -1).copy(),
                         uya=np.moveaxis(feld[:, :, 0], 0, -1).copy(), uye=np.moveaxis(feld[:, :, -1], 0, -1).copy(),
                         uza=np.moveaxis(feld[:, :, :, 0], 0, -1).copy(), uze=np.moveaxis(feld[:, :, :, -1], 0, -1).copy())
        self.fern = np.empty((4, *n), np.float32)
        self.fern[0] = (U0**2 - (feld**2).sum(0)) * 1.5
        self.fern[1:] = feld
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
        self.sr_x, self.su_x = zone(n[0]), zone(n[0], hinten=False)      # hinten nur der Druck
        self.sy, self.sz = zone(n[1], not self.halb), zone(n[2])

    def _waende(self):
        self.melde(0.1, "Wände vorbereiten")
        self.kn, self.st, self.ri, self.qa, self.zw, self.nor, klar = lbm.wandverbindungen(
            self.e.f.dreiecke, self.urspr, self.dx, self.fest, self.sdf, self.halb)
        self.wert = np.zeros(len(self.ri), np.float32)
        k = self.kn
        # Gleiten nur, wo die Wandrichtung eindeutig ist; in Spalten und Ecken haftet die Strömung
        self.gl = (self.gleiten * np.clip((klar - 0.45) / 0.35, 0, 1)).astype(np.float32)
        self._abriss_haftung(k)
        self.kraft = np.zeros((len(k), 3), np.float32)
        innen = self.fest & ~ndimage.binary_dilation(~self.fest, ndimage.generate_binary_structure(3, 3))
        self.innen = np.argwhere(innen)
        nue = U0 * (self.e.c_ref / self.dx) / max(self.e.re_reise, 1e3)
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
        lbm.schritt(self.f, self.g, self.tau0, np.float32(self.csm), self.sr_x, self.su_x, self.sy, self.sz,
                    self.fern, self.m, speichern)
        self.f, self.g = self.g, self.f
        r = self.rand
        lbm.raender(self.f, r["uxa"], r["uxe"], r["uya"], r["uye"], r["uza"], r["uze"], self.r_aus, self.halb)
        if self.t % 20 == 0 and len(self.innen):
            lbm.feste_ruhig(self.f, self.innen)
        self.t += 1

    def beiwerte(self):
        F = self.kraft.sum(0) * (2 if self.halb else 1) / (0.5 * U0**2 * self.e.s_ref / self.dx**2)
        a = np.radians(self.alpha)
        return float(F[2] * np.cos(a) - F[0] * np.sin(a)), float(F[0] * np.cos(a) + F[2] * np.sin(a))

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
                            self.fest[::ab, ::ab, ::ab].copy(), None, 1.0, self.halb)

    @property
    def zeitschritt(self) -> float:
        """Dauer eines Rechenschritts in wirklicher Zeit [s]."""
        return U0 * self.dx / self.e.v_reise

    # ------------------------------------------------------------------ Gesamtablauf
    def laufen(self, bilder: int = 60, abbruch=None, live=None) -> Stroemungsfeld:
        """Einschwingen, dann mitteln und Bilder aufzeichnen. ``live(sim)`` wird gelegentlich aufgerufen."""
        t0 = time.time()
        durchlauf = self.n[0] / U0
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
        beiw = []
        for b in range(bilder):
            for a in range(abstand):
                letzte = a == abstand - 1
                self.schritt(letzte)
                beiw.append(self.beiwerte())
                meldung(n_ein + b * abstand + a, "Strömung wird aufgezeichnet")
            self._pruefen()
            lbm.aufsummieren(summe, self.m)
            film[b] = self.m[1:, ::ab, ::ab, ::ab] / U0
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
        ca, cw = np.mean(beiw, 0)
        fest = self.fest[::ab, ::ab, ::ab]
        nah = (np.abs(self.sdf) < 2.4)[::ab, ::ab, ::ab].copy()
        auf = Aufzeichnung(self.urspr.copy(), self.dx * ab, film, fest.copy(), nah, abstand * self.zeitschritt, self.halb)
        return Stroemungsfeld(self.urspr.copy(), self.dx, u, cp, self.fest, self.sdf, self.halb, self.alpha,
                              self.e.v_reise, float(ca), float(cw), int(np.prod(self.n)), time.time() - t0, gesamt, auf,
                              self.e.c_ref / self.dx)

    def _pruefen(self):
        m = float(np.abs(self.m[1:]).max())
        if not np.isfinite(m) or m > 0.45:
            raise FloatingPointError("Simulation instabil")


def _dauer(s: float) -> str:
    return f"{int(s)} s" if s < 90 else f"{s / 60:.0f} min"


def simuliere(e: Ergebnis, alpha: float, zellen: float, ganz=None, melde=None, abbruch=None, live=None,
              bilder: int = 60) -> Stroemungsfeld:
    """Rechnet die Strömung; bei Instabilität wird mit mehr Dämpfung neu gestartet."""
    fehler = None
    for csm in (CSM, 0.17, 0.25):
        try:
            return Simulation(e, alpha, zellen, ganz, melde, csm=csm).laufen(bilder, abbruch, live)
        except FloatingPointError as x:
            fehler = x
            if melde:
                melde(0.1, "Neustart mit stärkerer Dämpfung")
    raise fehler
