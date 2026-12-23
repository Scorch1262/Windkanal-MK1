"""Räumliche Simulation des ganzen Quadrocopter-Starts: vom Boden abheben, nach vorn nicken, schnell vorwärts fliegen.

Das Gitter bleibt am Quadrocopter. Anströmung, Schub, Neigung und der Abstand zum Boden folgen der gerechneten Flugbahn.
Die Bahn dauert Sekunden, die Luft durchquert das Gitter in Hundertstelsekunden. Die Bahn wird deshalb gerafft abgefahren:
Jeder Abschnitt dauert in der Rechnung nur so lange, bis sich die Strömung auf den neuen Flugzustand eingestellt hat.
"""
from __future__ import annotations

import time

import numpy as np

from . import lbm
from .rotorstroemung import GLEITEN, DrohnenSimulation
from .simulation import (CSM, START, U0, Abbruch, Aufzeichnung, Simulation, Startfilm, Stroemungsfeld, _dauer, _druck_an, _verfeinern)

BILDER = 120
DURCHLAEUFE = 4.0             # so oft durchquert die Luft das Gitter während des ganzen Starts
ZONE = 9                      # Zellen der Randzone


class StartSimulation(DrohnenSimulation):
    def __init__(self, e, zellen=3e6, ganz=None, melde=None, csm=CSM, gleiten=GLEITEN):
        self.bahn = b = e.start
        k = int(np.searchsorted(b.t, b.t_ende + 1e-6))
        self.bahn_t = b.t[:k + 1]
        ls = e.schraube()
        # Verläufe auf 400 Stützstellen
        t = np.linspace(0, self.bahn_t[-1], 400)
        g = {n: np.interp(t, b.t, getattr(b, n)) for n in ("h", "x", "vx", "vz", "neigung", "schub", "bodeneffekt")}
        kraft = g["schub"] * g["bodeneffekt"]
        th = np.radians(g["neigung"])
        v = np.hypot(g["vx"], g["vz"])
        ax = g["vx"] * np.sin(th) + g["vz"] * np.cos(th)
        w = np.array([float(ls.induziert(max(s, 1e-6) / 4, a, max(c, 0))) for s, a, c in zip(kraft, v, ax)])
        n = np.array([float(ls.drehzahl(max(s, 1e-3) / 4, max(c, 0))) for s, c in zip(kraft, ax)])
        dr = np.array([float(ls.leistung(max(s, 1e-3) / 4, a, max(c, 0))) for s, a, c in zip(kraft, v, ax)]) / \
            np.maximum(np.maximum(kraft, 1e-3) / 4 * 2 * np.pi * np.maximum(n, 1.0), 1e-9)
        self.w_schweb = float(ls.induziert(e.v.masse * 9.80665 / 4, 0.0, 0.0))
        bezug = np.maximum(v, 2 * np.maximum(w, 0.6 * self.w_schweb))
        # gleitend mitteln, damit die Umrechnung zwischen Rechnung und Wirklichkeit ohne Knick verläuft
        kern = np.hanning(25)
        bezug = np.convolve(np.pad(bezug, 12, mode="edge"), kern / kern.sum(), "valid")
        bezug = np.maximum(bezug, np.maximum(v, 1.6 * w))
        self.tab = dict(t=t, h=g["h"], x=g["x"], vx=g["vx"], vz=g["vz"], th=th, kraft=kraft, w=w, drall=dr, bezug=bezug, n=n)
        self.v_anzeige = float(max(v.max(), 2 * w.max()))
        # Rechenzeit verteilen: halb nach Flugzeit, halb nach Änderung des Flugzustands
        rate = lambda q: np.abs(np.gradient(q)) / max(np.abs(np.gradient(q)).sum(), 1e-9)                       # noqa: E731
        boden = np.exp(-g["h"] / (1.5 * e.c_ref))
        d = 0.34 / len(t) + 0.18 * rate(v) + 0.20 * rate(th) + 0.08 * rate(kraft) + 0.20 * boden / boden.sum()
        d = np.convolve(np.pad(d, 12, mode="edge"), kern / kern.sum(), "valid")
        self.tab["s"] = np.concatenate([[0], np.cumsum(d[1:])]) / d[1:].sum()
        self.neig = float(th[-1])
        Simulation.__init__(self, e, 0.0, zellen, ganz, melde, gleiten, csm, 0.0, START)
        self.zellen, self._ds, self._dm = self._scheiben_je_newton()
        self._zustand(0.0)

    # ------------------------------------------------------------------ Flugzustand
    def _wert(self, name, s):
        return float(np.interp(s, self.tab["s"], self.tab[name]))

    def _zustand(self, s):
        """Stellt Anströmung, Schub, Boden und Ränder auf die Stelle s (0..1) der Bahn ein."""
        e = self.e
        v_alt, wind_alt = self.v, self.wind
        q = {n: self._wert(n, s) for n in ("h", "vx", "vz", "th", "kraft", "w", "drall", "bezug")}
        self.neig, self.schub = q["th"], q["kraft"]
        self.v = q["bezug"]
        self.v_flug = float(np.hypot(q["vx"], q["vz"]))
        c, si = np.cos(q["th"]), np.sin(q["th"])
        self.wind = np.array([q["vx"] * c - q["vz"] * si, 0.0, -q["vx"] * si - q["vz"] * c]) / self.v
        lbm.umrechnen(self.f, np.float32(v_alt / self.v), (U0 * wind_alt).astype(np.float32), (U0 * self.wind).astype(np.float32))
        self.ruhe = self.v_flug / self.v
        self.re = max(self.v * e.c_ref / e.v.nue, 1e3)
        self.tau0 = np.float32(0.5 + 3 * U0 * (e.c_ref / self.dx) / self.re)
        je = q["kraft"] * U0**2 / (e.v.dichte * self.v**2)
        self.du = (je * (self._ds + q["drall"] * self._dm)).astype(np.float32)
        # Boden
        z = (self.boden_z - q["h"] - self.urspr[2]) / self.dx
        self.kb = int(np.floor(z))
        self.u_boden = (U0 * self.wind).astype(np.float32)                     # der Boden läuft mit der ungestörten Luft mit
        # Seiten: solange der Boden im Gitter liegt offen (der Strahl fließt nach außen ab), danach Zuströmung
        zu = float(np.clip(-z / (0.25 * self.e.c_ref / self.dx) - 0.3, 0, 1))
        self.offen = zu < 0.5
        self.su_x, self.su_y = (self._sux * np.float32(zu)), (self._suy * np.float32(zu))
        lbm.fernfeld_start(self.fern, self._sog, self._quelle, self.wind, np.float32(q["w"] / self.v), np.float32(self._cwa(q) * self.ruhe),
                           np.float32(U0), ZONE + 1)

    def _cwa(self, q):
        """Widerstandsfläche des Rahmens [m²] beim augenblicklichen Anströmwinkel."""
        from .drohne import schraeg
        fx, fz = schraeg(np.arctan2(abs(self.wind[2]), abs(self.wind[0]))) if self.ruhe > 1e-6 else (0.0, 1.0)
        a = self.e.f.cwa
        return float(np.hypot(fx * a[0], fz * a[2]))

    # ------------------------------------------------------------------ Aufbau
    def _bezug(self, v):
        self.v, self.v_flug = 2 * self.w_schweb, 0.0
        self.w_ind = self.w_schweb
        self.ruhe, self.re = 0.0, self.v * self.e.c_ref / self.e.v.nue
        self.last = self.e.motorlast * 4
        self.wind = np.zeros(3)
        self.boden_z = float(self.e.f.rahmen[:, :, 2].min())

    def _gebiet(self, ganz):
        lo, hi = super()._gebiet(ganz)
        d = self.e.c_ref
        p = self.netz.reshape(-1, 3)
        x = max(p[:, 0].max(), max(r.mitte[0] + r.radius for r in self.e.f.rotoren))
        hi[0] = x + 1.7 * d
        lo[2] = p[:, 2].min() - 1.6 * d
        return lo, hi

    def _rand_und_anfang(self):
        n = self.n
        self.melde(0.05, "Fernfeld vorbereiten")
        s = 4
        gn = [int(np.ceil((m - 1) / s)) + 1 for m in n]
        achs = [self.urspr[a] + np.arange(gn[a]) * s * self.dx for a in range(3)]
        p = np.stack(np.meshgrid(*achs, indexing="ij"), -1).reshape(-1, 3)
        voll = lambda v: _verfeinern(v.T.reshape(3, *gn).astype(np.float32), s, np.array(n))                   # noqa: E731
        self.v, self.ruhe = 2 * self.w_ind, 0.0
        self._sog = voll(self._senken(p) / (self.w_ind / self.v))
        th = self.tab["th"][-1]                                                 # Lage des Totwassers wie im Schnellflug
        self.wind, self.ruhe = np.array([np.cos(th), 0.0, -np.sin(th)]), 1.0
        self._einheit = True
        self._quelle = voll(self._nachlaufquelle(p))
        self.wind, self.ruhe = np.zeros(3), 0.0
        self.fern = np.zeros((4, *n), np.float32)
        self.f = np.zeros((19, *n), np.float32)
        lbm.anfang(self.f, np.zeros((3, *n), np.float32))
        self.g = self.f.copy()
        self.m = np.zeros((4, *n), np.float32)

        def zone(m, vorn=True, hinten=True, staerke=0.12):
            r = np.arange(m)
            a = np.zeros(m)
            if vorn:
                a = np.maximum(a, np.clip(1 - r / ZONE, 0, 1) ** 2)
            if hinten:
                a = np.maximum(a, np.clip(1 - (m - 1 - r) / ZONE, 0, 1) ** 2)
            return (staerke * a).astype(np.float32)
        self.sr_x, self._sux = zone(n[0]), zone(n[0], hinten=False)
        self.sy = self._suy = zone(n[1], not self.halb)
        self.sz, self.su_z = zone(n[2]), zone(n[2], vorn=False)

    def _widerstandsflaeche(self) -> float:
        return 1.0                                                              # Einheitsquelle, _zustand skaliert

    # ------------------------------------------------------------------ Rechnen
    def _raender(self):
        lbm.raender_start(self.f, self.fern, self.halb, self.offen)
        if self.kb >= 1:
            lbm.boden(self.f, min(self.kb, self.n[2] - 3), self.u_boden)

    @property
    def film_abstand(self) -> int:
        for ab in (2, 3, 4, 5, 6):
            if np.prod(self.n) / ab**3 < 2.3e5:
                return ab
        return 7

    def momentan(self):
        a = super().momentan()
        a.bilder *= self.v / self.v_anzeige
        a.v, a.alpha, a.ruhe = self.v_anzeige, -float(np.degrees(self.neig)), self.v_flug / self.v_anzeige
        a.start = self._startfilm([self.s_jetzt], [self.v], [0.0])
        return a

    def _startfilm(self, s, bezug, luftweg):
        w = lambda n: np.interp(s, self.tab["s"], self.tab[n])                                                 # noqa: E731
        t = w("t")
        b = self.bahn
        return Startfilm(t, w("h"), w("x"), w("vx"), w("vz"), np.degrees(w("th")), w("kraft"),
                         b.phase[np.clip(np.searchsorted(b.t, t), 0, len(b.t) - 1)], np.array(bezug) / self.v_anzeige,
                         np.array(luftweg), self.boden_z)

    def laufen(self, bilder=BILDER, abbruch=None, live=None, punkte=None) -> Stroemungsfeld:
        t0 = time.time()
        kurz = min(bilder / 40, 1.0)                                            # weniger Bilder nur für Selbsttest und Prüfungen
        bilder = BILDER if kurz == 1 else bilder
        abstand = max(8, int(kurz * DURCHLAEUFE * max(self.n[0], 1.2 * self.n[2]) / U0 / bilder))
        gesamt = abstand * bilder
        ab = self.film_abstand
        film = np.empty((bilder, 3, *self.m[1, ::ab, ::ab, ::ab].shape), np.float32)
        kraft_bild, druck = np.zeros((bilder, 3)), None
        if punkte is not None and len(punkte[0]):
            druck = np.zeros((bilder, len(punkte[0])), np.float16)
            q1, q2 = (np.ascontiguousarray(punkte[0] + s * self.dx * punkte[1], np.float64) for s in (1.1, 1.9))
        stelle, bezug, luftweg = [], [], []
        summe, n_summe = np.zeros_like(self.m), 0
        naechste, ab_hier = 0.0, None
        for b in range(bilder):
            kraft = []
            for a in range(abstand):
                i = b * abstand + a
                if i % 10 == 0:
                    self.s_jetzt = i / gesamt
                    self._zustand(self.s_jetzt)
                self.schritt(a == abstand - 1)
                kraft.append(self.luftkraft())
                jetzt = time.time()
                if i == 70:
                    ab_hier = jetzt
                if jetzt >= naechste:
                    naechste = jetzt + 0.4
                    rest = (jetzt - ab_hier) / (i - 70) * (gesamt - i) if i > 150 else None
                    self.melde(0.12 + 0.86 * i / gesamt, f"Start wird gerechnet, {self._wert('t', self.s_jetzt):.1f} s nach dem Einschalten".replace(".", ",")
                               + (f" – noch ca. {_dauer(rest)}" if rest else ""))
                if abbruch is not None and abbruch():
                    raise Abbruch()
            self._pruefen()
            f = self.v / self.v_anzeige
            film[b] = self.m[1:, ::ab, ::ab, ::ab] * (f / U0)
            if self.kb >= 1:                                                    # unter dem Boden ist nichts zu sehen
                unten = np.arange(film.shape[4]) * ab <= self.kb
                film[b][..., unten] = 0
            kraft_bild[b] = np.mean(kraft, 0)
            if druck is not None:
                a, c = (_druck_an(q, self.m[0], self.fest, self.urspr, self.dx, self.halb) for q in (q1, q2))
                druck[b] = (1.35 * a - 0.35 * c) / 3 / (0.5 * U0**2) * f**2
            stelle.append(self.s_jetzt)
            bezug.append(self.v)
            luftweg.append(U0 * abstand * self.dx * self.v_anzeige / self.v)
            if b >= 0.85 * bilder:
                lbm.aufsummieren(summe, self.m)
                n_summe += 1
            if live is not None and b % 2 == 0:
                live(self)
        summe /= n_summe
        u, cp = summe[1:] / U0, summe[0] / 3 / (0.5 * U0**2)
        u[:, self.fest] = 0
        cp[self.fest] = 0
        if self.halb:
            u[:, :, 0], cp[:, 0] = u[:, :, 1] * np.array([1, -1, 1], np.float32)[:, None, None], cp[:, 1]
        for q in (u, cp[None]):
            q[:, 0], q[:, -1] = q[:, 1], q[:, -2]
            q[:, :, -1] = q[:, :, -2]
            if not self.halb:
                q[:, :, 0] = q[:, :, 1]
            q[:, :, :, 0], q[:, :, :, -1] = q[:, :, :, 1], q[:, :, :, -2]
        alpha = -float(np.degrees(self.neig))
        nah = (np.abs(self.sdf) < 2.4)[::ab, ::ab, ::ab].copy()
        auf = Aufzeichnung(self.urspr.copy(), self.dx * ab, film, self.fest[::ab, ::ab, ::ab].copy(), nah, abstand * self.zeitschritt, self.halb,
                           self.v_anzeige, self.v_flug / self.v_anzeige, alpha, druck, kraft_bild, self._startfilm(stelle, bezug, luftweg))
        return Stroemungsfeld(self.urspr.copy(), self.dx, u, cp, self.fest, self.sdf, self.halb, alpha, self.v, 0.0, 0.0, int(np.prod(self.n)),
                              time.time() - t0, gesamt, auf, self.e.c_ref / self.dx, START, self.v_flug, kraft_bild[-1])
