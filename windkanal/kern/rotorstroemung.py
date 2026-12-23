"""Räumliche Simulation des Quadrocopters: Rahmen als Wand, Propeller als Wirkscheiben mit Schub und Drall."""
from __future__ import annotations

import numpy as np

from . import lbm
from .simulation import CSM, REISE, SCHWEBEN, START, U0, VMAX, Simulation

GLEITEN = 0.0          # stumpfe Rahmenteile bei kleiner Reynoldszahl: Haften trifft Würfel, Platte und Kugel am besten


class DrohnenSimulation(Simulation):
    unten_offen = True
    einzelteile = 5                # vier Arme und der Rumpf haben je ein eigenes Totwasser

    def __init__(self, e, zustand=VMAX, zellen=3e6, ganz=None, melde=None, csm=CSM, gleiten=GLEITEN):
        if zustand == START or zustand == VMAX and e.v_max <= 0:          # ohne genug Schub gibt es keinen Start
            zustand = SCHWEBEN
        v = {VMAX: e.v_max, REISE: e.v_reise}.get(zustand, 0.0)
        self.neig = np.radians(np.interp(v, e.v_reihe, e.neigung)) if v else 0.0
        self.schub = float(np.interp(v, e.v_reihe, e.schub)) if v else e.v.masse * 9.80665 / max(1 - e.verlust, 0.3)
        self.schub = min(self.schub, e.schub_max)
        super().__init__(e, -float(np.degrees(self.neig)), zellen, ganz, melde, gleiten, csm, v, zustand)
        self._scheiben()

    # ------------------------------------------------------------------ Bezug und Gebiet
    def _bezug(self, v):
        e = self.e
        ls = e.schraube()
        self.v_flug = float(v)
        v_ax = v * np.sin(self.neig)
        t = self.schub / 4
        self.w_ind = ls.induziert(t, v, v_ax)
        self.drehzahl = float(ls.drehzahl(t, v_ax))
        self.drall = ls.leistung(t, v, v_ax) / max(t * 2 * np.pi * self.drehzahl, 1e-9)       # Moment je Schub [m]
        self.v = max(self.v_flug, 2 * self.w_ind)
        self.ruhe = self.v_flug / self.v
        self.hinten_offen = self.v_flug > 0.8 * self.w_ind
        self.re = self.v * e.c_ref / e.v.nue
        self.wind = np.array([np.cos(self.neig), 0.0, -np.sin(self.neig)]) * self.ruhe
        self.last = e.motorlast * 4

    def _netz(self):
        return self.e.f.rahmen

    def _gebiet(self, ganz):
        f, d = self.e.f, self.e.c_ref
        seiten = {(round(float(r.mitte[0]) / d * 20), round(abs(float(r.mitte[1])) / d * 20)) for r in f.rotoren}
        gleich = len(seiten) == 2 and min(abs(r.mitte[1]) for r in f.rotoren) > 0.5 * d
        self.halb = bool(f.asymmetrie < 0.03 and gleich and abs(self.e.sp[1]) < 0.02 * f.achsabstand) if ganz is None else not ganz
        p = self.netz.reshape(-1, 3)
        lo, hi = p.min(0), p.max(0)
        for r in f.rotoren:
            lo = np.minimum(lo, r.mitte - [r.radius, r.radius, 0])
            hi = np.maximum(hi, r.mitte + [r.radius, r.radius, 0])
        s = self.wind - np.array([0, 0, 2 * self.w_ind / self.v])         # Richtung des Abstroms
        s = s / np.linalg.norm(s)
        lo = lo - np.array([0.75, 0.65, 0.5 + 1.5 * max(-s[2], 0)]) * d
        hi = hi + np.array([0.5 + 1.6 * max(s[0], 0), 0.65, 0.75]) * d
        return lo, hi

    def _abriss_haftung(self, k):
        """Beim Rahmen gibt es keine Profilpolare; die Haftung ist überall gleich."""

    @property
    def durchlauf(self) -> float:
        return max(self.n[0] / max(self.ruhe, 0.75), 1.5 * self.n[2]) / U0

    # ------------------------------------------------------------------ Fernfeld
    def _senken(self, p):
        """Zuströmung zu den Propellern: jede Scheibe saugt wie eine flächige Senke."""
        v = np.zeros_like(p)
        w = self.w_ind / self.v
        for r, a in zip(self.e.f.rotoren, self.last):
            for x, n, g in ((0.3, 6, 0.25), (0.62, 10, 0.35), (0.88, 14, 0.40)):
                for t in (np.arange(n) + 0.5) / n * 2 * np.pi:
                    d = p - (r.mitte + r.radius * x * np.array([np.cos(t), np.sin(t), 0]))
                    q = 1.1 * w * a * np.pi * r.radius**2 * g / n
                    v -= q / (4 * np.pi) * d / ((d**2).sum(1) + (0.3 * r.radius) ** 2)[:, None] ** 1.5
        return v

    def _nachlaufquelle(self, p):
        """Verdrängung durch Rahmen und Totwasser. Ohne sie staut das enge Rechengebiet die Luft und der Widerstand wird zu groß.

        Das Totwasser verdrängt nahe am Körper etwa das 1,35-Fache der Widerstandsfläche; weiter hinten schließt es
        sich, übrig bleibt der Nachlauf mit der Quellstärke W/(rho v).
        """
        v = np.zeros_like(p)
        if self.ruhe <= 0:
            return v
        t = self.netz
        fl = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        orte = t[np.random.default_rng(0).choice(len(t), 60, p=fl / fl.sum())].mean(1)
        a = self._widerstandsflaeche()
        lang = 2.0 * np.sqrt(a / self.einzelteile) * self.wind / self.ruhe
        kern = (0.12 * np.ptp(t.reshape(-1, 3), axis=0).max()) ** 2
        for o in orte:
            for q, d in ((1.35, p - o), (-0.85, p - o - lang)):
                v += q * a * self.ruhe / len(orte) / (4 * np.pi) * d / ((d**2).sum(1) + kern)[:, None] ** 1.5
        return v

    def _widerstandsflaeche(self) -> float:
        e = self.e
        w = sum(np.interp(self.v_flug, e.v_reihe, e.anteile[:, i]) for i in (0, 1))
        return float(w / (0.5 * e.v.dichte * self.v_flug**2))

    def _fernfeld(self, p):
        self._aussen = self._senken(p) + self._nachlaufquelle(p) + self.wind
        v = self._aussen.copy()
        w = self.w_ind / self.v
        s = self.wind - np.array([0, 0, 2 * w])
        for r, a in zip(self.e.f.rotoren, self.last):                     # eingeschnürter Propellerstrahl
            tief = r.mitte[2] - p[:, 2]
            m = tief > 0
            t = tief[m] / max(-s[2], 0.05)
            ab = np.hypot(p[m, 0] - r.mitte[0] - s[0] * t, p[m, 1] - r.mitte[1])
            rad = r.radius * (0.74 + 0.26 * np.exp(-2.5 * tief[m] / r.radius))
            innen = 0.5 * (1 - np.tanh((ab - rad) / (0.10 * r.radius)))
            v[m, 2] -= 2 * w * np.sqrt(max(a, 0)) * (1 - 0.5 * np.exp(-2.5 * tief[m] / r.radius)) * innen
        return v

    def _aussenfeld(self, p, v):
        return self._aussen

    # ------------------------------------------------------------------ Wirkscheiben
    def _scheiben(self):
        """Zellen der Propellerebenen mit dem Impuls je Zeitschritt (Gittereinheiten)."""
        self.zellen, druck, um = self._scheiben_je_newton()
        je_druck = U0**2 / (self.e.v.dichte * self.v**2)                  # Pa -> Gittereinheiten
        self.du = (self.schub * je_druck * (druck + self.drall * um)).astype(np.float32)

    def _scheiben_je_newton(self):
        """Zellen und Impuls für 1 N Gesamtschub: (Zellen, Schubanteil, Drallanteil je Meter Moment/Schub)."""
        e, dx = self.e, self.dx
        zellen, ds, dm = [], [], []
        for r, a in zip(e.f.rotoren, self.last):
            if self.halb and r.mitte[1] < 0:
                continue
            g = (r.mitte - self.urspr) / dx
            nr = int(np.ceil(r.radius / dx)) + 1
            i0, j0, k0 = int(round(g[0])), int(round(g[1])), int(round(g[2]))
            i, j, k = np.meshgrid(np.arange(i0 - nr, i0 + nr + 1), np.arange(j0 - nr, j0 + nr + 1), np.arange(k0 - 2, k0 + 3), indexing="ij")
            x, y = (i - g[0]) * dx, (j - g[1]) * dx
            rad = np.hypot(x, y)
            nabe = min(max(r.motor / r.radius, 0.12), 0.35)
            q = np.clip((rad / r.radius - nabe) / (1 - nabe), 0, 1)
            form = q * np.sqrt(1 - q)                                     # übliche Verteilung über den Radius
            dick = np.clip(1 - np.abs(k - g[2]) / 1.6, 0, None)
            dick /= dick[0, 0].sum()
            ok = (form > 0) & (dick > 0) & (i > 0) & (i < self.n[0] - 1) & (j > 0) & (j < self.n[1] - 1) & (k > 0) & (k < self.n[2] - 1)
            i, j, k, x, y, rad, form, dick = (u[ok] for u in (i, j, k, x, y, rad, form, dick))
            voll = (form * dick).sum() * dx**2                            # auf den vollen Schub normieren
            druck = a / 4 * form / voll * dick
            um = druck / np.maximum(rad, 0.15 * r.radius) * r.drehsinn / np.maximum(rad, 1e-9)
            frei = ~self.fest[i, j, k]
            zellen.append(np.stack([i, j, k], 1)[frei])
            ds.append(np.stack([0 * druck, 0 * druck, -druck], 1)[frei])
            dm.append(np.stack([-um * y, um * x, 0 * um], 1)[frei])
        return np.concatenate(zellen).astype(np.int64), np.concatenate(ds), np.concatenate(dm)

    def _antrieb(self):
        lbm.rotorkraft(self.f, self.zellen, self.du)
