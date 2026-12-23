"""Propeller am Flugzeug in der räumlichen Simulation: Wirkscheibe mit Schub und Drall, beliebige Richtung der Achse.

Die Scheibe selbst ist kein Hindernis. Sie gibt der Luft den Impuls mit, der zum Schub gehört; dadurch strömen Rumpf, Flügelmitte
und Leitwerk im Propellerstrahl.
"""
from __future__ import annotations

import numpy as np

from .antrieb import Luftschraube
from .propeller import ausrichten


class Wirkscheiben:
    def __init__(self, e, v, alpha):
        """e: Ergebnis des Flugzeugs, v: Fluggeschwindigkeit [m/s], alpha: Anstellwinkel [°]."""
        self.rotoren, self.v = e.f.rotoren, v
        i1 = e.i_max + 1
        n = len(self.rotoren)
        bedarf = 0.5 * e.v.dichte * v**2 * e.s_ref * float(np.interp(alpha, e.alpha[:i1], e.cw[:i1]))
        self.schub = min(bedarf, e.schub_max)                    # so viel, wie der Widerstand in diesem Flugzustand verlangt
        self.last = np.array([r.flaeche for r in self.rotoren])
        self.last = self.last / self.last.sum()
        d, st = e.propeller
        ls = Luftschraube(max(e.schub_max / n, 1e-6), e.v.dichte, d, st, e.blaetter)
        t = self.schub / n
        self.w = ls.induziert(t, v, v) / v                       # Zusatzgeschwindigkeit in der Propellerebene, bezogen auf v
        self.drall = ls.leistung(t, v, v) / max(t * 2 * np.pi * float(ls.drehzahl(t, v)), 1e-9)      # Moment je Schub [m]

    @property
    def spiegelbar(self) -> bool:
        """Lässt sich die rechte Hälfte allein rechnen? Ein Propeller in der Mitte oder Paare links und rechts."""
        def da(r):
            return any(np.linalg.norm(q.mitte - r.mitte * [1, -1, 1]) < 0.05 * r.radius and abs(q.radius / r.radius - 1) < 0.02 for q in self.rotoren)
        return all(da(r) for r in self.rotoren)

    def grenzen(self, lo, hi):
        """Rechengebiet so weit, dass die Scheiben samt Zuströmung hineinpassen."""
        for r in self.rotoren:
            quer = r.radius * np.sqrt(np.maximum(1 - r.achse**2, 0))
            lo = np.minimum(lo, r.mitte - quer - 0.6 * r.radius)
            hi = np.maximum(hi, r.mitte + quer + 0.6 * r.radius)
        return lo, hi

    def fernfeld(self, p):
        """(Zuströmung, Strahl) an den Punkten p, bezogen auf v: Wirbelröhre hinter jeder Scheibe nach der Strahltheorie."""
        sog, strahl = np.zeros_like(p), np.zeros_like(p)
        for r, a in zip(self.rotoren, self.last * len(self.rotoren)):
            w = self.w * a
            M = ausrichten(r.achse)
            for x, n, g in ((0.35, 6, 0.25), (0.65, 10, 0.35), (0.9, 14, 0.40)):
                for t in (np.arange(n) + 0.5) / n * 2 * np.pi:
                    d = p - (r.mitte + r.radius * x * (np.cos(t) * M[0] + np.sin(t) * M[1]))
                    sog -= 2 * w * r.flaeche * g / n / (4 * np.pi) * d / ((d**2).sum(1) + (0.3 * r.radius) ** 2)[:, None] ** 1.5
            d = p - r.mitte
            tief = -(d @ r.achse)                                # Abstand stromab
            ab = np.sqrt(np.maximum((d**2).sum(1) - tief**2, 0))
            eng = r.radius * np.sqrt((1 + w) / (1 + w * (1 + np.clip(tief, 0, None) / np.sqrt(tief**2 + r.radius**2))))
            innen = 0.5 * (1 - np.tanh((ab - eng) / (0.12 * r.radius))) * 0.5 * (1 + np.tanh(tief / (0.15 * r.radius)))
            strahl -= (2 * w * innen)[:, None] * r.achse
        return sog, strahl

    def zellen(self, urspr, dx, n, fest, halb):
        """Zellen der Propellerebenen und Impuls je Newton Schub: (Zellen, Feld (k, 3) in 1/m²)."""
        zellen, du = [], []
        for r, a in zip(self.rotoren, self.last):
            if halb and r.mitte[1] < -0.05 * r.radius:
                continue
            nr = r.radius + 2 * dx
            i0, i1 = np.floor((r.mitte - nr - urspr) / dx).astype(int), np.ceil((r.mitte + nr - urspr) / dx).astype(int) + 1
            idx = np.stack(np.meshgrid(*(np.arange(a_, b_) for a_, b_ in zip(i0, i1)), indexing="ij"), -1).reshape(-1, 3)
            d = urspr + idx * dx - r.mitte
            h = d @ r.achse
            q = d - h[:, None] * r.achse
            rad = np.linalg.norm(q, axis=1)
            nabe = min(max(r.motor / r.radius, 0.12), 0.35)
            x = np.clip((rad / r.radius - nabe) / (1 - nabe), 0, 1)
            g = x * np.sqrt(1 - x) * np.clip(1 - np.abs(h) / (1.6 * dx), 0, None)
            w = g > 0
            idx, q, rad, g = idx[w], q[w], rad[w], g[w]
            if not len(g):
                continue
            druck = a * g / (g.sum() * dx**2)                    # Summe über die ganze Scheibe = Schub
            kraft = -druck[:, None] * r.achse
            if not (halb and abs(r.mitte[1]) <= 0.05 * r.radius):         # über die Spiegelebene hinweg gibt es keinen Drall
                um = np.cross(r.achse, q / np.maximum(rad, 1e-9)[:, None]) * r.drehsinn
                kraft += self.drall * (druck / np.maximum(rad, 0.15 * r.radius))[:, None] * um
            ok = ((idx > 0) & (idx < np.array(n) - 1)).all(1)
            idx, kraft = idx[ok], kraft[ok]
            frei = ~fest[idx[:, 0], idx[:, 1], idx[:, 2]]
            zellen.append(idx[frei])
            du.append(kraft[frei])
        return (np.concatenate(zellen).astype(np.int64), np.concatenate(du)) if zellen else (np.zeros((0, 3), np.int64), np.zeros((0, 3)))
