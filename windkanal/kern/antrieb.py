"""Luftschraube: Schub und Leistung über der Fluggeschwindigkeit aus Standschub, Durchmesser und Steigung.

Die Beiwerte sind Mittelwerte üblicher Modellpropeller (Messreihen der UIUC): Schubbeiwert im Stand und der
Fortschrittsgrad, bei dem der Schub null wird, hängen fast nur vom Verhältnis Steigung zu Durchmesser ab.
"""
from __future__ import annotations

import numpy as np

ZOLL = 0.0254


class Luftschraube:
    def __init__(self, schub, rho, d, steigung):
        """schub: Standschub dieses einen Propellers [N], d und steigung in Metern."""
        self.t0, self.rho, self.d = float(schub), rho, d
        pd = steigung / d
        self.ct = 0.08 + 0.07 * pd                                       # Standschubbeiwert T/(rho n² D⁴)
        self.j0 = 0.10 + 1.10 * pd                                       # Fortschrittsgrad ohne Schub
        self.n0 = float(np.sqrt(max(self.t0, 1e-9) / (rho * d**4 * self.ct)))
        self.a = np.pi * d**2 / 4
        self.fm = float(np.clip(0.48 + 0.5 * d, 0.5, 0.72))              # Gütegrad im Schweben

    def drehzahl(self, t, v_ax):
        """Drehzahl [1/s] für Schub t bei axialer Anströmung v_ax."""
        a = v_ax / (self.d * self.j0)
        b = np.maximum(t, 0) / (self.rho * self.d**4 * self.ct)
        return (a + np.sqrt(a**2 + 4 * b)) / 2

    def verfuegbar(self, v_ax):
        """Höchstschub bei axialer Anströmung; entlastet dreht der Motor bis 10 % höher."""
        v_ax = np.asarray(v_ax, float)
        n = self.n0
        for _ in range(4):
            n = self.n0 * (1 + 0.10 * np.clip(v_ax / (n * self.d) / self.j0, 0, 1))
        return np.maximum(0.0, self.rho * n**2 * self.d**4 * self.ct * (1 - v_ax / (n * self.d) / self.j0))

    def induziert(self, t, v, v_ax):
        """Induzierte Geschwindigkeit in der Propellerebene nach Glauert."""
        vh2 = max(t, 0) / (2 * self.rho * self.a)
        w = np.sqrt(vh2)
        ve = np.sqrt(max(v**2 - v_ax**2, 0))
        for _ in range(60):
            w = 0.5 * w + 0.5 * vh2 / max(np.hypot(ve, v_ax + w), 1e-6)
        return float(w)

    def leistung(self, t, v, v_ax):
        """Wellenleistung [W]."""
        w = self.induziert(t, v, v_ax)
        n = self.drehzahl(t, v_ax)
        w0 = np.sqrt(max(t, 0) / (2 * self.rho * self.a))
        profil = max(t, 0) * w0 * (1 / self.fm - 1.15)
        mu = np.sqrt(max(v**2 - v_ax**2, 0)) / max(np.pi * n * self.d, 1e-6)
        return float(max(t, 0) * (v_ax + 1.15 * w) + profil * (1 + 4.6 * mu**2))
