"""Profilpolaren: Auftrieb, Widerstand, Moment und Ablösung eines Profilschnitts.

Die Beiwerte liefert das neuronale Netz „NeuralFoil“ (Peter Sharpe, MIT-Lizenz), das mit
XFOIL-Rechnungen trainiert wurde. Hier steckt nur die Auswertung des Netzes in reinem NumPy;
Gewichte und Lizenz liegen unter ``windkanal/daten/profilnetz``.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from math import comb

import numpy as np

N_GS = 32                                        # Grenzschicht-Stützstellen je Seite
X_GS = (np.arange(N_GS) + 0.5) / N_GS
ALPHAS = np.arange(-14.0, 22.01, 0.5)


def datenpfad(*teile) -> str:
    basis = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    return os.path.join(basis, "windkanal", "daten", *teile)


_netz = None


def _laden():
    global _netz
    if _netz is None:
        with np.load(datenpfad("profilnetz", "nn-xlarge.npz")) as d:
            w = {k: d[k].astype(np.float64) for k in d.files}
        with np.load(datenpfad("profilnetz", "scaled_input_distribution.npz")) as d:
            v = {k: d[k].astype(np.float64) for k in d.files}
        lagen = sorted({int(k.split(".")[1]) for k in w})
        _netz = ([(w[f"net.{i}.weight"], w[f"net.{i}.bias"]) for i in lagen],
                 v["mean_inputs_scaled"].reshape(-1), v["inv_cov_inputs_scaled"])
    return _netz


def kulfan_anpassen(x, oben, unten) -> np.ndarray:
    """Passt die 18 CST-Parameter (8 oben, 8 unten, Nase, Hinterkante) an ein Profil an."""
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-9)
    c = np.sqrt(x) * (1 - x)
    b = np.stack([comb(7, i) * x**i * (1 - x) ** (7 - i) for i in range(8)], 1) * c[:, None]
    nase = (x * (1 - x) ** 8.5)[:, None]
    nul = np.zeros_like(b)
    A = np.block([[b, nul, nase, x[:, None] / 2], [nul, b, nase, -x[:, None] / 2]])
    r = np.concatenate([oben, unten])
    # leichte Dämpfung gegen Zappeln bei groben Netzen
    D = 1e-4 * np.eye(18)
    p = np.linalg.lstsq(np.vstack([A, D]), np.concatenate([r, np.zeros(18)]), rcond=None)[0]
    if p[17] < 0:
        p = np.append(np.linalg.lstsq(np.vstack([A[:, :17], D[:, :17]]), np.concatenate([r, np.zeros(18)]),
                                      rcond=None)[0], 0.0)
    return p


def profil_aus_kulfan(p, n=80):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    c = np.sqrt(x) * (1 - x)
    b = np.stack([comb(7, i) * x**i * (1 - x) ** (7 - i) for i in range(8)], 1) * c[:, None]
    nase = x * (1 - x) ** 8.5 * p[16]
    return x, b @ p[:8] + nase + x * p[17] / 2, b @ p[8:16] + nase - x * p[17] / 2


def netz_auswerten(p: np.ndarray, alpha, re, n_krit: float = 9.0) -> dict:
    """p: (n, 18) CST-Parameter, alpha [°] und re: (n,)."""
    lagen, mittel, kovinv = _laden()
    n = len(alpha)
    a = np.radians(alpha)
    x = np.empty((n, 25))
    x[:, :17] = p[:, :17]
    x[:, 17] = p[:, 17] * 50
    x[:, 18] = np.sin(2 * a)
    x[:, 19] = np.cos(a)
    x[:, 20] = 1 - np.cos(a) ** 2
    x[:, 21] = (np.log(re) - 12.5) / 3.5
    x[:, 22] = (n_krit - 9) / 4.5
    x[:, 23] = x[:, 24] = 1.0

    def netz(e):
        h = e
        for i, (w, b) in enumerate(lagen):
            h = h @ w.T + b
            if i < len(lagen) - 1:
                h = h / (1 + np.exp(-np.clip(h, -500, 500)))
        d = e - mittel
        h[:, 0] -= ((d @ kovinv) * d).sum(1) / (2 * len(mittel))
        return h

    y = netz(x)
    g = x.copy()
    g[:, :8], g[:, 8:16] = -x[:, 8:16], -x[:, :8]
    g[:, 16], g[:, 18] = -x[:, 16], -x[:, 18]
    yg = netz(g)
    u = yg.copy()
    u[:, 1], u[:, 3] = -yg[:, 1], -yg[:, 3]
    u[:, 4], u[:, 5] = yg[:, 5], yg[:, 4]
    N = N_GS
    u[:, 6:6 + 2 * N], u[:, 6 + 3 * N:6 + 5 * N] = yg[:, 6 + 3 * N:6 + 5 * N], yg[:, 6:6 + 2 * N]
    u[:, 6 + 2 * N:6 + 3 * N], u[:, 6 + 5 * N:6 + 6 * N] = -yg[:, 6 + 5 * N:6 + 6 * N], -yg[:, 6 + 2 * N:6 + 3 * N]
    y = (y + u) / 2
    return dict(vertrauen=1 / (1 + np.exp(-np.clip(y[:, 0], -500, 500))), cl=y[:, 1] / 2, cd=np.exp((y[:, 2] - 2) * 2),
                cm=y[:, 3] / 20, umschlag_oben=np.clip(y[:, 4], 0, 1), umschlag_unten=np.clip(y[:, 5], 0, 1),
                h_oben=2.6 * np.exp(y[:, 6 + N:6 + 2 * N]), ue_oben=y[:, 6 + 2 * N:6 + 3 * N],
                h_unten=2.6 * np.exp(y[:, 6 + 4 * N:6 + 5 * N]), ue_unten=y[:, 6 + 5 * N:6 + 6 * N])


@dataclass
class Polare:
    re: float
    alpha: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    vertrauen: np.ndarray
    abloesung: np.ndarray        # x/c, ab der die Strömung oben abgelöst ist (1 = anliegend)
    blase: np.ndarray            # Länge der laminaren Ablöseblase oben (x/c)

    @property
    def cl_max(self) -> float:
        return float(self.cl[self._i_max()])

    @property
    def alpha_max(self) -> float:
        return float(self.alpha[self._i_max()])

    def _i_max(self) -> int:
        """Erstes ausgeprägtes Auftriebsmaximum oberhalb des Nullauftriebs."""
        i0 = int(np.argmin(np.abs(self.cl) + (self.alpha > 8) * 9))
        c = self.cl
        best = i0
        for i in range(i0 + 1, len(c)):
            if c[i] > c[best]:
                best = i
            if self.abloesung[i] < 0.35:                 # voll abgelöst: weiterer Anstieg ist kein nutzbarer Auftrieb
                break
            if c[best] - c[i] > 0.04 or (self.alpha[i] - self.alpha[best]) >= 3:
                break
        return best


def polaren(kulfan: np.ndarray, re: np.ndarray, n_krit: float = 9.0) -> list[Polare]:
    """Polaren für mehrere Schnitte: kulfan (m, 18), re (m,)."""
    m, na = len(kulfan), len(ALPHAS)
    e = netz_auswerten(np.repeat(kulfan, na, 0), np.tile(ALPHAS, m), np.repeat(np.maximum(re, 5e3), na), n_krit)
    aus = []
    for i in range(m):
        s = slice(i * na, (i + 1) * na)
        cl, cd = e["cl"][s].copy(), e["cd"][s].copy()
        ho = e["h_oben"][s]
        umo = e["umschlag_oben"][s]
        abl = np.ones(na)
        blase = np.zeros(na)
        for j in range(na):
            turb = X_GS > umo[j] + 0.02
            # turbulente Ablösung: Formparameter bleibt bis zur Hinterkante hoch
            k = N_GS
            while k > 0 and turb[k - 1] and ho[j, k - 1] > 2.9:
                k -= 1
            if k < N_GS:
                abl[j] = X_GS[k] - 0.5 / N_GS
            lam = (~turb) & (ho[j] > 3.9)
            blase[j] = lam.sum() / N_GS
            if umo[j] > 0.97 and lam.any() and lam[-1]:      # laminar abgelöst, kein Wiederanlegen
                abl[j] = min(abl[j], X_GS[np.argmax(lam)])
        aus.append(Polare(float(re[i]), ALPHAS, cl, cd, e["cm"][s], e["vertrauen"][s], abl, blase))
    return aus
