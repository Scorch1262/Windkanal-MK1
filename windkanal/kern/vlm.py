"""Wirbelgitterverfahren (Vortex-Lattice) mit Profilpolaren.

Der Auftrieb, die gegenseitige Beeinflussung von Flügel und Leitwerk und der induzierte Widerstand
kommen aus dem Wirbelgitter. Reibung, Formwiderstand und Abriss kommen aus den Profilpolaren und
werden streifenweise eingekoppelt (Alpha-Verfahren nach van Dam / Gallay).
Achsen: x nach hinten, y nach rechts, z nach oben.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from . import profil
from .geometrie import N_PROFIL, Flaeche, Flugzeug, mitte_schnitt

XP = 0.5 * (1 - np.cos(np.linspace(0, np.pi, N_PROFIL)))


@dataclass
class Streifen:
    flaeche: int                 # Index in der Flächenliste
    rolle: str
    seite: int
    senkrecht: bool
    verdeckt: bool               # liegt im Rumpf (kein Profilwiderstand, kein Abriss)
    nase: np.ndarray             # (2,3) innen/außen
    ende: np.ndarray             # (2,3)
    tiefe: float
    breite: float
    pfeilung: float              # rad, 1/4-Linie
    woelbung: np.ndarray         # normierte Skelettlinie an XP
    kulfan: np.ndarray
    dicke: float
    kante: float
    s: float                     # Spannweitenlage
    alpha0: float = 0.0          # Nullauftriebswinkel der Skelettlinie [rad]
    polare: object = None
    grenze: float = 9.0

    @property
    def flaechenmass(self) -> float:
        return self.tiefe * self.breite

    @property
    def viertel(self) -> np.ndarray:
        return (0.75 * self.nase + 0.25 * self.ende).mean(0)


def _null_auftrieb(w):
    """Nullauftriebswinkel nach der Theorie dünner Profile."""
    th = np.linspace(0, np.pi, 181)
    x = 0.5 * (1 - np.cos(th))
    z = np.interp(x, XP, w)
    dz = np.gradient(z, x + 1e-9 * np.arange(181))
    dz = np.clip(dz, -1, 1)
    return float(-np.trapezoid(dz * (np.cos(th) - 1), th) / np.pi)


def streifen_bauen(f: Flugzeug, n_fluegel: int = 18, n_leit: int = 9) -> list[Streifen]:
    aus = []
    for i, fl in enumerate(f.flaechen):
        n = n_fluegel if fl.rolle in ("fluegel", "fluegel2") else n_leit
        aus += _flaeche_teilen(i, fl, n)
    return aus


def _flaeche_teilen(i: int, fl: Flaeche, n: int) -> list[Streifen]:
    c = fl.schnitte
    s = np.array([q.s for q in c])
    nase = np.array([q.nase for q in c])
    ende = np.array([q.ende for q in c])
    # Flügelspitze bis zur wirklichen Außenkante ergänzen (letzter Schnitt liegt knapp innen)
    ds = np.median(np.abs(np.diff(s)))
    ri = np.sign(s[-1] - s[0]) or 1
    s = np.append(s, s[-1] + ri * 0.4 * ds)
    nase = np.vstack([nase, nase[-1] + 0.4 * ds * (nase[-1] - nase[-4]) / max(abs(s[-2] - s[-5]), 1e-9)])
    ende = np.vstack([ende, ende[-1] + 0.4 * ds * (ende[-1] - ende[-4]) / max(abs(s[-2] - s[-5]), 1e-9)])
    k = np.array([profil.kulfan_anpassen(XP, q.oben, q.unten) for q in c])
    w = np.array([(q.oben + q.unten) / 2 for q in c])
    dk = np.array([q.dicke for q in c])
    ka = np.array([q.kante for q in c])
    # Teilung: zur Spitze hin feiner
    t = np.linspace(0, 1, n + 1)
    t = 0.35 * t + 0.65 * np.sin(t * np.pi / 2)
    rand = s[0] + t * (s[-1] - s[0])
    m = ri * s
    streifen = []

    def an(feld, wo):
        return np.array([np.interp(ri * wo, m, feld[:, a]) for a in range(feld.shape[1])])

    def bauen(n0, n1, e0, e1, sm, verdeckt):
        """Mittelwerte der Profile im Bereich um sm."""
        g = np.exp(-(((s[:-1] - sm) / max(1.5 * ds, 0.35 * abs(rand[-1] - rand[0]) / n)) ** 2)) + 1e-9
        g /= g.sum()
        ti = float((np.linalg.norm(e0 - n0) + np.linalg.norm(e1 - n1)) / 2)
        v0, v1 = 0.75 * n0 + 0.25 * e0, 0.75 * n1 + 0.25 * e1
        quer = np.hypot(v1[1] - v0[1], v1[2] - v0[2])
        a = np.zeros((2, 3)), np.zeros((2, 3))
        a[0][0], a[0][1], a[1][0], a[1][1] = n0, n1, e0, e1
        ww = g @ w
        ww = ww - ww[-1] * XP - ww[0] * (1 - XP)
        st = Streifen(i, fl.rolle, fl.seite, fl.senkrecht, verdeckt, a[0], a[1], ti, float(quer),
                      float(np.arctan2(v1[0] - v0[0], quer)), ww, g @ k, float(g @ dk), float(g @ ka), float(sm))
        st.alpha0 = _null_auftrieb(ww)
        streifen.append(st)

    if not fl.senkrecht:          # Fortsetzung durch den Rumpf bis zur Mitte
        if abs(s[0]) > 1e-3 * abs(s[-1]):
            mi = mitte_schnitt(fl)
            nm = max(1, int(round(abs(s[0]) / (abs(rand[1] - rand[0]) + 1e-9))))
            nm = min(nm, 4)
            for q in range(nm):
                f0, f1 = q / nm, (q + 1) / nm
                bauen(mi.nase + f0 * (nase[0] - mi.nase), mi.nase + f1 * (nase[0] - mi.nase),
                      mi.ende + f0 * (ende[0] - mi.ende), mi.ende + f1 * (ende[0] - mi.ende),
                      s[0] * (f0 + f1) / 2, True)
    for q in range(n):
        a, b = rand[q], rand[q + 1]
        bauen(an(nase, a), an(nase, b), an(ende, a), an(ende, b), (a + b) / 2, False)
    return streifen


@njit(cache=True, nogil=True)
def _halb(px, py, pz, ax, ay, az, kern2):
    """Halbunendlicher Wirbel von (ax,ay,az) in +x-Richtung, Stärke 1."""
    rx, ry, rz = px - ax, py - ay, pz - az
    q = ry * ry + rz * rz
    r = np.sqrt(rx * rx + q)
    f = (1.0 + rx / max(r, 1e-12)) / (4 * np.pi) * q / (q * q + kern2 * kern2) ** 0.5 if q > 0 else 0.0
    q = max(q, 1e-18)
    return 0.0, -rz * f / q, ry * f / q


@njit(cache=True, nogil=True)
def _strecke(px, py, pz, a, b, kern2):
    r1x, r1y, r1z = px - a[0], py - a[1], pz - a[2]
    r2x, r2y, r2z = px - b[0], py - b[1], pz - b[2]
    cx, cy, cz = r1y * r2z - r1z * r2y, r1z * r2x - r1x * r2z, r1x * r2y - r1y * r2x
    c2 = cx * cx + cy * cy + cz * cz
    r1, r2 = np.sqrt(r1x**2 + r1y**2 + r1z**2), np.sqrt(r2x**2 + r2y**2 + r2z**2)
    l0x, l0y, l0z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    l2 = l0x**2 + l0y**2 + l0z**2
    if r1 < 1e-10 or r2 < 1e-10 or c2 < 1e-20 * l2:
        return 0.0, 0.0, 0.0
    d = (l0x * r1x + l0y * r1y + l0z * r1z) / r1 - (l0x * r2x + l0y * r2y + l0z * r2z) / r2
    h2 = c2 / l2
    f = d / (4 * np.pi * c2) * h2 / np.sqrt(h2 * h2 + kern2 * kern2)
    return cx * f, cy * f, cz * f


@njit(cache=True, nogil=True, parallel=True)
def einfluss(p, gp, a, b, ga, kern_fern2):
    """Geschwindigkeit an p durch Hufeisenwirbel a->b mit Schenkeln in +x. (np, nw, 3)

    gp/ga: Flächennummern; zwischen verschiedenen Flächen wird ein größerer Wirbelkern benutzt,
    damit ein Leitwerk im Nachlauf keine unrealistischen Spitzen sieht.
    """
    n, m = len(p), len(a)
    v = np.zeros((n, m, 3))
    for i in prange(n):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        for j in range(m):
            k2 = 1e-12 if gp[i] == ga[j] else kern_fern2
            x1, y1, z1 = _strecke(x, y, z, a[j], b[j], k2)
            x2, y2, z2 = _halb(x, y, z, a[j, 0], a[j, 1], a[j, 2], k2)
            x3, y3, z3 = _halb(x, y, z, b[j, 0], b[j, 1], b[j, 2], k2)
            v[i, j, 0] = x1 - x2 + x3
            v[i, j, 1] = y1 - y2 + y3
            v[i, j, 2] = z1 - z2 + z3
    return v


class Gitter:
    """Wirbelgitter eines Flugzeugs; einmal aufgebaut, danach schnelle Anstellwinkel-Reihen."""

    def __init__(self, streifen: list[Streifen], spannweite: float, n_tiefe: int = 5):
        self.st = streifen
        # Die Streifenzahl begrenzt die Genauigkeit des induzierten Widerstands; an der Ellipse geeichter Ausgleich
        haupt = [s for s in streifen if s.rolle == "fluegel" and s.seite > 0 and not s.verdeckt]
        self.ausgleich = 1 + 0.5 / max(len(haupt), 6)
        self.ns, self.nt = len(streifen), n_tiefe
        a, b, kp, nv, gr = [], [], [], [], []
        # gleiche Fläche = gleiche Rolle und Höhenlage (linke und rechte Hälfte gehören zusammen)
        nummern = {}
        for s in streifen:
            schl = (s.rolle, s.senkrecht, round(s.nase[0, 1] / spannweite, 2) if s.senkrecht else
                    s.flaeche if s.rolle == "fluegel2" else 0)
            g = nummern.setdefault(schl, len(nummern))
            for q in range(n_tiefe):
                xb, xk = (q + 0.25) / n_tiefe, (q + 0.75) / n_tiefe
                ec = []
                for r in range(2):
                    ec.append(s.nase[r] + xb * (s.ende[r] - s.nase[r]))
                n0, e0 = s.nase.mean(0), s.ende.mean(0)
                quer = s.nase[1] - s.nase[0] + s.ende[1] - s.ende[0]
                ri = 1.0
                # Wirbelrichtung immer nach rechts (y+) bzw. nach oben (z+)
                if (quer[2] if s.senkrecht else quer[1]) < 0:
                    ec = ec[::-1]
                    ri = -1.0
                quer = quer * ri
                laengs = (e0 - n0) / np.linalg.norm(e0 - n0)
                norm = np.cross(laengs, quer)
                norm /= np.linalg.norm(norm)
                steig = np.interp(xk + 0.02, XP, s.woelbung) - np.interp(xk - 0.02, XP, s.woelbung)
                wi = np.arctan(steig / 0.04) * (1 if s.senkrecht is False else -1)
                hoch = np.interp(xb, XP, s.woelbung) * s.tiefe
                nn = norm * np.cos(wi) - laengs * np.sin(wi)
                vz = 1 if not s.senkrecht else -1
                a.append(ec[0] + vz * hoch * norm)
                b.append(ec[1] + vz * hoch * norm)
                kp.append(n0 + xk * (e0 - n0) + vz * np.interp(xk, XP, s.woelbung) * s.tiefe * norm)
                nv.append(nn)
                gr.append(g)
        self.a, self.b, self.kp, self.nv = map(np.array, (a, b, kp, nv))
        self.gr = np.array(gr, np.int64)
        self.kern2 = (0.012 * spannweite) ** 2
        self.tief = np.array([s.tiefe for s in streifen])
        self.breit = np.array([s.breite for s in streifen])
        self.cosL = np.cos([s.pfeilung for s in streifen])
        self.a0 = np.array([s.alpha0 for s in streifen])
        v = einfluss(self.kp, self.gr, self.a, self.b, self.gr, self.kern2)
        self.Ainv = np.linalg.inv(np.einsum("ijk,ik->ij", v, self.nv))
        self.zu = np.repeat(np.arange(self.ns), n_tiefe)
        # Summe der Zirkulation je Streifen, Wirkung einer Verdrehung (rad) je Streifen
        self.D = np.zeros((self.ns, self.ns * n_tiefe))
        self.D[self.zu, np.arange(self.ns * n_tiefe)] = 1.0
        # cl eines Streifens (quer zur 1/4-Linie frei): 2*Gamma/(V*t)
        self.K = -(self.D @ self.Ainv @ self.D.T) * (2 / self.tief)[:, None]
        self.mitte = (self.a + self.b) / 2
        self.vm = einfluss(self.mitte, np.where(True, self.gr, 0), self.a, self.b, self.gr, self.kern2)
        eigen = np.arange(len(self.a))
        self.vm[eigen, eigen] = np.nan_to_num(self.vm[eigen, eigen])
        # Trefftz-Ebene
        self.yz_a, self.yz_b = self.a[::1][:, 1:], self.b[:, 1:]

    def anstroemung(self, alpha: float, beta: float = 0.0) -> np.ndarray:
        """Richtung der anströmenden Luft (Grad)."""
        a, be = np.radians(alpha), np.radians(beta)
        return np.array([np.cos(a) * np.cos(be), -np.sin(be), np.sin(a) * np.cos(be)])

    def gamma(self, u, verdrehung=None) -> np.ndarray:
        r = -(self.nv @ u)
        if verdrehung is not None:
            r = r - verdrehung[self.zu]
        return self.Ainv @ r

    def cl_streifen(self, g) -> np.ndarray:
        return 2 * (self.D @ g) / self.tief

    def loesen(self, u, drehung=None, viskos=True, start=None, schritte=60):
        """Löst Gitter und Polaren gemeinsam. Liefert (gamma, delta, alpha_eff[°], cl, konvergiert)."""
        ns = self.ns
        dr = np.zeros(ns) if drehung is None else drehung
        cl0 = self.cl_streifen(self.gamma(u, dr))
        sl = 2 * np.pi * self.cosL
        delta = np.zeros(ns) if start is None else start.copy()
        frei = np.array([not s.verdeckt and s.polare is not None for s in self.st])
        if not viskos or not frei.any():
            return self.gamma(u, dr), delta, np.degrees(cl0 / sl + self.a0), cl0, True
        idx = np.nonzero(frei)[0]
        pol = [self.st[i].polare for i in idx]
        al = pol[0].alpha
        clt = np.array([p.cl for p in pol])
        cL = self.cosL[idx]
        Kff = self.K[np.ix_(idx, idx)]
        ok = False
        for it in range(schritte):
            cl = cl0 + self.K @ delta
            c = cl[idx]
            ae = c / sl[idx] - delta[idx] + self.a0[idx]            # wirksamer Winkel zur Profilsehne [rad]
            an = np.degrees(ae) / cL                                 # senkrecht zur 1/4-Linie
            pos = np.clip((an - al[0]) / (al[1] - al[0]), 0, len(al) - 1.001)
            j = pos.astype(int)
            r = np.arange(len(idx))
            f = pos - j
            clv = (clt[r, j] * (1 - f) + clt[r, j + 1] * f) * cL**2
            st = (clt[r, j + 1] - clt[r, j]) / np.radians(al[1] - al[0]) * cL
            res = c - clv
            if np.abs(res).max() < 2e-3:
                ok = True
                break
            st = np.maximum(st, 0.6)                                 # hinter dem Abriss gedämpft weiterrechnen
            J = Kff - st[:, None] * (Kff / sl[idx][:, None] - np.eye(len(idx)))
            dx = np.linalg.solve(J, -res)
            gr = np.abs(dx).max()
            delta[idx] += dx * min(1.0, 0.05 / gr) * (1.0 if it < 25 else 0.5)
        # verdeckte Streifen (im Rumpf) folgen dem innersten freien Nachbarn
        cl = cl0 + self.K @ delta
        ae = np.degrees(cl / sl - delta + self.a0) / self.cosL
        return self.gamma(u, dr + delta), delta, ae, cl, ok

    def kraefte(self, g, u, bezug, s_ref, c_ref, b_ref) -> dict:
        """Beiwerte aus Kutta-Joukowski, Momente um ``bezug``; Widerstand aus der Trefftz-Ebene."""
        v = u + np.einsum("ijk,j->ik", self.vm, g)
        kraft = 2 * np.cross(v, self.b - self.a) * g[:, None]        # /(1/2 rho V²)
        F = kraft.sum(0)
        M = np.cross(self.mitte - bezug, kraft).sum(0)
        hoch = np.array([-u[2], 0, u[0]]) / np.hypot(u[0], u[2])
        cdi = self.trefftz(g) / s_ref
        return dict(CL=float(F @ hoch) / s_ref, CY=float(F[1]) / s_ref, CDi=cdi, Cm=float(M[1]) / (s_ref * c_ref),
                    Cl=float(-M[0]) / (s_ref * b_ref), Cn=float(-M[2]) / (s_ref * b_ref), kraft=kraft)

    def trefftz(self, g) -> float:
        """Induzierter Widerstand * 2/(rho V²) aus dem Nachlauf weit hinten."""
        G = self.D @ g
        a = np.array([self.a[i * self.nt] for i in range(self.ns)])[:, 1:]
        b = np.array([self.b[i * self.nt] for i in range(self.ns)])[:, 1:]
        m = (a + b) / 2
        t = b - a
        n = np.stack([-t[:, 1], t[:, 0]], 1)                         # Normale * Länge
        w = np.zeros(self.ns)
        k2 = 1e-10
        for e, vz in ((a, -1.0), (b, 1.0)):
            d = m[:, None, :] - e[None, :, :]
            q = (d**2).sum(2) + k2
            vy, vz_ = -d[:, :, 1] / q / (2 * np.pi), d[:, :, 0] / q / (2 * np.pi)
            w += vz * ((vy * n[:, 0:1] + vz_ * n[:, 1:2]) @ G)
        return float(-(G * w).sum()) * self.ausgleich


@njit(cache=True, nogil=True, parallel=True)
def feld(p, a, b, g, kern2, quellen, staerke):
    """Störgeschwindigkeit des Wirbelgitters (plus Quellen für die Rumpfverdrängung) an Punkten p."""
    aus = np.zeros((len(p), 3))
    for i in prange(len(p)):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        s0 = s1 = s2 = 0.0
        for j in range(len(a)):
            if g[j] == 0.0:
                continue
            x1, y1, z1 = _strecke(x, y, z, a[j], b[j], kern2)
            x2, y2, z2 = _halb(x, y, z, a[j, 0], a[j, 1], a[j, 2], kern2)
            x3, y3, z3 = _halb(x, y, z, b[j, 0], b[j, 1], b[j, 2], kern2)
            s0 += g[j] * (x1 - x2 + x3)
            s1 += g[j] * (y1 - y2 + y3)
            s2 += g[j] * (z1 - z2 + z3)
        for j in range(len(quellen)):
            dx, dy, dz = x - quellen[j, 0], y - quellen[j, 1], z - quellen[j, 2]
            r2 = dx * dx + dy * dy + dz * dz + quellen[j, 3]
            f = staerke[j] / (4 * np.pi * r2 * np.sqrt(r2))
            s0 += f * dx
            s1 += f * dy
            s2 += f * dz
        aus[i, 0], aus[i, 1], aus[i, 2] = s0, s1, s2
    return aus
