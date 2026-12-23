"""Antrieb: Luftschraube und bürstenloser Motor.

Luftschraube: Schub und Leistung über der Fluggeschwindigkeit aus Durchmesser, Steigung und Blattzahl.
Motor: Drehzahl, Strom und Schub aus der Bezeichnung (Statorgröße und kV), der Zellenzahl und dem Propeller.

Die Beiwerte sind an 41 veröffentlichte Vollgas-Messungen von 16 Motoren (Stator 14 bis 35 mm, Propeller 3 bis 15 Zoll) angepasst.
Der Schub trifft diese Messungen mit einer Streuung von rund 15 %, der Strom mit rund 20 %. Siehe tests/test_antrieb.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

ZOLL = 0.0254
SPANNUNG_JE_ZELLE = 3.7      # V unter Volllast; geladen sind es 4,2 V, der Akku bricht unter Last ein
ZELLEN = (1, 2, 3, 4, 6, 8, 10, 12)


def blattzahl_annahme(d) -> int:
    """Kleine Quadrocopter-Propeller haben meist drei Blätter, große zwei."""
    return 3 if d < 0.155 else 2


class Luftschraube:
    def __init__(self, schub, rho, d, steigung, blaetter=2, motor: "Motor | None" = None, faktor=1.0):
        """schub: Standschub dieses einen Propellers [N] (mit Motor: None), d und steigung in Metern."""
        self.rho, self.d, self.motor, self.faktor = rho, d, motor, faktor
        pd = steigung / d
        self.ct = (0.038 + 0.112 * pd) * (blaetter / 2) ** 1.2           # Standschubbeiwert T/(rho n² D⁴)
        self.j0 = 0.10 + 1.10 * pd                                       # Fortschrittsgrad ohne Schub
        self.a = np.pi * d**2 / 4
        self.fm = float(np.clip(0.50 + 0.72 * d + 0.04 * pd, 0.45, 0.78))      # Gütegrad im Schweben
        self.cp = self.ct**1.5 * np.sqrt(2 / np.pi) / self.fm            # Leistungsbeiwert P/(rho n³ D⁵) im Stand
        if motor is None:
            self.t0 = float(schub)
            self.n0 = float(np.sqrt(max(self.t0, 1e-9) / (rho * d**4 * self.ct)))
        else:
            self.n0 = float(self._drehzahl_voll(np.zeros(1))[0])
            self.t0 = float(faktor * rho * self.n0**2 * d**4 * self.ct)
            self._v = np.linspace(0, 1.05 * self.j0 * d * motor.kv * motor.spannung / 60, 160)
            self._n = self._drehzahl_voll(self._v)                       # Drehzahl bei Vollgas über der Anströmung

    def _drehzahl_voll(self, v_ax):
        """Drehzahl [1/s] bei Vollgas: Motormoment gleich Propellermoment."""
        m = self.motor
        lo, hi = np.full(v_ax.shape, 1e-3), np.full(v_ax.shape, m.kv * m.spannung / 60)
        for _ in range(42):
            n = (lo + hi) / 2
            j = np.clip(v_ax / (n * self.d) / self.j0, 0, 1)
            cp = self.cp * np.maximum(1 - 0.85 * j**2.2, 0.1)
            zuviel = m.moment(n) < cp / (2 * np.pi) * self.rho * n**2 * self.d**5
            hi, lo = np.where(zuviel, n, hi), np.where(zuviel, lo, n)
        return (lo + hi) / 2

    def drehzahl(self, t, v_ax):
        """Drehzahl [1/s] für Schub t bei axialer Anströmung v_ax."""
        a = v_ax / (self.d * self.j0)
        b = np.maximum(t, 0) / (self.rho * self.d**4 * self.ct)
        return (a + np.sqrt(a**2 + 4 * b)) / 2

    def verfuegbar(self, v_ax):
        """Höchstschub bei axialer Anströmung. Ohne Motordaten dreht der entlastete Motor bis 10 % höher."""
        v_ax = np.asarray(v_ax, float)
        if self.motor is not None:
            n = np.interp(v_ax, self._v, self._n)
        else:
            n = self.n0
            for _ in range(4):
                n = self.n0 * (1 + 0.10 * np.clip(v_ax / (n * self.d) / self.j0, 0, 1))
        return np.maximum(0.0, self.faktor * self.rho * n**2 * self.d**4 * self.ct * (1 - v_ax / (n * self.d) / self.j0))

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


# --------------------------------------------------------------------------------------- Motor
@dataclass(frozen=True)
class Motor:
    bezeichnung: str
    stator_d: float                    # mm
    stator_h: float                    # mm
    kv: float                          # U/min je V
    aussenmass: bool = False           # Zahlen waren Außenmaße, der Stator ist geschätzt
    zellen: int = 0                    # 0 = noch offen
    zellen_angenommen: bool = False

    @property
    def spannung(self) -> float:
        return SPANNUNG_JE_ZELLE * max(self.zellen, 1)

    @property
    def wicklung(self) -> float:
        """Wicklungswiderstand [Ohm], aus 22 Datenblättern (Streuung 16 %)."""
        return float(np.exp(27.23) * self.stator_d**-3.955 * self.stator_h**-1.335 / self.kv**2)

    @property
    def widerstand(self) -> float:
        """Wirksamer Widerstand unter Volllast: Wicklung, Umschaltverluste, Regler und Kabel [Ohm]."""
        return 2.16 * self.wicklung + 0.052

    def leerlauf(self, n) -> np.ndarray:
        """Leerlaufstrom [A] bei n Umdrehungen je Sekunde."""
        return self.kv * self.stator_d**2 * self.stator_h * (6.2e-8 + 2.9e-8 * 60 * n / 1e4)

    def strom(self, n) -> np.ndarray:
        return np.maximum((self.spannung - 60 * n / self.kv) / self.widerstand, 0.0)

    def moment(self, n) -> np.ndarray:
        """Wellenmoment [Nm] bei Vollgas."""
        return 60 / (2 * np.pi * self.kv) * (self.strom(n) - self.leerlauf(n))

    @property
    def verlust_grenze(self) -> float:
        """Wicklungsverluste [W], die der Motor kurzzeitig (rund eine Minute) verträgt; aus Spitzenströmen der Datenblätter."""
        return 58.0 * (self.stator_d**2 * self.stator_h / 2420) ** 0.3

    @property
    def strom_grenze(self) -> float:
        return float(np.sqrt(self.verlust_grenze / self.wicklung))

    @property
    def text(self) -> str:
        g = f"{self.stator_d:.0f}".rjust(2, "0") + (f"{self.stator_h:04.1f}" if self.stator_h % 1 else f"{self.stator_h:.0f}".rjust(2, "0"))
        return f"{self.bezeichnung if self.aussenmass else g} {self.kv:.0f} kV"


BEISPIEL = "z. B. 2205 2300kV"


def motor_lesen(text: str, zellen: int = 0) -> Motor:
    """Liest eine Motorbezeichnung wie „2205 2300kV“, „MN3508 KV700“ oder „D2836/8 1100KV 3S“."""
    s = " " + text.lower().replace(",", ".") + " "
    if m := re.search(r"(?<![\d.])(?:\d{1,2}\s*-\s*)?(\d{1,2})\s*s(?![a-z\d])", s):
        zellen = zellen or int(m[1])
        s = s[:m.start()] + " " + s[m.end():]
    kv = None
    for muster in (r"kv(\d{2,5})(?!\d)", r"(?<![\d.])(\d{2,5})\s*-?\s*(?:kv|rpm\s*/\s*v|u\s*/\s*min\s*/\s*v)", r"kv\s*[:=]?\s*(\d{2,5})(?!\d)"):
        if m := re.search(muster, s):
            kv = float(m[1])
            s = s[:m.start()] + " | " + s[m.end():]
            break
    g = re.search(r"([a-z]*)[\s-]*(?<![\d.])(\d{2})\s*[x×/-]?\s*(\d{2}(?:\.\d)?)(?![\d.])", s)
    if not g:
        raise ValueError(f"Die Baugröße des Motors fehlt. Bitte so eingeben: {BEISPIEL}")
    if kv is None:
        m = re.search(r"(?<![\d.])(\d{2,5})(?![\d.])", s[g.end():])
        if not m:
            raise ValueError(f"Der kV-Wert des Motors fehlt. Bitte so eingeben: {BEISPIEL}")
        kv = float(m[1])
    d, h = float(g[2]), float(g[3])
    if not (4 <= d <= 99 and 1 <= h <= 99 and 20 <= kv <= 40000):
        raise ValueError(f"„{text.strip()}“ ist keine gültige Motorbezeichnung. Bitte so eingeben: {BEISPIEL}")
    # Bei Flugzeugmotoren stehen oft die Außenmaße in der Bezeichnung (2836 = 28 mm Glocke, 36 mm lang), sonst der Stator
    vor = g[1]
    aussen = d >= 20 and h > 0.75 * d and vor in ("d", "c", "propdrive", "turnigy", "v") or \
        d >= 20 and h > 0.85 * d and vor not in ("at", "as", "x", "mn", "f", "air", "xm")
    name = (vor.upper() if len(vor) < 3 else "") + g[2] + g[3]
    if aussen:
        return Motor(name, round(0.79 * d, 1), round(0.45 * h, 1), kv, True, zellen)
    return Motor(name, d, h, kv, False, zellen)


def zellen_waehlen(m: Motor, d, steigung, blaetter, rho=1.225) -> Motor:
    """Ohne Angabe: größte übliche Zellenzahl, die Propeller und Motor vertragen."""
    if m.zellen:
        return m
    beste = 1
    hoechst = 1 if d < 0.045 else 4 if m.stator_d < 32 and m.stator_h > 0.42 * m.stator_d else 6 if m.kv >= 300 else 12
    for z in ZELLEN:
        if z > hoechst:
            break
        k = replace(m, zellen=z)
        spitze = np.pi * d * k.kv * k.spannung / 60                       # Blattspitze im Leerlauf
        i = float(k.strom(Luftschraube(None, rho, d, steigung, blaetter, k).n0))
        if z > 1 and (spitze > 270 or i > 1.25 * k.strom_grenze):
            break
        beste = z
    return replace(m, zellen=beste, zellen_angenommen=True)


@dataclass
class Vollgas:
    """Arbeitspunkt eines Motors im Stand bei Vollgas."""
    schub: float                       # N
    drehzahl: float                    # U/min
    strom: float                       # A
    spannung: float
    leistung: float                    # W elektrisch
    auslastung: float                  # Strom bezogen auf den kurzzeitig zulässigen


def vollgas(m: Motor, rho, d, steigung, blaetter) -> Vollgas:
    s = Luftschraube(None, rho, d, steigung, blaetter, m)
    i = float(m.strom(s.n0))
    return Vollgas(s.t0, s.n0 * 60, i, m.spannung, i * m.spannung, i / m.strom_grenze)
