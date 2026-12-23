"""Schub und Strom aus der Motorbezeichnung gegen veröffentlichte Vollgas-Messungen der Motorhersteller."""
import numpy as np
import pytest

from windkanal.kern.antrieb import ZOLL, Luftschraube, Motor, motor_lesen, vollgas, zellen_waehlen

# Stator-Durchmesser, Statorhöhe [mm], kV, Spannung unter Last [V], Propeller Durchmesser x Steigung [Zoll], Blätter, Strom [A], Schub [g]
MESSUNGEN = """
22 5 2300 16 5 4.5 3 33 1180|22 5 2300 16 5 4 3 25 1080|22 5 2300 16.2 5 4.5 3 27.3 1155|22 4 2300 16.3 5 3 2 11.1 596
22 4 2300 16.3 5 4 2 12.5 670|22 4 2300 16.3 5 4.5 2 14.8 710|22 16 920 16 10 4.5 2 16.37 1332|22 3.5 2850 15.62 4 2.3 3 22.92 874
22 3.5 2850 15.4 5.1 2.5 3 27.47 980|22 3.5 3550 11.54 4 2.3 3 19.1 662|22 3.5 3550 11.41 5.1 2.5 3 22.57 732
22 3.5 3550 14.23 4 2.3 3 23.49 815|35 8 380 14.8 14 4.8 2 6.3 940|35 8 380 14.8 15 5 2 7.5 1100|35 8 380 22.2 12 4 2 7.1 1160
35 8 380 22.2 13 4.4 2 8.4 1380|35 8 380 22.2 14 4.8 2 11.5 1730|35 8 380 22.2 15 5 2 13.3 1880|35 8 580 14.8 12 4 2 9.6 1050
35 8 580 14.8 13 4.4 2 11.3 1230|35 8 580 14.8 14 4.8 2 15.2 1520|35 8 700 11.1 12 4 2 10.2 860|35 8 700 11.1 13 4.4 2 12 1020
35 8 700 14.8 11 3.7 2 12.7 1110|35 8 700 14.8 12 4 2 16.1 1360|28 14 900 11.37 12 6 2 27.44 1656|28 14 1050 11.19 12 6 2 36.14 1902
28 14 1200 14.88 9 6 2 50.25 2013|28 14 1200 11.13 12 6 2 38.89 1829|14 4 2900 16.73 3 2.8 3 6.38 295|14 4 2900 16.69 3.5 2 3 8.49 350
14 4 2900 16.7 4 2.3 3 9.9 362|14 4 2900 16.74 4 2.4 2 9.53 393|14 4 2900 20.97 3 2.8 3 8.59 414|14 4 2900 25.1 3 2.8 3 10.44 480
14 4 3800 15.76 3 1.6 3 16.19 325|14 4 3800 15.7 3 3 3 19.4 301|14 4 4600 15.64 3 1.6 3 17.54 345|14 4 4600 15.64 3 3 3 20.23 311
22 7.5 1950 24.6 5.1 4.7 3 41.1 1617|25 5 1850 16.31 7 4 3 27.69 1193
"""


class AmNetzteil(Motor):
    """Motor an der gemessenen Spannung statt an einer Zellenzahl."""
    volt = 0.0

    @property
    def spannung(self):
        return self.volt


def _tabelle():
    return [tuple(float(x) for x in q.split()) for zeile in MESSUNGEN.strip().splitlines() for q in zeile.split("|")]


def test_schub_und_strom_gegen_messungen():
    t, i = [], []
    for d, h, kv, volt, dp, st, bl, strom, schub in _tabelle():
        m = AmNetzteil("Messung", d, h, kv)
        object.__setattr__(m, "volt", volt)
        s = Luftschraube(None, 1.2, dp * ZOLL, st * ZOLL, int(bl), m)
        t.append(s.t0 / 9.80665 * 1000 / schub)
        i.append(float(m.strom(s.n0)) / strom)
    t, i = np.array(t), np.array(i)
    assert len(t) == 41
    assert abs(t.mean() - 1) < 0.05 and t.std() < 0.16 and 0.7 < t.min() and t.max() < 1.6
    assert abs(i.mean() - 1) < 0.08 and i.std() < 0.24


@pytest.mark.parametrize("text, d, h, kv, s", [
    ("2205 2300kV", 22, 5, 2300, 0), ("2205 2300 KV", 22, 5, 2300, 0), ("2205-2300kv", 22, 5, 2300, 0), ("EMAX RS2205S KV2300 4S", 22, 5, 2300, 4),
    ("T-Motor MN3508 KV700", 35, 8, 700, 0), ("2207,5 1950kV 6S", 22, 7.5, 1950, 6), ("F1404 3800KV", 14, 4, 3800, 0), ("2212 920", 22, 12, 920, 0)])
def test_motor_lesen(text, d, h, kv, s):
    m = motor_lesen(text)
    assert (m.stator_d, m.stator_h, m.kv, m.zellen) == (d, h, kv, s) and not m.aussenmass


def test_motor_lesen_aussenmasse():
    m = motor_lesen("D2836/8 1100KV 3S")
    assert m.aussenmass and m.zellen == 3 and 20 < m.stator_d < 24


@pytest.mark.parametrize("text, wort", [("", "Baugröße"), ("2300kV", "Baugröße"), ("2205", "kV-Wert"), ("Motor", "Baugröße")])
def test_motor_lesen_fehler(text, wort):
    with pytest.raises(ValueError, match=wort):
        motor_lesen(text)


@pytest.mark.parametrize("text, d, st, bl, zellen", [
    ("2205 2300kV", 5, 4.3, 3, 4), ("2207 1750kV", 5.1, 4.5, 3, 6), ("2212 920kV", 10, 4.5, 2, 4), ("1404 3800kV", 3, 2.5, 3, 4), ("0802 19000kV", 1.6, 1.2, 4, 1)])
def test_zellenzahl_angenommen(text, d, st, bl, zellen):
    m = zellen_waehlen(motor_lesen(text), d * ZOLL, st * ZOLL, bl)
    assert m.zellen == zellen and m.zellen_angenommen


def test_mehr_zellen_mehr_schub_und_ueberlast():
    a = [vollgas(motor_lesen(f"2205 2300kV {s}S"), 1.225, 5 * ZOLL, 4.3 * ZOLL, 3) for s in (3, 4, 6)]
    assert a[0].schub < a[1].schub < a[2].schub
    assert a[0].auslastung < 1 < a[2].auslastung


def test_luftschraube():
    """Propeller 10 x 4,7 Zoll: Messwerte liegen im Stand bei CT 0,09 bis 0,12, der Schub endet bei J 0,55 bis 0,7."""
    p = Luftschraube(10, 1.225, 0.254, 0.119)
    assert 0.085 < p.ct < 0.125 and 0.55 < p.j0 < 0.70
    v = np.linspace(0, p.j0 * p.n0 * p.d * 1.3, 40)
    s = p.verfuegbar(v)
    assert s[0] == pytest.approx(10) and (np.diff(s) <= 1e-9).all() and s[-1] < 0.05


def test_schub_mit_motor_faellt_mit_dem_tempo():
    m = motor_lesen("2205 2300kV 4S")
    p = Luftschraube(None, 1.225, 5 * ZOLL, 4.3 * ZOLL, 3, m)
    v = np.linspace(0, 60, 40)
    s = p.verfuegbar(v)
    assert s[0] == pytest.approx(p.t0, rel=1e-3) and (np.diff(s) <= 1e-9).all() and s[-1] < 0.35 * s[0]
