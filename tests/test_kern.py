"""Prüft die Rechenverfahren gegen bekannte Werte. Aufruf: python -m pytest tests"""
import os
import sys

import numpy as np
import pytest

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)

from windkanal.kern import aero, bewertung, drohne, geometrie, profil, step_lader, vlm, voxel  # noqa: E402
from windkanal.kern.antrieb import Luftschraube  # noqa: E402

BSP = os.path.join(WURZEL, "beispiele")


def naca(code, n=60, te=0.002):
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    d = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4) + x * te / 2
    w = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2)) if m else 0 * x
    return x, w + d, w - d


def rechteck(b, c, n=18, ellipse=False):
    st = []
    for s in (1, -1):
        t = np.linspace(0, 1, n + 1)
        t = 0.35 * t + 0.65 * np.sin(t * np.pi / 2)
        for i in range(n):
            ti = [c * np.sqrt(max(1 - q**2, 1e-4)) if ellipse else c for q in t[i:i + 2]]
            na = np.array([[-0.25 * k, s * q * b / 2, 0] for k, q in zip(ti, t[i:i + 2])])
            en = np.array([[0.75 * k, s * q * b / 2, 0] for k, q in zip(ti, t[i:i + 2])])
            st.append(vlm.Streifen(0, "fluegel", s, False, False, na, en, float(np.mean(ti)), abs(na[1, 1] - na[0, 1]), 0.0,
                                   0 * vlm.XP, np.zeros(18), 0.12, 0, 0.0))
    return st


@pytest.mark.parametrize("code,re,ca0,camax,cw0", [
    ("0012", 1e6, 0.0, (1.25, 1.55), (0.0045, 0.0065)),      # XFOIL/Messung: ca_max ~1,4, cw0 ~0,0055
    ("2412", 3e6, 0.25, (1.55, 1.85), (0.0045, 0.0065)),     # Abbott/von Doenhoff: ca_max ~1,7
])
def test_profilpolaren(code, re, ca0, camax, cw0):
    p = profil.polaren(profil.kulfan_anpassen(*naca(code))[None], np.array([re]))[0]
    i = int(np.argmin(abs(p.alpha)))
    assert abs(p.cl[i] - ca0) < 0.04
    assert camax[0] < p.cl_max < camax[1]
    assert cw0[0] < p.cd[i] < cw0[1]


def test_wirbelgitter_ellipse():
    """Elliptischer Flügel: e = 1 und ca-Anstieg nach Prandtl."""
    st = rechteck(8, 1, ellipse=True)
    g = vlm.Gitter(st, 8)
    s = np.pi * 2
    u = g.anstroemung(4)
    k = g.kraefte(g.gamma(u), u, np.zeros(3), s, 1, 8)
    ar = 64 / s
    assert abs(k["CL"] ** 2 / (np.pi * ar * k["CDi"]) - 1) < 0.01
    assert abs(k["CL"] / np.radians(4) / (2 * np.pi / (1 + 2 / ar)) - 1) < 0.05


def test_wirbelgitter_rechteck():
    """Rechteckflügel Streckung 6: Traglinien-/Tragflächentheorie 4,2 bis 4,35 je rad."""
    g = vlm.Gitter(rechteck(6, 1), 6)
    u = g.anstroemung(4)
    k = g.kraefte(g.gamma(u), u, np.zeros(3), 6, 1, 6)
    assert 4.15 < k["CL"] / np.radians(4) < 4.4


def test_raster_volumen():
    m = step_lader.lade_step(os.path.join(BSP, "Nurfluegler-1200.stp"))
    lo, hi = m.grenzen
    dx = 4.0
    fest, _ = voxel.rastern(m.dreiecke, lo - 3 * dx, dx, np.ceil((hi - lo) / dx).astype(int) + 7)
    assert abs(fest.sum() * dx**3 / m.volumen.sum() - 1) < 0.05


@pytest.mark.parametrize("name,lage", [("Trainer-1400", ("+X", "-Z")), ("Sorgenkind-960", ("+Y", "+X")),
                                       ("Nurfluegler-1200", ("-X", "-Z"))])
def test_lage_wird_erkannt(name, lage):
    m = step_lader.lade_step(os.path.join(BSP, name + ".stp"))
    assert geometrie.lage_vorschlagen(m) == lage


def test_trainer_geometrie_und_urteil():
    m = step_lader.lade_step(os.path.join(BSP, "Trainer-1400.stp"))
    f = geometrie.analysiere(m, "+X", "-Z")
    fl = f.rolle("fluegel")[0]
    assert abs(f.spannweite - 1.4) < 1e-6
    assert abs(fl.schnitte[0].tiefe - 0.230) < 0.002 and abs(fl.schnitte[0].einstellwinkel - 2.0) < 0.1
    assert abs(fl.schnitte[0].dicke - 0.12) < 0.004
    gut = bewertung.bewerte(aero.rechne(f, aero.Vorgaben(1.4)))
    assert gut.status == "gut" and gut.nutzlast_max > 0
    schwer = bewertung.bewerte(aero.rechne(f, aero.Vorgaben(6.0)))
    assert schwer.status == "kritisch" and schwer.nutzlast_max < 0
    hinten = bewertung.bewerte(aero.rechne(f, aero.Vorgaben(1.4, schwerpunkt=0.47)))
    assert any(p.titel == "Längsstabilität" and p.status == "kritisch" for p in hinten.punkte)


def test_schwaechen_des_sorgenkinds():
    m = step_lader.lade_step(os.path.join(BSP, "Sorgenkind-960.stp"))
    f = geometrie.analysiere(m, "+Y", "+X")
    b = bewertung.bewerte(aero.rechne(f, aero.Vorgaben(1.1)))
    titel = " ".join(s.titel for s in b.schwachstellen).lower()
    for wort in ("höhenleitwerk zu klein", "seitenleitwerk zu klein", "abriss beginnt außen", "hinterkante", "zugespitzt", "rumpfnase"):
        assert wort in titel, wort


def test_falsche_lage_wird_abgelehnt():
    with pytest.raises(ValueError):
        geometrie.drehmatrix((1, 0, 0), (-1, 0, 0))


# ------------------------------------------------------------------------------ Höchstgeschwindigkeit
def test_hoechstgeschwindigkeit_flugzeug():
    """Bei der Höchstgeschwindigkeit halten sich Schub und Widerstand die Waage; mehr Schub macht schneller."""
    m = step_lader.lade_step(os.path.join(BSP, "Trainer-1400.stp"))
    f = geometrie.analysiere(m, "+X", "-Z")
    v = []
    for kg in (0.5, 1.0, 2.0):
        e = aero.rechne(f, aero.Vorgaben(1.4, schub=kg * aero.G))
        w = np.array([e.v_max])
        assert abs(aero._schub(e, w)[0] / aero.widerstand(e, w)[0] - 1) < 0.03
        assert e.v_max_bereich[0] < e.v_max < e.v_max_bereich[1]
        v.append(e.v_max)
    assert v[0] < v[1] < v[2]
    e = aero.rechne(f, aero.Vorgaben(1.4))
    assert e.schub_angenommen and abs(e.schub_max / (1.4 * aero.G) - 0.5) < 1e-9
    e = aero.rechne(f, aero.Vorgaben(1.4, schub=0.05 * aero.G))
    assert e.v_max == 0 and bewertung.bewerte(e).status == "kritisch"


# --------------------------------------------------------------------------------------- Quadrocopter
def test_luftschraube():
    """Propeller 10 x 4,7 Zoll: Messwerte liegen im Stand bei CT 0,10 bis 0,12, der Schub endet bei J 0,55 bis 0,7."""
    p = Luftschraube(10, 1.225, 0.254, 0.119)
    assert 0.10 < p.ct < 0.125 and 0.55 < p.j0 < 0.70
    assert abs(p.verfuegbar(0.0) - 10) < 1e-6 and p.verfuegbar(1.2 * p.n0 * p.d * p.j0) == 0
    # Strahltheorie im Schweben: v_i = Wurzel(T / (2 rho A))
    assert abs(p.induziert(10, 0, 0) - np.sqrt(10 / (2 * 1.225 * p.a))) < 1e-3


@pytest.mark.parametrize("name,ab,rad", [("Quadro-230", 0.0813, 0.0635), ("Quadro-Sorgenkind", 0.105, None)])
def test_motoren_werden_gefunden(name, ab, rad):
    m = step_lader.lade_step(os.path.join(BSP, name + ".stp"))
    lage = drohne.lage_vorschlagen(m)
    assert lage is not None and lage[1] == ("-Z" if name == "Quadro-230" else "-X")
    f = drohne.analysiere(m, *lage)
    p = np.array([r.mitte[:2] for r in f.rotoren])
    assert np.allclose(np.abs(p), ab, atol=0.001) and len({tuple(q) for q in np.sign(p)}) == 4
    if rad:
        assert all(abs(r.radius - rad) < 0.002 and abs(r.steigung - 0.109) < 0.006 for r in f.rotoren)


@pytest.mark.parametrize("name", ["Trainer-1400", "Sorgenkind-960", "Nurfluegler-1200"])
def test_flugzeug_ist_kein_quadrocopter(name):
    assert drohne.lage_vorschlagen(step_lader.lade_step(os.path.join(BSP, name + ".stp"))) is None


def test_quadrocopter_flug():
    m = step_lader.lade_step(os.path.join(BSP, "Quadro-230.stp"))
    f = drohne.analysiere(m, "-X", "-Z")
    e = drohne.rechne(f, aero.Vorgaben(0.62, schub=5 * aero.G))
    W = 0.62 * aero.G
    # Kräftegleichgewicht senkrecht bei halber Höchstgeschwindigkeit
    i = int(np.argmin(abs(e.v_reihe - 0.5 * e.v_max)))
    th = np.radians(e.neigung[i])
    q = 0.5 * 1.225 * e.v_reihe[i] ** 2
    x, z = drohne.schraeg(th)
    H = e.anteile[i, 2] / np.cos(th)
    hoch = e.schub[i] * np.cos(th) - q * z * f.cwa[2] * np.cos(th) + (q * x * f.cwa[0] + H) * np.sin(th)
    assert abs(hoch / W - 1) < 0.01
    assert 130 < e.v_max * 3.6 < 210                                 # übliche 5-Zoll-Copter: 140 bis 190 km/h
    assert abs(e.motorlast.sum() - 1) < 1e-9
    b = bewertung.bewerte(e)
    assert b.status == "gut" and b.nutzlast_max > b.nutzlast_empf > 0
    lahm = drohne.rechne(f, aero.Vorgaben(0.62, schub=0.6 * aero.G))
    assert lahm.v_max == 0 and bewertung.bewerte(lahm).status == "kritisch"
    schief = drohne.rechne(f, aero.Vorgaben(0.62, schub=5 * aero.G, schwerpunkt=0.05))
    assert any(p.titel == "Schwerpunkt" and p.status == "kritisch" for p in bewertung.bewerte(schief).punkte)
    begrenzt = drohne.rechne(f, aero.Vorgaben(0.62, schub=5 * aero.G, neigung_max=25))
    assert begrenzt.v_max < 0.8 * e.v_max and "Neigung" in begrenzt.grenze_text


def test_schwaechen_des_quadro_sorgenkinds():
    m = step_lader.lade_step(os.path.join(BSP, "Quadro-Sorgenkind.stp"))
    f = drohne.analysiere(m, *drohne.lage_vorschlagen(m))
    # angenommene Propeller passen in den freien Raum
    assert all(0.05 < r.radius < 0.09 for r in f.rotoren) and not any(r.beruehrt for r in f.rotoren)
    f = drohne.analysiere(m, *drohne.lage_vorschlagen(m), durchmesser=0.178)
    b = bewertung.bewerte(drohne.rechne(f, aero.Vorgaben(1.9, schub=2.6 * aero.G)))
    titel = " ".join(s.titel for s in b.schwachstellen).lower()
    for wort in ("zu wenig schub", "schlägt am rahmen", "breite arme", "kantiger rahmen"):
        assert wort in titel, wort
