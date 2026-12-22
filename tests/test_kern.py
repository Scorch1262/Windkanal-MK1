"""Prüft die Rechenverfahren gegen bekannte Werte. Aufruf: python -m pytest tests"""
import os
import sys

import numpy as np
import pytest

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)

from windkanal.kern import aero, bewertung, geometrie, profil, step_lader, vlm, voxel  # noqa: E402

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
