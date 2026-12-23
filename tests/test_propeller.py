"""Propeller als Scheiben, V-Leitwerke und Drehrichtungen. Aufruf: python -m pytest tests"""
import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [WURZEL, os.path.join(WURZEL, "tools")]

import beispiele_erzeugen as bau  # noqa: E402
from OCP.gp import gp_Dir  # noqa: E402
from windkanal.kern import aero, bewertung, drohne, geometrie, propeller, simulation, step_lader  # noqa: E402
from windkanal.kern.erkennen import DROHNE, FLUGZEUG, erkenne  # noqa: E402

BSP = os.path.join(WURZEL, "beispiele")
VORN, UNTEN = "+X", "-Z"


@pytest.fixture
def lade(tmp_path, monkeypatch):
    """Baut aus einzelnen Körpern eine STEP-Datei und liest sie wieder ein, die Nase zeigt danach nach +X."""
    monkeypatch.setattr(bau, "ZIEL", str(tmp_path))

    def tu(teile, gedreht=True):
        bau.speichern(teile, "probe", [(gp_Dir(0, 0, 1), 180)] if gedreht else ())
        return step_lader.lade_step(str(tmp_path / "probe.stp"))
    return tu


def beispiel(name):
    return step_lader.lade_step(os.path.join(BSP, name + ".stp"))


def rumpf():
    return bau.loft([bau.ellipse(x, z, b, h) for x, z, b, h in (
        (0, 0, 30, 30), (25, 0, 62, 62), (90, 0, 90, 95), (250, 5, 104, 118), (430, 5, 104, 120), (620, 8, 78, 86),
        (850, 11, 44, 46), (1090, 14, 20, 22))], glatt=True)


def flugzeug(m, **kw):
    return geometrie.analysiere(m, VORN, UNTEN, propeller=propeller.am_flugzeug_suchen(m, geometrie.ACHSEN[VORN]), **kw)


# ----------------------------------------------------------------- Scheiben am Quadrocopter
def test_quadro_mit_scheiben():
    m, lage, art = erkenne(beispiel("Quadro-Scheiben"))
    assert art == DROHNE and lage == ("-X", "-Z")
    f = drohne.analysiere(m, *lage)
    assert all(r.scheibe and r.radius == pytest.approx(0.0635, abs=5e-4) for r in f.rotoren)
    # ohne Markierung stehen die Scheiben als massive Teile im Wind und wiegen beim Schwerpunkt mit
    ohne = drohne.analysiere(m, *lage, marken=[])
    assert ohne.cwa[-1] > 1.5 * f.cwa[-1] and ohne.volumen > 1.2 * f.volumen


def test_scheiben_mit_dem_motor_verschmolzen(lade):
    a, teile = 81.3, [bau.quader(150, 40, 3), bau.runden(bau.quader(84, 32, 24, -14, 0, 3.4), 7)]
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        arm = bau.quader(100, 15, 5, 66, 0, 0)
        mot = bau.BRepAlgoAPI_Fuse(bau.zylinder(14, 17, sx * a, sy * a, 5), bau.zylinder(3, 8, sx * a, sy * a, 22)).Shape()
        teile += [bau.drehen(arm, gp_Dir(0, 0, 1), math.degrees(math.atan2(sy, sx))),
                  bau.BRepAlgoAPI_Fuse(mot, bau.zylinder(63.5, 2, sx * a, sy * a, 25)).Shape()]
    roh = lade(teile, False)
    m, lage, art = erkenne(roh)
    assert art == DROHNE and m.anzahl_koerper == roh.anzahl_koerper + 4
    f = drohne.analysiere(m, *lage)
    assert all(r.scheibe and r.radius == pytest.approx(0.0635, abs=5e-4) for r in f.rotoren)
    assert m.volumen.sum() == pytest.approx(roh.volumen.sum(), rel=0.01)                  # beim Trennen geht nichts verloren


# ----------------------------------------------------------------- Drehrichtungen
@pytest.mark.parametrize("sinne", [(1, 1, 1, 1), (-1, -1, -1, -1), (1, 1, 1, -1), (1, -1, -1, 1), (-1, 1, 1, -1)])
def test_nie_alle_propeller_in_dieselbe_richtung(lade, sinne):
    a, teile = 81.3, [bau.quader(150, 40, 3), bau.runden(bau.quader(84, 32, 24, -14, 0, 3.4), 7)]
    for (sx, sy), s in zip(((-1, -1), (-1, 1), (1, -1), (1, 1)), sinne):
        teile += [bau.drehen(bau.quader(100, 15, 5, 66, 0, 0), gp_Dir(0, 0, 1), math.degrees(math.atan2(sy, sx))),
                  bau.zylinder(14, 17, sx * a, sy * a, 5), bau.propeller(63.5, 109, 3, sx * a, sy * a, 27, s, 15 + 30 * (sx > 0))]
    f = drohne.analysiere(lade(teile, False), "-X", "-Z")
    mitte = np.mean([r.mitte for r in f.rotoren], 0)
    d = {tuple(np.sign(r.mitte - mitte)[:2].astype(int).tolist()): r.drehsinn for r in f.rotoren}
    assert sum(d.values()) == 0
    assert d[-1, -1] == d[1, 1] == -d[-1, 1] == -d[1, -1]                                  # gegenüberliegende gleich, Nachbarn gegenläufig
    gleich = len(set(sinne)) == 1
    assert sum(r.spiegeln for r in f.rotoren) == (2 if gleich else 1 if sum(sinne) else 0)
    e = bewertung.bewerte(drohne.rechne(f, aero.Vorgaben(0.55)))
    p = next(p for p in e.punkte if p.titel == "Drehrichtung")
    assert p.status == (bewertung.INFO if sum(sinne) else bewertung.GUT)


def test_drehrichtung_waehlbar():
    m, lage, _ = erkenne(beispiel("Quadro-Scheiben"))
    for wahl in (1, -1):
        r = drohne.analysiere(m, *lage, vorn_rechts=wahl).rotoren
        vr = min(r, key=lambda r: r.mitte[0] - r.mitte[1])
        assert vr.drehsinn == wahl and sum(q.drehsinn for q in r) == 0


# ----------------------------------------------------------------- Scheiben am Flugzeug
def test_scheibe_am_flugzeug_macht_keinen_widerstand():
    m, lage, art = erkenne(beispiel("V-Leitwerk-1400"))
    assert art == FLUGZEUG and lage == (VORN, UNTEN)
    marken = propeller.am_flugzeug_suchen(m, geometrie.ACHSEN[VORN])
    assert len(marken) == 1
    f, v = geometrie.analysiere(m, *lage, propeller=marken), aero.Vorgaben(1.2)
    r, = f.rotoren
    assert r.scheibe and r.radius == pytest.approx(0.127, abs=5e-4) and np.allclose(r.achse, [-1, 0, 0])
    ohne = geometrie.analysiere(propeller.ohne(m, marken), *lage)
    assert aero.rechne(f, v).cw_reise == pytest.approx(aero.rechne(ohne, v).cw_reise, rel=1e-6)
    assert aero.rechne(geometrie.analysiere(m, *lage), v).cw_reise > 1.5 * aero.rechne(f, v).cw_reise      # als massives Teil bremst sie
    assert geometrie.analysiere(m, *lage, propeller=marken, durchmesser=0.2032).rotoren[0].radius == pytest.approx(0.1016)


def test_scheibe_mit_dem_rumpf_verschmolzen_und_angeklickt(lade):
    r = bau.BRepAlgoAPI_Fuse(rumpf(), bau.propellerscheibe(4, 0, dicke=24)).Shape()
    r = bau.BRepAlgoAPI_Fuse(r, bau.propellerscheibe(127, -8)).Shape()
    roh = lade([bau.beidseitig(bau._v_fluegel), bau.v_haelfte(37, 1, 155, 100, 290, 940, 16), bau.v_haelfte(37, -1, 155, 100, 290, 940, 16), r])
    m, lage, art = erkenne(roh)
    assert art == FLUGZEUG and lage == (VORN, UNTEN) and m.anzahl_koerper == roh.anzahl_koerper + 1
    assert len(propeller.am_flugzeug_suchen(m, geometrie.ACHSEN[VORN])) == 1
    m2, koerper, fehler = propeller.anklicken(roh, np.array([9.5, 60.0, 50.0]), np.array([1.0, 0, 0]))
    assert not fehler and len(koerper) == 1 and m2.anzahl_koerper == roh.anzahl_koerper + 1
    for punkt in ([-400.0, 300.0, 95.0], [-300.0, 0.0, 64.0]):                               # Flügel und Rumpf sind keine Propeller
        m2, koerper, fehler = propeller.anklicken(roh, np.array(punkt), np.array([1.0, 0, 0]))
        assert fehler and not koerper


@pytest.mark.parametrize("name", ["Trainer-1400", "Nurfluegler-1200"])
def test_kein_propeller_wo_keiner_ist(name):
    m = beispiel(name)
    m2, _, art = erkenne(m)
    assert m2 is m and art == FLUGZEUG and propeller.am_flugzeug_suchen(m) == []


def test_propellerstrahl():
    """Hinter der Scheibe ist die Luft in der 3D-Simulation etwa so viel schneller, wie es die Strahltheorie sagt."""
    m, lage, _ = erkenne(beispiel("V-Leitwerk-1400"))
    e = aero.rechne(flugzeug(m), aero.Vorgaben(1.2))
    r, u = e.f.rotoren[0], []
    for rotoren in ([r], []):
        e.f.rotoren = rotoren
        s = simulation.simuliere(e, simulation.REISE, 2.5e5, bilder=6)
        i = np.rint((r.mitte + [r.radius, 0.6 * r.radius, 0.0] - s.urspr) / s.dx).astype(int)
        u.append(float(s.u[0][tuple(i)]))
    e.f.rotoren = [r]
    w = simulation.Wirkscheiben(e, s.v, s.alpha).w
    assert 0.02 < w < 0.1 and 1.0 * w < u[0] - u[1] < 3.5 * w


# ----------------------------------------------------------------- lose Flächen und Verwechslungen
def lose(m, koerper):
    """Dasselbe Modell, aber die genannten Körper liegen nur noch als einzelne Flächen vor."""
    bleibt = np.setdiff1d(np.arange(m.anzahl_koerper), koerper)
    nr = np.full(m.anzahl_koerper, -1)
    nr[bleibt] = np.arange(len(bleibt))
    return replace(m, koerper=nr[m.koerper].astype(np.int32), volumen=m.volumen[bleibt], schwerpunkte=m.schwerpunkte[bleibt])


def test_einzelne_flaeche_stoert_den_quadrocopter_nicht():
    """In 1.5.0 und 1.5.1 brach das Laden ab, sobald eine einzige Fläche zu keinem Körper gehörte (z. B. ein Aufdruck)."""
    m = beispiel("Quadro-230")
    fleck = np.array([[[0, 0, 40], [5, 0, 40], [0, 5, 40]]], m.dreiecke.dtype)
    m2 = replace(m, dreiecke=np.concatenate([m.dreiecke, fleck]), koerper=np.append(m.koerper, -1).astype(np.int32))
    assert erkenne(m2)[1:] == erkenne(m)[1:] == (("-X", "-Z"), DROHNE)


@pytest.mark.parametrize("name,art", [("Quadro-Scheiben", DROHNE), ("Quadro-230", DROHNE), ("Doppelrumpf-1400", FLUGZEUG)])
def test_dateien_nur_aus_flaechen(name, art):
    """Ohne einen einzigen Volumenkörper werden Lage und Propeller trotzdem gefunden."""
    m = beispiel(name)
    q, lage, typ = erkenne(lose(m, np.arange(m.anzahl_koerper)))
    assert (lage, typ) == erkenne(m)[1:] and typ == art
    if art == DROHNE:
        assert drohne.analysiere(q, *lage).quelle.startswith("Propeller")
    else:
        assert len(propeller.am_flugzeug_suchen(q, geometrie.ACHSEN[lage[0]])) == 1


@pytest.mark.parametrize("profil", ["0012", "2412"])
def test_fluegel_mit_bohrloch_ist_kein_propeller(lade, profil):
    """Ein einteiliger Flügel mit Schraubenloch in der Mitte sah aus wie ein Propeller mit zwei Blättern auf einer Motorachse."""
    def halb(s):
        return [bau.profil_draht(profil, 210, 300, 0, 62, 1.5), bau.profil_draht(profil, 130, 320, s * 520, 75, 0.0)]
    fluegel = bau.BRepAlgoAPI_Cut(bau.beidseitig(halb), bau.zylinder(3, 200, 385, 0, 0)).Shape()
    leitwerk = [bau.v_haelfte(g, s, 150, 95, 230, 950, 16) for g in (38,) for s in (1, -1)]
    m, lage, art = erkenne(lade([fluegel, rumpf(), *leitwerk, bau.propellerscheibe(100, -8)]))
    assert art == FLUGZEUG and lage == (VORN, UNTEN)
    assert [propeller.vermessen(m.dreiecke, m.koerper, m.anzahl_koerper)[k].voll for k in propeller.am_flugzeug_suchen(m)] == [True]


def test_scheibe_vor_dickem_rumpf(lade):
    dick = bau.loft([bau.ellipse(x, 0, d, d) for x, d in ((0, 72), (15, 84), (60, 94), (250, 112), (430, 115), (850, 46), (1090, 22))], glatt=True)
    m, lage, art = erkenne(lade([bau.beidseitig(bau._v_fluegel), dick, bau.v_haelfte(37, 1, 155, 100, 290, 940, 16),
                                 bau.v_haelfte(37, -1, 155, 100, 290, 940, 16), bau.propellerscheibe(62, -5)]))
    assert lage == (VORN, UNTEN) and len(propeller.am_flugzeug_suchen(m, geometrie.ACHSEN[VORN])) == 1


def test_verstaendliche_meldung_bei_querer_lage():
    f = geometrie.analysiere(beispiel("Trainer-1400"), "+Y", "-Z")
    with pytest.raises(aero.RechenFehler, match="Vorne"):
        aero.rechne(f, aero.Vorgaben(1.2))


# ----------------------------------------------------------------- V-Leitwerk
@pytest.mark.parametrize("grad", [30, 45, -30, -45])
def test_v_leitwerk_nach_oben_und_unten(lade, grad):
    m = lade([bau.beidseitig(bau._v_fluegel), rumpf()] + [bau.v_haelfte(grad, s, 150, 95, 270, 950, 16) for s in (1, -1)])
    assert erkenne(m)[1:] == ((VORN, UNTEN), FLUGZEUG)
    f = geometrie.analysiere(m, VORN, UNTEN)
    v = [x for x in f.flaechen if x.rolle == "vleit"]
    assert len(v) == 2 and {x.seite for x in v} == {1, -1}
    assert f.v_leitwerk == pytest.approx(grad, abs=1.5)
    assert not [x for x in f.flaechen if x.rolle in ("hoehe", "seite")]
    echt = sum(x.flaeche / math.cos(math.radians(grad)) for x in v)
    assert echt == pytest.approx(2 * 0.27 * 0.1225, rel=0.15)                                # Rumpf verdeckt einen kleinen Teil


def test_kleines_v_leitwerk_an_schlankem_flugzeug(lade):
    """Die Schnitte einer dünnen, schrägen Fläche überdecken sich kaum. Früher ging das Leitwerk dabei verloren."""
    def fluegel(s):
        return [bau.profil_draht("4409", 95, 260, 0, 10, 2.0), bau.profil_draht("4409", 75, 265, s * 1030, 60, 0.0)]
    m = lade([bau.beidseitig(fluegel), rumpf()] + [bau.v_haelfte(-42, s, 60, 42, 170, 985, 14) for s in (1, -1)])
    f = geometrie.analysiere(m, VORN, UNTEN)
    assert f.v_leitwerk == pytest.approx(-42, abs=2)


def test_steiles_v_leitwerk_wirkt_mehr_zur_seite(lade):
    e = {}
    for grad in (30, 50):
        m = lade([bau.beidseitig(bau._v_fluegel), rumpf()] + [bau.v_haelfte(grad, s, 150, 95, 270, 950, 16) for s in (1, -1)])
        e[grad] = aero.rechne(geometrie.analysiere(m, VORN, UNTEN), aero.Vorgaben(1.2))
    assert e[50].cn_beta > 1.8 * e[30].cn_beta and e[50].x_np < e[30].x_np
    assert e[30].v_hlw / e[50].v_hlw == pytest.approx((math.cos(math.radians(30)) / math.cos(math.radians(50)))**2, rel=0.12)


def test_doppelrumpf_mit_umgekehrtem_v():
    m, lage, art = erkenne(beispiel("Doppelrumpf-1400"))
    assert (lage, art) == ((VORN, UNTEN), FLUGZEUG)
    f = flugzeug(m)
    assert f.v_leitwerk == pytest.approx(-42, abs=1.5) and len(f.rotoren) == 1 and f.rotoren[0].mitte[0] == pytest.approx(0.53, abs=0.003)
    assert f.fluegelflaeche == pytest.approx(0.287, abs=0.008)                               # Mittelteil zählt trotz der Träger nur einmal
    assert bewertung.bewerte(aero.rechne(f, aero.Vorgaben(1.3))).urteil == "FLUGTAUGLICH"
