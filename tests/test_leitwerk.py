"""Strömung an allen Teilen zeigen, Leitwerk von Hand auswählen. Aufruf: python -m pytest tests"""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [WURZEL, os.path.join(WURZEL, "tools")]

import beispiele_erzeugen as bau  # noqa: E402
from OCP.gp import gp_Dir  # noqa: E402
from windkanal.kern import aero, anzeigenetz, aussen, bericht, bewertung, geometrie, leitwerk, oberflaeche, simulation, step_lader  # noqa: E402
from windkanal.kern.erkennen import erkenne  # noqa: E402

BSP = os.path.join(WURZEL, "beispiele")


def beispiel(name):
    return step_lader.lade_step(os.path.join(BSP, name + ".stp"))


def rumpf():
    return bau.loft([bau.ellipse(x, z, b, h) for x, z, b, h in (
        (0, 0, 30, 30), (25, 0, 62, 62), (90, 0, 90, 95), (250, 5, 104, 118), (430, 5, 104, 120), (620, 8, 78, 86),
        (850, 11, 44, 46), (1090, 14, 20, 22))], glatt=True)


def liegend(b, innen, aussen, x, z):
    return bau.beidseitig(lambda s: [bau.profil_draht("0009", innen, x, 0, z, -0.5), bau.profil_draht("0009", aussen, x + 10, s * b, z, -0.5)])


def stehend(h, unten, oben, x, z, y=0):
    return bau.schieben(bau.loft([bau.profil_draht("0009", unten, x, 0, z, 0, True), bau.profil_draht("0009", oben, x + 10, 0, z + h, 0, True)]), 0, y, 0)


@pytest.fixture
def flieger(tmp_path, monkeypatch):
    """Flügel und Rumpf mit dem angegebenen Leitwerk. Liefert (Modell, Dreiecke flugzeugfest, gefundene Flächen, Baulänge, Drehung, Verschiebung)."""
    monkeypatch.setattr(bau, "ZIEL", str(tmp_path))

    def tu(*teile, umbau=lambda m: m):
        bau.speichern([bau.beidseitig(bau._v_fluegel), rumpf(), *teile], "probe", [(gp_Dir(0, 0, 1), 180)])
        m = aussen.lose_ausrichten(umbau(step_lader.lade_step(str(tmp_path / "probe.stp"))))
        R = geometrie.drehmatrix(geometrie.ACHSEN["+X"], geometrie.ACHSEN["-Z"])
        t = m.dreiecke @ R.T * 0.001
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        v = np.array([-lo[0], -(lo[1] + hi[1]) / 2, 0])
        t = t + v
        return m, t, geometrie.flaechen_suchen(t), float(hi[0] - lo[0]), R, v
    return tu


def auf(t, x, y, z):
    """Stelle auf der Oberfläche in der Nähe des Punkts [mm]."""
    p = leitwerk.nah_an(t, np.array([x, y, z]) / 1000, 0.02)
    assert p is not None
    return p


def rollen(fl):
    return sorted(f.rolle for f in fl if f.von_hand)


# --------------------------------------------------------------------- Strömung am ganzen Flugzeug
def test_faeden_auch_am_fluegel_wenn_viele_feine_teile_im_rumpf_stecken():
    """Ab 1.4.0 blieb für grob gezeichnete Flügel kein Netz übrig, die Bahnen lagen dann nur am Rumpf und unsichtbar auf der Elektronik."""
    fluegel = np.array([[(0, -700, 0), (200, -700, 0), (200, 700, 0)], [(0, -700, 0), (200, 700, 0), (0, 700, 0)]], float)
    platte = np.concatenate([fluegel + [0, 0, 12], fluegel[:, ::-1]])
    rng = np.random.default_rng(1)
    innen = rng.random((40_000, 1, 3)) * [100, 40, 8] + [50, -20, 2] + rng.random((40_000, 3, 3)) * 0.6
    n = anzeigenetz.aufbereiten(np.concatenate([platte, innen]) * 0.001, dazu=20_000)
    assert (np.abs(n.punkte[:, 1]) > 0.1).sum() > 2000
    assert (np.abs(n.haut[:, 1]) > 0.1).mean() > 0.8
    drin = (n.haut[:, 2] > 0.0005) & (n.haut[:, 2] < 0.0115) & (n.haut[:, 0] > 0.001) & (n.haut[:, 0] < 0.199) & (np.abs(n.haut[:, 1]) < 0.699)
    assert drin.mean() < 0.01                                                         # nichts von der Elektronik im Inneren
    np.testing.assert_allclose(np.abs(n.haut_n[np.abs(n.haut[:, 1]) > 0.1, 2]), 1, atol=1e-6)


def test_lose_flaechen_zeigen_nach_aussen():
    m = beispiel("Trainer-1400")
    n = lambda q: np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])                    # noqa: E731
    fl = np.linalg.norm(n(m.dreiecke), axis=1)
    lose = np.isin(m.koerper, (0, 1))
    oben = lose & (n(m.dreiecke)[:, 2] > 0)
    falsch = m.dreiecke.copy()
    falsch[oben] = falsch[oben][:, ::-1]
    q = aussen.lose_ausrichten(replace(m, dreiecke=falsch, koerper=np.where(lose, -1, m.koerper).astype(np.int32)))
    gleich = (n(q.dreiecke) * n(m.dreiecke)).sum(1) > 0
    assert fl[gleich].sum() / fl.sum() > 0.995
    assert aussen.lose_ausrichten(m) is m


def test_stroemung_am_fluegel_eines_flugzeugs_mit_propeller():
    """Ab 1.5.0 begannen die Luftfäden eines Flugzeugs mit erkanntem Propeller nur noch am Rumpf."""
    pytest.importorskip("PySide6")
    from windkanal.ui.ansicht3d import Ansicht3D
    from windkanal.kern import propeller
    m, lage, _ = erkenne(beispiel("V-Leitwerk-1400"))
    mk = propeller.am_flugzeug_suchen(m, geometrie.ACHSEN[lage[0]])
    f = geometrie.analysiere(m, *lage, propeller=mk)
    assert len(f.rotoren) == 1
    e = aero.rechne(f, aero.Vorgaben(1.2))

    class Bild:                                                                      # nur, was die Saat braucht, ohne Fenster
        drohne, _ziele = Ansicht3D.drohne, Ansicht3D._ziele
    a = Bild()
    a.fz, a.erg, a.rotoren, a.eingang = f, e, f.rotoren, (None, None, None, anzeigenetz.aufbereiten(f.dreiecke))
    a._ziele()
    y = np.abs(a._ziel[:, 1])
    assert not a.drohne and (y > 0.15).sum() > 300 and y.max() > 0.65
    leit = f.rolle("vleit")[0].x_viertel
    assert (a._ziel[:, 0] > leit - 0.1).sum() > 60


def test_bahnen_auf_fluegel_und_rumpf():
    m = beispiel("Trainer-1400")
    f = geometrie.analysiere(m, "+X", "-Z")
    e = aero.rechne(f, aero.Vorgaben(1.2))
    s = simulation.simuliere(e, simulation.REISE, 1.5e5, bilder=4)
    n = anzeigenetz.aufbereiten(f.dreiecke)
    ln, _, gut = oberflaeche.oberflaechenbahnen(n.haut, n.haut_n, s, 600, 0.15)
    y = np.abs(ln[gut.sum(1) > 5][:, 0, 1])
    assert len(y) > 400 and (y > 0.1).mean() > 0.4


# ------------------------------------------------------------------------------- Leitwerk anklicken
def test_kleines_leitwerk_anklicken(flieger):
    m, t, fl, lang, R, v = flieger(liegend(45, 45, 40, 1030, 14), stehend(45, 45, 35, 1035, 14))
    assert not [f for f in fl if f.rolle in leitwerk.ROLLEN]
    a, b = auf(t, 1050, 30, 16), auf(t, 1052, 4, 40)
    _, neu, q, text, gut = leitwerk.klick(t, fl, [], a, leitwerk.AUTO, lang)
    assert gut and neu and rollen(q) == ["hoehe", "hoehe"] and text == "Höhenleitwerk markiert"
    _, neu, q, text, gut = leitwerk.klick(t, fl, [(a, leitwerk.AUTO)], b, leitwerk.AUTO, lang)
    assert gut and neu and rollen(q) == ["hoehe", "hoehe", "seite"]
    # die Analyse rechnet damit
    marken = [leitwerk.Marke(R.T @ (p - v) / 0.001, leitwerk.AUTO) for p in (a, b)]
    f = geometrie.analysiere(m, "+X", "-Z", leitwerk=marken)
    ohne = geometrie.analysiere(m, "+X", "-Z")
    assert rollen(f.flaechen) == ["hoehe", "hoehe", "seite"]
    e, e0 = (aero.rechne(q, aero.Vorgaben(1.2)) for q in (f, ohne))
    assert e.v_hlw > 0 == e0.v_hlw and e.x_np > e0.x_np and e.cn_beta > e0.cn_beta
    k = {x[1]: x[2] for x in bericht.kennwerte(e, bewertung.bewerte(e))}
    assert k["Leitwerk"] == "Höhenleitwerk (im Modell angeklickt), Seitenleitwerk (im Modell angeklickt)"
    # anderer Maßstab: dieselben Marken gelten weiter
    assert rollen(geometrie.analysiere(m, "+X", "-Z", 2.0, leitwerk=marken).flaechen) == ["hoehe", "hoehe", "seite"]


def test_zweiter_klick_hebt_auf(flieger):
    _, t, fl, lang, *_ = flieger(liegend(45, 45, 40, 1030, 14))
    a, b = auf(t, 1050, 30, 16), auf(t, 1050, -25, 16)
    bleibt, neu, q, text, gut = leitwerk.klick(t, fl, [(a, leitwerk.AUTO)], b, leitwerk.AUTO, lang)      # auch über die andere Hälfte
    assert gut and not neu and bleibt == [] and rollen(q) == [] and text.startswith("Markierung aufgehoben")


def test_niedrige_lange_flosse(flieger):
    """Zu flach für die automatische Suche, auch als lose Flächen."""
    for lose in (False, True):
        _, t, fl, lang, *_ = flieger(stehend(75, 300, 200, 780, 10), umbau=lambda m: replace(m, koerper=np.where(m.koerper == 2, -1, m.koerper)) if lose else m)
        assert not [f for f in fl if f.rolle == "seite"]
        *_, q, _, gut = leitwerk.klick(t, fl, [], auf(t, 930, 10, 62), leitwerk.AUTO, lang)
        s = [f for f in q if f.von_hand]
        assert gut and [f.rolle for f in s] == ["seite"] and 0.007 < s[0].flaeche < 0.012


@pytest.mark.parametrize("grad", (37, -40, 62))
def test_v_leitwerk_anklicken(flieger, grad):
    _, t, fl, lang, *_ = flieger(*[bau.v_haelfte(grad, s, 120, 80, 200, 960, 12) for s in (1, -1)])
    rest = [f for f in fl if f.rolle == "fluegel"]
    w = np.radians(grad)
    for y in (1, -1):
        q, fehler = leitwerk.anwenden(t, rest, [(auf(t, 1010, y * 130 * np.cos(w), 12 + 130 * np.sin(w)), leitwerk.AUTO)], lang)
        v = [f for f in q if f.von_hand]
        assert fehler == [""] and [f.rolle for f in v] == ["vleit", "vleit"] and {f.seite for f in v} == {1, -1}
        assert all(abs(f.neigung - grad) < 1.5 for f in v)
        wahr = [f.flaeche / np.cos(w) for f in v]
        assert min(wahr) > 0.015 and max(wahr) < 0.0205


def test_endscheiben_und_doppelte_flossen(flieger):
    _, t, fl, lang, *_ = flieger(liegend(200, 130, 130, 960, 18), stehend(170, 140, 100, 955, -65, 200), stehend(170, 140, 100, 955, -65, -200))
    gefunden = [f for f in fl if f.rolle == "seite"]                                 # reichen über und unter z = 0
    assert len(gefunden) == 2 and all(abs(f.flaeche - 0.0204) < 0.001 for f in gefunden)
    rest = [f for f in fl if f.rolle != "seite"]
    q, fehler = leitwerk.anwenden(t, rest, [(auf(t, 1010, 206, 60), leitwerk.AUTO)], lang)
    s = [f for f in q if f.von_hand]
    assert fehler == [""] and [f.rolle for f in s] == ["seite", "seite"] and all(abs(f.flaeche - 0.02) < 0.0015 for f in s)


def test_zu_grosses_leitwerk_und_ausschliessen(flieger):
    """Tandem oder Leitwerk? Das entscheidet der Klick. „Kein Leitwerk“ nimmt ein Teil heraus und ein weiterer Klick holt es zurück."""
    _, t, fl, lang, *_ = flieger(liegend(620, 230, 200, 860, 18), stehend(205, 175, 95, 930, 5))
    assert [f.rolle for f in fl].count("fluegel2") == 2
    p, s = auf(t, 960, 300, 28), auf(t, 1000, 7, 120)
    *_, q, _, gut = leitwerk.klick(t, fl, [], p, leitwerk.HOEHE, lang)
    assert gut and rollen(q) == ["hoehe", "hoehe"] and "fluegel2" not in [f.rolle for f in q]
    assert [f.rolle for f in fl].count("fluegel2") == 2                               # die Vorlage bleibt unberührt
    _, neu, q, text, gut = leitwerk.klick(t, fl, [], s, leitwerk.KEIN, lang)
    assert gut and neu and "seite" not in [f.rolle for f in q]
    bleibt, neu, q, text, gut = leitwerk.klick(t, fl, [(s, leitwerk.KEIN)], s, leitwerk.AUTO, lang)
    assert gut and not neu and bleibt == [] and "seite" in [f.rolle for f in q] and "wieder" in text


def test_falsche_klicks(flieger):
    _, t, fl, lang, *_ = flieger(liegend(240, 140, 100, 960, 18), stehend(205, 175, 95, 930, 5))
    faelle = (((400, 400, 90), leitwerk.AUTO, "Tragflügel"), ((400, 400, 90), leitwerk.HOEHE, "Tragflügel"), ((200, 0, 62), leitwerk.AUTO, "keine Leitwerksfläche"),
              ((1010, 120, 24), leitwerk.SEITE, "waagrecht"), ((1000, 7, 120), leitwerk.HOEHE, "senkrecht"), ((1010, 120, 24), leitwerk.V, "schräg"))
    for ort, art, wort in faelle:
        bleibt, neu, q, text, gut = leitwerk.klick(t, fl, [], auf(t, *ort), art, lang)
        assert not gut and not neu and wort in text and len(q) == len(fl), (ort, art, text)
    _, neu, _, text, gut = leitwerk.klick(t, fl, [], auf(t, 1010, 120, 24), leitwerk.AUTO, lang)
    assert gut and not neu and "schon als Höhenleitwerk" in text


def test_flossen_und_kreuzleitwerk_automatisch(flieger):
    """Die Flosse endet am Rumpf und nicht an dessen Unterseite, ein X-Leitwerk ergibt keine geknickten Seitenleitwerke."""
    _, _, fl, *_ = flieger(liegend(240, 140, 100, 960, 18), stehend(205, 175, 95, 930, 5))
    s = [f for f in fl if f.rolle == "seite"]
    assert len(s) == 1 and 0.0225 < s[0].flaeche < 0.025
    m, t, fl, *_ = flieger(*[bau.v_haelfte(g, s, 120, 80, 200, 960, 12) for g in (42, -42) for s in (1, -1)])
    assert "seite" not in [f.rolle for f in fl]
    f = geometrie.analysiere(m, "+X", "-Z")
    assert abs(abs(f.v_leitwerk) - 42) < 1.5
    bewertung.bewerte(aero.rechne(f, aero.Vorgaben(1.2)))


def test_kurzer_rumpf_ist_kein_seitenleitwerk(tmp_path, monkeypatch):
    """Eine Gondel zwischen zwei Leitwerksträgern sieht von der Seite aus wie eine dicke Flosse."""
    monkeypatch.setattr(bau, "ZIEL", str(tmp_path))
    gondel = bau.loft([bau.ellipse(x, 0, b, h) for x, b, h in ((0, 40, 40), (60, 100, 110), (200, 130, 150), (450, 130, 150), (600, 70, 80))], glatt=True)
    traeger = [bau.schieben(bau.drehen(bau.zylinder(9, 520), gp_Dir(0, 1, 0), 90), 340, s * 110, 40) for s in (1, -1)]
    bau.speichern([bau.beidseitig(bau._v_fluegel), gondel, *traeger, *[bau.v_haelfte(-40, s, 120, 120, 143, 740, 132) for s in (1, -1)]], "probe", [(gp_Dir(0, 0, 1), 180)])
    f = geometrie.analysiere(step_lader.lade_step(str(tmp_path / "probe.stp")), "+X", "-Z")
    assert sorted(q.rolle for q in f.flaechen) == ["fluegel", "fluegel", "vleit", "vleit"]


def test_beschreibung(flieger):
    _, t, fl, lang, *_ = flieger(liegend(240, 140, 100, 960, 18))
    assert leitwerk.beschreibung(fl) == "Erkannt: Höhenleitwerk. Kein Seitenleitwerk erkannt. Hat das Modell eines, hier anklicken."
    assert leitwerk.beschreibung([f for f in fl if f.rolle == "fluegel"]).startswith("Kein Leitwerk erkannt.")
    p = anzeigenetz.aufbereiten(t).punkte
    drauf = np.logical_or.reduce([leitwerk.punkte_auf(f, p) for f in fl if f.rolle == "hoehe"])
    soll = (p[:, 0] > 0.955) & (np.abs(p[:, 1]) > 0.03)
    assert drauf[soll].mean() > 0.97 and drauf[p[:, 0] < 0.9].sum() == 0
