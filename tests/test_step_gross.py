"""Große STEP-Dateien: paketweises Lesen muss dasselbe Modell liefern wie das Lesen im Ganzen."""
import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from windkanal.kern import anzeigenetz, geometrie, koerperwerte, step_gross, step_lader, step_merken, step_text  # noqa: E402
from windkanal.kern.step_text import StepText  # noqa: E402
from windkanal.selbsttest import wie_solidworks  # noqa: E402

BSP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "beispiele")


def volumen(t):
    return float(np.einsum("ij,ij", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6)


def flaeche(t):
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def quader(a=1.0, b=2.0, c=3.0):
    p = np.array([[x, y, z] for x in (0, a) for y in (0, b) for z in (0, c)], float)
    return p[np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])]


def kugel(n=24, r=50.0):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, np.pi, n // 2 + 1), indexing="ij")
    p = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], -1) * r
    p[-1] = p[0]
    a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    t = np.concatenate([np.stack([a, d, c], 2).reshape(-1, 3, 3), np.stack([a, c, b], 2).reshape(-1, 3, 3)])
    return t[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-9]


def step_schreiben(pfad, koerper, einheit=".MILLI."):
    """koerper: Listen ebener Vielecke (n, 3). Schreibt sie wie ein STL-zu-STEP-Konverter mit gemeinsamen Kanten."""
    z = []

    def neu(t):
        z.append(t)
        return len(z)

    def zahlen(p):
        return ",".join(f"{x:.9E}" for x in p)
    neu("APPLICATION_CONTEXT('')")
    for t in ("PRODUCT_CONTEXT('',#1,'mechanical')", "PRODUCT('p','Müller''s #7; Teil','',(#2))", "PRODUCT_DEFINITION_FORMATION('','',#3)",
              "PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design')", "PRODUCT_DEFINITION('design','',#4,#5)", "PRODUCT_DEFINITION_SHAPE('','',#6)",
              f"(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({einheit},.METRE.))", "(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))",
              "(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())",
              "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#8,'distance_accuracy_value','')",
              "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#11))GLOBAL_UNIT_ASSIGNED_CONTEXT((#8,#9,#10))"
              "REPRESENTATION_CONTEXT('',''))"):
        neu(t)
    teile = []
    for vielecke in koerper:
        ecken, kanten, flaechen = {}, {}, []
        for v in vielecke:
            nr = []
            for p in v:
                k = tuple(np.round(p, 7) + 0.0)
                if k not in ecken:
                    c = neu(f"CARTESIAN_POINT('',({zahlen(k)}))")
                    ecken[k] = (neu(f"VERTEX_POINT('',#{c})"), c, np.array(k))
                nr.append(k)
            ring = []
            for a, b in zip(nr, nr[1:] + nr[:1]):
                if (b, a) in kanten:
                    ring.append(neu(f"ORIENTED_EDGE('',*,*,#{kanten[b, a]},.F.)"))
                    continue
                d = ecken[b][2] - ecken[a][2]
                r = neu(f"DIRECTION('',({zahlen(d / np.linalg.norm(d))}))")
                g = neu(f"LINE('',#{ecken[a][1]},#{neu(f'''VECTOR('',#{r},1.)''')})")
                kanten[a, b] = neu(f"EDGE_CURVE('',#{ecken[a][0]},#{ecken[b][0]},#{g},.T.)")
                ring.append(neu(f"ORIENTED_EDGE('',*,*,#{kanten[a, b]},.T.)"))
            p = np.array(nr)
            n = sum(np.cross(p[i], p[(i + 1) % len(p)]) for i in range(len(p)))
            n, x = n / np.linalg.norm(n), (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
            s = neu("EDGE_LOOP('',(" + ",".join(f"#{i}" for i in ring) + "))")
            rand = neu(f"FACE_OUTER_BOUND('',#{s},.T.)")
            achsen = [neu(f"DIRECTION('',({zahlen(q)}))") for q in (n, x)]
            e = neu(f"PLANE('',#{neu(f'''AXIS2_PLACEMENT_3D('',#{ecken[nr[0]][1]},#{achsen[0]},#{achsen[1]})''')})")
            flaechen.append(neu(f"ADVANCED_FACE('',(#{rand}),#{e},.T.)"))
        teile.append(neu(f"MANIFOLD_SOLID_BREP('',#{neu('''CLOSED_SHELL('',(''' + ','.join(f'#{i}' for i in flaechen) + '))')})"))
    d = neu("ADVANCED_BREP_SHAPE_REPRESENTATION('',(" + ",".join(f"#{i}" for i in teile) + "),#12)")
    neu(f"SHAPE_DEFINITION_REPRESENTATION(#7,#{d})")
    with open(pfad, "w", encoding="utf-8") as f:
        f.write("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','2026-01-01T00:00:00',(''),(''),'','','');\n"
                "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n/* Kommentar #1=; */\n")
        f.write("".join(f"#{i + 1}={t};\n" for i, t in enumerate(z)) + "ENDSEC;\nEND-ISO-10303-21;\n")


def paketweise(pfad, ordner):
    d = step_gross.lade(str(pfad), str(ordner), step_lader._aufruf, zahl=2)
    assert d is not None and d.pop("verloren") == 0, [(x.name, x.read_text("utf-8")) for x in ordner.glob("*.fehler")]
    return step_lader.RohModell(**d)


@pytest.mark.parametrize("name", ["Quadro-230", "Trainer-1400"])
def test_pakete_wie_im_ganzen(name, tmp_path, monkeypatch):
    monkeypatch.setattr(step_gross, "PAKET", 60_000)
    a = step_lader.lade_step(os.path.join(BSP, name + ".stp"))
    b = paketweise(os.path.join(BSP, name + ".stp"), tmp_path)
    assert a.anzahl_koerper == b.anzahl_koerper and len(a.zylinder) == len(b.zylinder)
    assert np.allclose(a.grenzen, b.grenzen, atol=0.02)
    assert np.allclose(a.volumen, b.volumen, rtol=3e-3) and np.allclose(a.schwerpunkte, b.schwerpunkte, atol=0.3)
    assert abs(flaeche(a.dreiecke) / flaeche(b.dreiecke) - 1) < 1e-3


@pytest.mark.parametrize("einheit,faktor", [(".MILLI.", 1.0), ("$", 1000.0)])
def test_facetten_ohne_cad_kern(tmp_path, monkeypatch, einheit, faktor):
    """Kugel aus Dreiecken und ein L-Profil, dessen Stirnseiten nicht konvex sind und deshalb der CAD-Kern übernimmt."""
    monkeypatch.setattr(step_gross, "TEILEN_AB", 0)
    k = np.array([[0, 0], [30, 0], [30, 10], [10, 10], [10, 40], [0, 40]], float) + 80
    unten, oben = np.column_stack([k, np.zeros(6)]), np.column_stack([k, np.full(6, 5.0)])
    ell = [unten[::-1], oben] + [np.array([unten[i], unten[(i + 1) % 6], oben[(i + 1) % 6], oben[i]]) for i in range(6)]
    step_schreiben(tmp_path / "f.stp", [list(kugel()), ell], einheit)
    (tmp_path / "o").mkdir()
    m = paketweise(tmp_path / "f.stp", tmp_path / "o")
    assert m.anzahl_koerper == 2 and len(m.dreiecke) == len(kugel()) + 20
    assert np.allclose(m.volumen, np.array([volumen(kugel()), 600 * 5]) * faktor**3, rtol=1e-6)
    assert volumen(m.dreiecke[m.koerper == 0]) > 0 and volumen(m.dreiecke[m.koerper == 1]) > 0
    assert np.allclose(m.schwerpunkte[0], 0, atol=1e-3 * faktor)


def test_schreibweise_von_solidworks(tmp_path, monkeypatch):
    """SolidWorks setzt Leerzeichen vor die Klammern. Bis 1.5.2 las das Programm dann jeden Punkt als (0, 0, 0)."""
    monkeypatch.setattr(step_gross, "TEILEN_AB", 0)
    monkeypatch.setattr(step_gross, "PAKET", 60_000)
    step_schreiben(tmp_path / "f.stp", [list(quader(100, 200, 30) + 500), list(kugel())])
    for i, (pfad, ganz) in enumerate(((tmp_path / "f.stp", None), (os.path.join(BSP, "Trainer-1400.stp"), step_lader.lade_step(os.path.join(BSP, "Trainer-1400.stp"))))):
        with open(pfad, encoding="latin-1") as f:
            text = wie_solidworks(f.read())
        assert "CARTESIAN_POINT ( '" in text
        (tmp_path / "sw.stp").write_text(text, encoding="latin-1")
        (tmp_path / str(i)).mkdir()
        s = StepText.lesen(str(tmp_path / "sw.stp"))
        _, kasten = s.messen(s.vom_typ(*step_gross.KOERPER))
        assert np.isfinite(kasten).all() and (np.ptp(kasten, axis=1).max(1) > 90).any()       # danach richtet sich, wie fein das Netz wird
        m = paketweise(tmp_path / "sw.stp", tmp_path / str(i))
        soll = np.array([volumen(quader(100, 200, 30)), volumen(kugel())]) if ganz is None else ganz.volumen
        assert np.allclose(m.volumen, soll, rtol=3e-3)
        if ganz is not None:
            assert np.allclose(m.grenzen, ganz.grenzen, atol=0.02) and abs(flaeche(m.dreiecke) / flaeche(ganz.dreiecke) - 1) < 1e-3


@pytest.mark.parametrize("text,soll", [
    ("CARTESIAN_POINT('',(1.5,-2.,3.E1))", (1.5, -2, 30)), ("CARTESIAN_POINT ( 'NONE',  ( 1.5, -2.000, 0.3E+02 ) )", (1.5, -2, 30)),
    ("CARTESIAN_POINT\n(\n'a(7,8,9)'\n,\n(1.5\n,-2.\n,30.\n)\n)", (1.5, -2, 30)), ("CARTESIAN_POINT(/* a(7,8,9) */ '',(1.5,-2.,30.))", (1.5, -2, 30)),
    ("CARTESIAN_POINT ( $, (1.5,-2.,30.))", (1.5, -2, 30)), ("CARTESIAN_POINT('it''s (1)',(1.5,-2.,30.))", (1.5, -2, 30)),
    ("CARTESIAN_POINT ( 'NONE', ( 1.5, -2. ) )", None), ("CARTESIAN_POINT ( 'NONE', ( $, *, 3. ) )", None), ("CARTESIAN_POINT ( 'NONE' )", None)])
def test_punkte_lesen(text, soll):
    """Unbekannte Schreibweisen dürfen nie einen falschen Punkt ergeben, nur „nicht lesbar“ (dann übernimmt der CAD-Kern)."""
    b, p = np.frombuffer(text.encode() + b";\n#2=X('');", np.uint8), np.zeros(3)
    n = step_text._punkt(b, len("CARTESIAN_POINT"), p)
    assert n < 3 if soll is None else n == 3 and np.allclose(p, soll)


def test_jedes_paket_bekommt_genau_ein_arbeiter(tmp_path):
    """Unter Windows gelang das Umbenennen einer Datei mehreren Arbeitern zugleich, dann fehlten Körper oder der ganze Aufbau."""
    pakete, start = [f"p{i:05d}" for i in range(200)], threading.Barrier(6)
    genommen = [[] for _ in range(6)]

    def arbeiter(i):
        for p in pakete:
            start.wait(30)
            if step_gross._nehmen(str(tmp_path / p), str(i)):
                genommen[i].append(p)
    faeden = [threading.Thread(target=arbeiter, args=(i,)) for i in range(6)]
    for f in faeden:
        f.start()
    for f in faeden:
        f.join()
    assert sorted(sum(genommen, [])) == pakete
    assert all((tmp_path / f"{p}.wer").read_text() == str(i) for i in range(6) for p in genommen[i])


def test_abgestuerzter_arbeiter_wird_ersetzt(tmp_path, monkeypatch):
    """Der erste Arbeiter stirbt mitten in einem Paket. Es wird halbiert und vom Ersatz erledigt, kein Körper fehlt."""
    monkeypatch.setattr(step_gross, "PAKET", 10**9)                                          # alle Körper in einem Paket
    stirbt = ("import os, sys; sys.path.insert(0, sys.argv[1]); from windkanal.kern import step_gross as g; "
              "g._paket = lambda *a, **k: os._exit(3); g.arbeiter(sys.argv[3], int(sys.argv[4]), sys.argv[5])")
    nummern = []

    def befehl(*a):
        nummern.append(a[-1])
        return [sys.executable, "-c", stirbt, os.path.dirname(BSP), *a] if a[-1] == "1" else step_lader._aufruf(*a)
    pfad = os.path.join(BSP, "Trainer-1400.stp")
    a, d = step_lader.lade_step(pfad), step_gross.lade(pfad, str(tmp_path), befehl, zahl=1)
    assert (tmp_path / "p00000.wer").read_text() == "1" and nummern == ["1", "2"]
    assert d is not None and d["verloren"] == 0 and np.allclose(d["volumen"], a.volumen, rtol=3e-3)


def test_unbrauchbare_datei_faellt_zurueck(tmp_path):
    (tmp_path / "x.stp").write_bytes(b"kein STEP;" * 100)
    (tmp_path / "o").mkdir()
    assert step_gross.lade(str(tmp_path / "x.stp"), str(tmp_path / "o"), step_lader._aufruf, zahl=1) is None


def test_koerperwerte_stuelpen_falsch_herum_gedrehte_koerper():
    t = np.concatenate([quader(), quader()[:, [0, 2, 1]] + 5])
    v, s = koerperwerte.koerperwerte(t, np.repeat(np.array([0, 1], np.int32), 12), 2)
    assert np.allclose(v, 6) and np.allclose(s, [[0.5, 1, 1.5], [5.5, 6, 6.5]])
    assert abs(volumen(t) - 12) < 1e-9


def test_schnittfolge_wie_einzelschnitte():
    t, orte = kugel(), [-49.0, 3.3, 20.0, -7.7, 60.0]
    for achse in (1, 2):
        for wert, seg in zip(orte, geometrie.schnittfolge(t, achse, orte)):
            assert np.array_equal(seg, geometrie._schneide(t, achse, wert))
    assert abs(np.linalg.norm(np.diff(geometrie._schneide(t, 2, 3.3), axis=1), axis=2).sum() / (2 * np.pi * np.sqrt(50**2 - 3.3**2)) - 1) < 0.02


def test_anzeigenetz_harte_und_weiche_kanten():
    n = anzeigenetz.aufbereiten(quader(170, 170, 170) / 200)
    assert len(n.kanten) == 12 and np.allclose(np.sort(np.abs(n.normalen), axis=1), [0, 0, 1])
    k = anzeigenetz.aufbereiten(kugel(48) / 1000)
    assert len(k.kanten) == 0 and (k.normalen * k.punkte).sum(1).min() > 0.049
    assert len(k.punkte) < 0.6 * len(k.zellen)


def test_gelesene_datei_wird_gemerkt(tmp_path, monkeypatch):
    monkeypatch.setattr(step_merken, "ordner", str(tmp_path / "merk"))
    m = step_lader.lade_step(os.path.join(BSP, "Quadro-Sorgenkind.stp"))
    k = step_merken.schluessel(os.path.join(BSP, "Quadro-Sorgenkind.stp"))
    assert step_merken.holen(k) is None
    step_merken.ablegen(k, m)
    d = step_merken.holen(k)
    assert np.allclose(d["dreiecke"], m.dreiecke, atol=1e-4) and np.array_equal(d["koerper"], m.koerper)
