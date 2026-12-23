"""Startphase beider Typen, Räder im CAD und Videodateien."""
import os

import numpy as np
import pytest

from windkanal.kern import aero, bewertung, drohne, geometrie, simulation, step_lader
from windkanal.kern.antrieb import motor_lesen
from windkanal.kern.start import bodeneffekt, wurf_tempo
from windkanal.kern.step_lader import RohModell

BSP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "beispiele")


@pytest.fixture(scope="module")
def trainer():
    m = step_lader.lade_step(os.path.join(BSP, "Trainer-1400.stp"))
    return geometrie.analysiere(m, *geometrie.lage_vorschlagen(m))


@pytest.fixture(scope="module")
def quadro():
    m = step_lader.lade_step(os.path.join(BSP, "Quadro-230.stp"))
    return drohne.analysiere(m, *drohne.lage_vorschlagen(m))


# ------------------------------------------------------------------------------------ Flugzeug
def test_rollstrecke(trainer):
    e = aero.rechne(trainer, aero.Vorgaben(1.4, schub=0.9 * aero.G, fahrwerk=True))
    a = e.start
    assert a.art == "Startbahn" and a.v_ab == pytest.approx(1.2 * e.v_min)
    asphalt, rasen = a.rollen["Asphalt"].strecke, a.rollen["kurzer Rasen"].strecke
    # reibungsfrei mit vollem Standschub wäre die Strecke m v² / (2 T); wirklich ist sie länger, aber nicht doppelt so lang
    ideal = 1.4 * a.v_ab**2 / (2 * 0.9 * aero.G)
    assert ideal < asphalt < rasen < 2 * ideal
    schwer = aero.rechne(trainer, aero.Vorgaben(2.8, schub=0.9 * aero.G, fahrwerk=True)).start
    assert schwer.rollen["Asphalt"].strecke > 3 * asphalt


def test_startart(trainer):
    hand = aero.rechne(trainer, aero.Vorgaben(1.4, schub=0.9 * aero.G))
    assert hand.start.art == "Handstart" and not hand.start.fahrwerk and hand.start.v_wurf < hand.start.v_hand
    schwer = aero.rechne(trainer, aero.Vorgaben(3.5, schub=1.2 * aero.G)).start
    assert schwer.art == "Katapult" and schwer.v_wurf > schwer.v_hand and schwer.energie == pytest.approx(0.5 * 3.5 * schwer.v_katapult**2)
    e = aero.rechne(trainer, aero.Vorgaben(1.4, schub=0.12 * aero.G, fahrwerk=True))
    assert e.start.art == "unmöglich" and e.start.rollen["kurzer Rasen"].strecke is None
    p = next(q for q in bewertung.bewerte(e).punkte if q.titel == "Start")
    assert p.status == "kritisch"


def test_wurf_tempo():
    """Leichte Modelle fliegen mit 10 bis 12 m/s aus der Hand, 3 kg nur noch mit etwa 7 m/s."""
    assert 9 < wurf_tempo(0.3) < 12.5 and 6 < wurf_tempo(3.0) < 8 and wurf_tempo(5) < wurf_tempo(1)


def _rad(c, r, b, n=40):
    w = np.linspace(0, 2 * np.pi, n + 1)
    p = np.stack([np.cos(w) * r, 0 * w, np.sin(w) * r], 1)
    t = []
    for i in range(n):
        a, d = p[i], p[i + 1]
        t += [[a + [0, -b, 0], d + [0, -b, 0], a + [0, b, 0]], [d + [0, -b, 0], d + [0, b, 0], a + [0, b, 0]], [[0, -b, 0], d + [0, -b, 0], a + [0, -b, 0]],
              [[0, b, 0], a + [0, b, 0], d + [0, b, 0]]]
    return np.array(t) + c


def _quader(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    e = np.array([[x, y, q] for x in (0, 1) for y in (0, 1) for q in (0, 1)]) * (hi - lo) + lo
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return e[np.array(f)]


@pytest.mark.parametrize("raeder, erwartet", [([(200, 120, -90), (200, -120, -90), (800, 0, -100)], 3), ([], 0), ([(500, 0, 20)], 0)])
def test_raeder_im_cad(raeder, erwartet):
    teile = [_quader([0, -40, -50], [1000, 40, 50])] + [_rad(np.array(c, float), 30, 8) for c in raeder]
    if not raeder:
        teile.append(_quader([400, -500, 0], [600, 500, 10]))
    m = RohModell(np.concatenate(teile), np.concatenate([np.full(len(t), i) for i, t in enumerate(teile)]), np.ones(len(teile)),
                  np.zeros((len(teile), 3)), "Probe")
    assert geometrie.raeder_suchen(m, m.dreiecke * 0.001, np.eye(3), 0.001) == erwartet


# -------------------------------------------------------------------------------- Quadrocopter
def test_bodeneffekt():
    """Cheeseman und Bennett: 6,7 % mehr Schub in Höhe eines Rotorradius, fern vom Boden nichts."""
    assert bodeneffekt(1.0, 1.0) == pytest.approx(16 / 15, rel=1e-6) and bodeneffekt(10.0, 1.0) == pytest.approx(1, abs=1e-3)
    assert bodeneffekt(0.0, 1.0) <= 1.30


@pytest.mark.parametrize("vor", [dict(schub=5 * aero.G), dict(motor=motor_lesen("2205 2300kV")), dict(schub=1.2 * aero.G), dict(schub=5 * aero.G, neigung_max=30)])
def test_quadstart(quadro, vor):
    e = drohne.rechne(quadro, aero.Vorgaben(0.62, **vor))
    a = e.start
    assert 0 < a.t_ab < a.t_uebergang < a.t_ende and (np.diff(a.phase) >= 0).all() and a.phase[-1] == 3
    # beim Abheben trägt der Schub mit Bodeneffekt genau das Gewicht
    i = int(np.searchsorted(a.t, a.t_ab))
    assert a.schub[i] * a.bodeneffekt[i] == pytest.approx(0.62 * aero.G, rel=0.06)
    # nach dem Steigen wird die Höhe gehalten, das Tempo endet bei der stationären Höchstgeschwindigkeit
    fern = a.t > a.t_uebergang + 0.7
    assert a.h[fern].min() > 0.9 * a.h[fern].max() and a.v_ende == pytest.approx(e.v_max, rel=0.06)
    assert (a.anteil <= 1.03).all() and a.neigung.max() <= (vor.get("neigung_max") or 80) + 0.5
    # die Beschleunigung nach vorn folgt aus der Neigung: höchstens g tan(Neigung), plus Reserve für die Regelung
    assert a.a_max < 1.6 * aero.G * np.tan(np.radians(a.neigung.max()))


def test_kein_start_ohne_schub(quadro):
    e = drohne.rechne(quadro, aero.Vorgaben(0.62, schub=0.5 * aero.G))
    assert e.start is None and any(p.titel == "Start" and p.status == "kritisch" for p in bewertung.bewerte(e).punkte)


def test_start_in_3d(quadro):
    e = drohne.rechne(quadro, aero.Vorgaben(0.62, motor=motor_lesen("2205 2300kV")))
    s = simulation.simuliere(e, simulation.START, 1.5e5, bilder=14)
    a, st = s.aufz, s.start
    assert np.isfinite(a.bilder).all() and len(st.t) == 14 and st.hoehe[0] == 0 and st.vx[-1] > 0.8 * e.v_max
    # am Boden: unter dem Boden steht die Luft, neben dem Quadrocopter strömt sie nach außen
    i = int(np.nonzero(st.hoehe < 0.01)[0][-1])
    z = a.urspr[2] + np.arange(a.bilder.shape[4]) * a.dx
    assert np.abs(a.bilder[i][..., z < st.boden - 1.5 * a.dx]).max() < 1e-6
    vorn = a.bilder[i][0][2:5, :, (z > st.boden) & (z < st.boden + 0.03)] * a.v
    assert vorn.min() < -0.5
    # am Ende kommt die Luft außen mit Fluggeschwindigkeit und unter dem Neigungswinkel an
    u = a.bilder[-1][:, 1:4, -4:, -6:-3].mean((1, 2, 3)) * a.v
    th = np.radians(st.neigung[-1])
    soll = np.array([np.cos(th), 0, -np.sin(th)]) * st.vx[-1]
    assert np.linalg.norm(u - soll) < 0.25 * st.vx[-1]


# --------------------------------------------------------------------------------------- Video
@pytest.mark.parametrize("endung, behaelter", [(".mp4", "mp4"), (".mov", "mov")])
def test_video(tmp_path, endung, behaelter):
    av = pytest.importorskip("av")
    pytest.importorskip("PySide6.QtWidgets")
    try:
        from windkanal.ui import video
    except ImportError as e:                         # Rechner ohne Grafikbibliotheken
        pytest.skip(str(e))
    p = str(tmp_path / ("probe" + endung))
    w = video.Schreiber(p, 320, 240)
    for i in range(30):
        b = np.zeros((240, 320, 4), np.uint8)
        b[..., 2] = 220                              # rot (BGRA)
        b[:, 8 * i:8 * i + 30, 1] = 200
        w.bild(b)
    w.fertig()
    with av.open(p) as d:
        assert behaelter in d.format.name
        v = d.streams.video[0]
        assert (v.codec_context.name, v.width, v.height, v.pix_fmt) == ("h264", 320, 240, "yuv420p") and float(v.average_rate) == 30
        bilder = [f.to_ndarray(format="rgb24") for f in d.decode(video=0)]
    assert len(bilder) == 30
    q = video.beschriften(np.full((90, 160, 3), 77, np.uint8), "", (), 1.0)
    assert q.shape == (90, 160, 4) and (q[..., :3] == 77).all()
    r, g, bl = bilder[0][100, 300]
    assert r > 190 and g < 40 and bl < 40
