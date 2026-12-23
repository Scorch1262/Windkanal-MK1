"""Startphase: Rollstrecke, Handstart und Katapult beim Flugzeug, Abheben und Übergang beim Quadrocopter."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.80665
UNTERGRUND = {"Asphalt": 0.04, "kurzer Rasen": 0.12}       # Rollreibung; kleine Räder rollen auf Rasen schwer
HANDHOEHE = 1.8                                            # m Abwurfhöhe


# ------------------------------------------------------------------------------------ Flugzeug
@dataclass
class Rollen:
    strecke: float | None              # m bis zum Abheben, None = Modell erreicht die Geschwindigkeit nicht
    zeit: float = 0.0
    weg: np.ndarray = None             # Verlauf für das Diagramm
    tempo: np.ndarray = None


@dataclass
class Flugzeugstart:
    art: str                           # Startbahn, Handstart, Katapult, unmöglich
    v_ab: float                        # m/s Abhebegeschwindigkeit
    fahrwerk: bool
    fahrwerk_art: str                  # angegeben / im CAD erkannt / im CAD nicht gefunden
    rollen: dict = field(default_factory=dict)
    steigwinkel: float = 0.0           # ° direkt nach dem Abheben
    v_wurf: float | None = None        # m/s nötige Abwurfgeschwindigkeit, None = auch schnell geworfen kein Flug
    v_hand: float = 0.0                # m/s, die ein kräftiger Wurf mit Anlauf schafft
    hand: bool = False
    hand_grund: str = ""
    v_katapult: float | None = None
    energie: float = 0.0               # J
    beschleunigung: float = 0.0        # Vielfaches der Erdbeschleunigung auf 2 m Weg


def wurf_tempo(m) -> float:
    """Geschwindigkeit, die ein kräftiger Wurf mit Anlauf einem Modell der Masse m gibt [m/s]."""
    return 2.0 + float(np.sqrt(110 / (m + 1.0)))


def flugzeugstart(e) -> Flugzeugstart:
    from .aero import _schub
    v, S, rho, W = e.v, e.s_ref, e.v.dichte, e.v.masse * G
    m = v.masse
    fw = getattr(e.f, "fahrwerk", False)
    art = "angegeben" if v.fahrwerk is not None else "im CAD erkannt" if fw else "im CAD nicht gefunden"
    if v.fahrwerk is not None:
        fw = v.fahrwerk
    s = Flugzeugstart("unmöglich", 1.2 * e.v_min, fw, art)
    i1 = e.i_max + 1
    vv = np.linspace(0, s.v_ab, 400)
    T = _schub(e, vv)

    # Rollen: Nase waagrecht mit kleinem Auftrieb, Bodennähe senkt den induzierten Widerstand
    ca = min(0.3, 0.5 * e.ca_max)
    cw = float(np.interp(ca, e.ca[:i1], e.cw[:i1])) - 0.2 * float(np.interp(ca, e.ca[:i1], e.cwi[:i1]))
    q = 0.5 * rho * vv**2 * S
    for name, mu in UNTERGRUND.items():
        a = (T - q * cw - mu * np.maximum(W - q * ca, 0)) / m
        if a.min() <= 0.02:
            s.rollen[name] = Rollen(None)
            continue
        dt = np.diff(vv) / ((a[1:] + a[:-1]) / 2)
        t = np.append(0, np.cumsum(dt))
        x = np.append(0, np.cumsum((vv[1:] + vv[:-1]) / 2 * dt))
        s.rollen[name] = Rollen(float(x[-1]), float(t[-1]), x, vv)
    d_ab = 0.5 * rho * s.v_ab**2 * S * float(np.interp(2 * W / (rho * s.v_ab**2 * S), e.ca[:i1], e.cw[:i1]))
    s.steigwinkel = float(np.degrees(np.arcsin(np.clip((T[-1] - d_ab) / W, -1, 1))))

    # Wurf und Katapult
    tab_v = np.linspace(0, 4 * e.v_min, 200)
    tab_t = _schub(e, tab_v)
    s.v_hand = wurf_tempo(m)

    def klappt(v0):
        return _wurf(e, v0, tab_v, tab_t, i1) > 0.4
    if klappt(2.2 * e.v_min):
        lo, hi = 0.0, 2.2 * e.v_min
        for _ in range(12):
            mi = (lo + hi) / 2
            lo, hi = (lo, mi) if klappt(mi) else (mi, hi)
        s.v_wurf = max(hi, 0.6 * e.v_min)                   # langsamer greifen die Ruder nicht
        s.v_katapult = max(1.1 * s.v_wurf, 1.1 * e.v_min)
        s.energie = 0.5 * m * s.v_katapult**2
        s.beschleunigung = s.v_katapult**2 / (2 * 2.0) / G
    s.hand_grund = "zu schwer zum Werfen" if m > 5 else "zu groß zum Werfen" if e.b_ref > 3.2 else \
        "" if s.v_wurf is not None and s.v_wurf <= s.v_hand else "nötige Wurfgeschwindigkeit zu hoch"
    s.hand = not s.hand_grund
    bahn = s.rollen["kurzer Rasen"].strecke or s.rollen["Asphalt"].strecke
    if bahn is not None and s.steigwinkel > 1.5 and fw:
        s.art = "Startbahn"
    elif s.steigwinkel <= 0.3 and e.v_max <= 0:
        s.art = "unmöglich"
    elif s.hand:
        s.art = "Handstart"
    elif s.v_katapult is not None:
        s.art = "Katapult"
    return s


def _wurf(e, v0, tab_v, tab_t, i1) -> float:
    """Kleinste Höhe [m] nach dem Abwurf mit v0 und 10° nach oben; −1 = Bodenberührung."""
    m, S, rho = e.v.masse, e.s_ref, e.v.dichte
    W = m * G
    v, g, h, t = max(v0, 0.3), np.radians(10), HANDHOEHE, 0.0
    ca_v, cw_v = e.ca[:i1], e.cw[:i1]
    ca_g = 0.93 * e.ca_max
    dt, tief = 0.01, h
    while t < 12:
        q = 0.5 * rho * v * v * S
        soll = np.radians(4) if v > 1.15 * e.v_min else 0.0
        ca = np.clip((W * np.cos(g) + m * v * 3.0 * (soll - g)) / max(q, 1e-6), -0.2, ca_g)
        cw = np.interp(ca, ca_v, cw_v)
        T = np.interp(v, tab_v, tab_t)
        v = max(v + dt * ((T - q * cw) / m - G * np.sin(g)), 0.1)
        g += dt * (q * ca - W * np.cos(g)) / (m * v)
        g = float(np.clip(g, -1.5, 1.5))
        h += dt * v * np.sin(g)
        tief = min(tief, h)
        if h <= 0:
            return -1.0
        if v > 1.15 * e.v_min and g > np.radians(1) and h > 1.0:
            break
        t += dt
    else:
        return -1.0                    # gleitet nur, gewinnt keine Höhe
    return float(tief)


# -------------------------------------------------------------------------------- Quadrocopter
PHASEN = ("Motoren laufen hoch", "Abheben und Steigen", "Übergang", "Schnellflug")


@dataclass
class Quadstart:
    """Zeitverlauf vom Boden bis zum schnellen Vorwärtsflug, alle Reihen gleich lang."""
    t: np.ndarray                      # s
    x: np.ndarray                      # m Weg nach vorn
    h: np.ndarray                      # m Höhe über dem Boden
    vx: np.ndarray                     # m/s
    vz: np.ndarray
    neigung: np.ndarray                # °
    schub: np.ndarray                  # N, alle vier zusammen
    anteil: np.ndarray                 # Schub / verfügbarer Schub
    bodeneffekt: np.ndarray            # Faktor auf den Schub
    phase: np.ndarray                  # Index in PHASEN
    t_ab: float                        # s bis zum Abheben
    schub_ab: float                    # Anteil des Höchstschubs beim Abheben
    t_uebergang: float                 # s Beginn des Übergangs
    t_ende: float                      # s bis 95 % der Höchstgeschwindigkeit
    weg: float                         # m Strecke dabei
    h_uebergang: float
    a_max: float                       # größte Beschleunigung nach vorn [m/s²]
    t_50: float | None = None          # s vom Abheben bis 50 km/h
    t_100: float | None = None
    v_ende: float = 0.0


def bodeneffekt(h_rotor, r) -> np.ndarray:
    """Schubgewinn über dem Boden nach Cheeseman und Bennett, höchstens 30 %."""
    q = np.asarray(h_rotor, float) / r
    return np.minimum(1 / (1 - (1 / (4 * np.maximum(q, 0.30))) ** 2), 1.30)


def quadstart(e, hoehe=None) -> Quadstart | None:
    """Fliegt den Start: Hochlaufen, senkrecht steigen, nach vorn nicken, bei gehaltener Höhe beschleunigen."""
    if e.v_max <= 0:
        return None
    from .drohne import schraeg
    f, rho, m = e.f, e.v.dichte, e.v.masse
    W, eta, ls = m * G, 1 - e.verlust, e.schraube()
    r = f.rotoren[0].radius
    boden = float(f.rahmen[:, :, 2].min())
    z_rotor = float(np.mean([q.mitte[2] for q in f.rotoren])) - boden       # Propellerebene über dem Boden, wenn er steht
    ziel = hoehe or float(np.clip(6 * f.achsabstand, 1.5, 6.0))
    dt = 0.004
    tau = 0.05 + 0.25 * 2 * r                                               # Motor- und Propellerträgheit [s]
    nick = np.radians(min(160.0, 45 / (2 * r + 0.15)))                      # Nickgeschwindigkeit, große Copter sind träger
    grenze = np.radians(min(e.v.neigung_max or 80, 80, max(e.neigung_max + 12, 45) if not e.v.neigung_max else 90))
    va = np.linspace(0, 3 * e.v_max + 5, 160)
    tab = 4 * eta * ls.verfuegbar(va)
    t = x = h = vx = vz = th = T = 0.0
    a_soll_vz = min(0.6 * (e.schub_netto / W - 1), 1.0) * G
    vz_max = min(0.6 * e.steigen, 1.2 * np.sqrt(ziel * 2.0), 4.0)
    reihen, phase, t_ab, t_ueb, schub_ab, h_ueb = [], 0, None, None, 0.0, 0.0
    fest = None
    while t < 60:
        ve = np.array([vx, vz])
        nachoben, nachvorn = np.array([np.sin(th), np.cos(th)]), np.array([np.cos(th), -np.sin(th)])       # Achsen in (x, z)
        ax, quer = float(ve @ nachoben), float(ve @ nachvorn)
        tempo = float(np.hypot(ax, quer))
        q = 0.5 * rho * tempo**2
        wi = np.arctan2(abs(ax), abs(quer)) if tempo > 1e-6 else 0.0
        fx, fz = schraeg(wi)
        n = max(float(ls.drehzahl(T / 4 / eta, max(ax, 0))), 1.0)
        H = 0.40 * T * abs(quer) / (np.pi * n * ls.d)
        luft = -np.sign(quer) * (q * fx * f.cwa[0] + H) * nachvorn - np.sign(ax) * q * fz * f.cwa[2] * nachoben
        ge = float(bodeneffekt(z_rotor + h, r))
        verf = float(np.interp(max(ax, 0), va, tab)) * ge
        # Regelung
        if phase == 0:
            soll = min(verf, 1.6 * W * t / 0.8)
            if T * ge > W and t > 0.1:
                phase, t_ab, schub_ab = 1, t, T / verf * ge
        else:
            if phase == 1 and h > 0.7 * ziel:
                phase, t_ueb, h_ueb = 2, t, h
            weg = ziel - h
            vz_soll = np.clip(np.sign(weg) * min(np.sqrt(a_soll_vz * abs(weg)), 1.8 * abs(weg)), -2.0, vz_max)
            az = np.clip(min(5.0, 0.7 / tau) * (vz_soll - vz), -0.7 * G, a_soll_vz)
            soll = (W + m * az - luft[1]) / max(np.cos(th), 0.15) / ge
            if phase >= 2:
                # so weit nicken, wie der Schub die Höhe noch hält
                halten = np.clip((W + m * min(az, 0.3 * a_soll_vz) - luft[1]) / (0.96 * verf), 0, 1)
                th_soll = min(float(np.arccos(halten)), grenze)
                th += float(np.clip(th_soll - th, -nick * dt, nick * dt))
                if phase == 2 and vx > 0.6 * e.v_max:
                    phase = 3
            soll = np.clip(soll, 0, verf / ge)
        T += (np.clip(T + 3 * (soll - T), 0, verf / ge) - T) * min(dt / tau, 1)       # der Regler gibt den trägen Motoren mehr Gas vor
        kraft = T * ge * nachoben + luft + [0, -W]
        a = kraft / m
        if phase == 0:
            a[:] = 0
        vx, vz = vx + a[0] * dt, vz + a[1] * dt
        if h <= 0 and vz < 0:
            vz = 0.0
        x, h = x + vx * dt, max(h + vz * dt, 0.0)
        reihen.append((t, x, h, vx, vz, np.degrees(th), T, T * ge / max(verf, 1e-9), ge, phase, a[0]))
        t += dt
        if fest is None and vx >= 0.95 * e.v_max:
            fest = t
        if fest is not None and t > fest + max(0.6, 0.12 * fest):
            break
    if t_ab is None or t_ueb is None:
        return None
    k = np.array(reihen)
    T_, vxr = k[:, 0], k[:, 3]
    ende = fest if fest is not None else float(T_[np.argmax(vxr >= 0.98 * vxr.max())])

    def bis(v):
        i = np.nonzero(vxr >= v)[0]
        return float(T_[i[0]] - t_ab) if len(i) else None
    return Quadstart(T_, k[:, 1], k[:, 2], vxr, k[:, 4], k[:, 5], k[:, 6], k[:, 7], k[:, 8], k[:, 9].astype(int), t_ab, float(schub_ab), t_ueb,
                     ende, float(np.interp(ende, T_, k[:, 1])), h_ueb, float(k[:, 10].max()), bis(50 / 3.6), bis(100 / 3.6), float(vxr.max()))
