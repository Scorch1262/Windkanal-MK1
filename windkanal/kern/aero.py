"""Flugmechanik: Beiwerte, Neutralpunkt, Trimmung, Seitenstabilität, Flugleistungen, Nutzlast."""
from __future__ import annotations

from types import SimpleNamespace
from dataclasses import dataclass, field, replace

import numpy as np

from . import profil, start, vlm
from .antrieb import Luftschraube, Motor, Vollgas, vollgas, zellen_waehlen
from .geometrie import Flugzeug, mitte_schnitt

G = 9.80665
# Flächen-Kubik-Belastung m/S^1,5 [kg/m³]; zahlengleich mit der bei Modellen üblichen „wing cube loading“ [oz/ft³]
WCL_STUFEN = ((4.0, "sehr leicht, Segler/Slowflyer"), (7.0, "leicht, Trainer"), (10.0, "normal, Sportmodell"),
              (14.0, "schwer, zügig zu fliegen"), (1e9, "sehr schwer, sehr schnell"))
WCL_EMPFOHLEN = 10.0
WCL_GRENZE = 14.0
SCHUB_ANNAHME = 0.5          # angenommenes Schub-Gewicht-Verhältnis, wenn kein Schub angegeben ist
PROP_ANNAHME = (0.19, 0.6)   # ohne Propellerdaten: Durchmesser je Spannweite, Steigung je Durchmesser


@dataclass
class Vorgaben:
    masse: float                       # kg
    geschwindigkeit: float | None = None   # m/s, None = selbst bestimmen
    schwerpunkt: float | None = None       # m hinter der Nase, None = empfohlene Lage
    schub: float | None = None             # N Standschub, alle Antriebe zusammen
    durchmesser: float | None = None       # m Propellerdurchmesser
    steigung: float | None = None          # m Propellersteigung
    antriebe: int = 1
    neigung_max: float | None = None       # ° größte Neigung (nur Quadrocopter)
    hoehe: float = 0.0                     # m über NN
    temperatur: float = 15.0               # °C
    motor: Motor | None = None             # statt schub: Schub aus Motor und Propeller berechnen
    blaetter: int | None = None            # Blattzahl des Propellers
    fahrwerk: bool | None = None           # None = aus dem CAD-Modell erkennen (nur Flugzeug)

    @property
    def dichte(self) -> float:
        p = 101325 * (1 - 0.0065 * self.hoehe / 288.15) ** 5.2559
        return p / (287.05 * (self.temperatur + 273.15))

    @property
    def nue(self) -> float:
        t = self.temperatur + 273.15
        return 1.458e-6 * t**1.5 / (t + 110.4) / self.dichte


@dataclass
class KoerperWiderstand:
    name: str
    cw_flaeche: float                 # Widerstandsfläche [m²]
    reibung: float
    heck: float
    nase: float
    stumpf: float                     # Anteil flacher Nase 0..1
    heck_flaeche: float               # m²
    heckwinkel: float                 # ° größte Einschnürung hinten
    heck_x: float
    schlankheit: float
    mitte: np.ndarray


@dataclass
class Ergebnis:
    f: Flugzeug
    v: Vorgaben
    s_ref: float
    c_ref: float
    b_ref: float
    streckung: float
    streifen: list
    gitter: vlm.Gitter
    # Anstellwinkelreihe
    alpha: np.ndarray = None
    ca: np.ndarray = None
    i_max: int = 0                    # Stelle des größten nutzbaren Auftriebs in den Reihen
    cw: np.ndarray = None
    cwi: np.ndarray = None
    cwp: np.ndarray = None
    cm_nase: np.ndarray = None
    ca_max: float = 0.0
    alpha_max: float = 0.0
    alpha_warn: float = 0.0           # erster Streifen am Limit
    abriss_ort: float = 0.0           # Anteil der Halbspannweite
    abriss_seite: str = ""
    auslastung: np.ndarray = None     # (n_alpha, n_streifen) ca/ca_max örtlich
    ae: np.ndarray = None             # wirksame Anstellwinkel
    cl: np.ndarray = None
    # Körper
    koerper: list = field(default_factory=list)
    cw_koerper: float = 0.0
    cw_zuschlag: float = 0.0
    # Längs
    x_np: float = 0.0
    x_sp: float = 0.0
    x_sp_empf: float = 0.0
    x_sp_vorn: float = 0.0
    x_sp_hinten: float = 0.0
    stabilitaet: float = 0.0          # Stabilitätsmaß in % der Bezugstiefe
    sp_vorgegeben: bool = False
    ca_alpha: float = 0.0
    trimm_winkel: float | None = None # ° Änderung des Höhenleitwerks (bzw. Elevon) für Momentengleichgewicht
    trimm_art: str = ""
    v_selbst: float | None = None     # Geschwindigkeit, bei der sich das Modell ohne Ruder austrimmt
    v_hlw: float = 0.0                # Leitwerksvolumen
    # Seite
    cn_beta: float = 0.0
    cl_beta: float = 0.0
    v_slw: float = 0.0
    # Leistungen
    v_min: float = 0.0
    v_reise: float = 0.0
    v_gleit: float = 0.0
    v_sink: float = 0.0
    sink_min: float = 0.0
    gleitzahl: float = 0.0
    ca_reise: float = 0.0
    alpha_reise: float = 0.0
    cw_reise: float = 0.0
    re_reise: float = 0.0
    schub_reise: float = 0.0
    leistung_reise: float = 0.0
    oswald: float = 0.0
    wcl: float = 0.0
    wcl_text: str = ""
    flaechenbelastung: float = 0.0
    wurzelmoment: float = 0.0
    masse_empf: float = 0.0
    masse_max: float = 0.0
    grenze_text: str = ""
    schub_max: float = 0.0            # N Standschub, angegeben oder angenommen
    schub_angenommen: bool = False
    propeller: tuple = (0.0, 0.0)     # m Durchmesser, Steigung (angegeben oder angenommen)
    propeller_angenommen: bool = False
    blaetter: int = 2
    motor: Motor | None = None
    vollgas: Vollgas | None = None
    start: object = None              # start.Flugzeugstart
    v_max: float = 0.0                # Höchstgeschwindigkeit im Horizontalflug, 0 = Schub reicht nicht
    v_max_bereich: tuple = (0.0, 0.0)
    alpha_vmax: float = 0.0
    steigen: float = 0.0
    typ: str = "flugzeug"
    fehler: str = ""

    @property
    def cm(self):
        """Nickmoment um den Schwerpunkt."""
        a = np.radians(self.alpha)
        cn = self.ca * np.cos(a) + self.cw * np.sin(a)
        return self.cm_nase + cn * self.x_sp / self.c_ref

    def halb(self, rolle="fluegel", seite=1):
        return [i for i, s in enumerate(self.streifen) if s.rolle == rolle and s.seite == seite and not s.verdeckt]


class RechenFehler(Exception):
    pass


def _cf(re):
    re = max(re, 1e3)
    lam = 1.328 / np.sqrt(re)
    turb = 0.455 / np.log10(re) ** 2.58 - 1700 / re
    return max(lam, turb)


def koerper_widerstand(k, v, nue, name) -> KoerperWiderstand:
    """Reibung + Formwiderstand + stumpfe Nase + abgelöstes Heck (Hoerner)."""
    L, D = max(k.laenge, 1e-3), max(k.durchmesser, 1e-4)
    q = L / D
    stirn = float(k.querschnitt.max())
    cf = _cf(v * L / nue)
    form = 1 + 60 / max(q, 2.2) ** 3 + min(q, 40) / 400
    reib = cf * form * k.oberflaeche
    n = len(k.x)
    nase_a = float(k.querschnitt[min(1, n - 1)])
    stumpf = float(np.clip((nase_a / stirn - 0.3) / 0.5, 0, 1)) if n > 8 else 0.5
    nase = 0.55 * stumpf * nase_a
    # Heck: Einschnürwinkel über gleitende Fenster von 7 % der Länge
    r = np.sqrt(k.querschnitt / np.pi)
    w = max(3, int(0.07 * n))
    winkel, hx, ha = 0.0, float(k.x[-1]), float(k.querschnitt[max(0, n - 2)])
    imax = n - 1 - int(np.argmax(k.querschnitt[::-1]))
    for i in range(imax, n - w):
        g = np.degrees(np.arctan2(r[i] - r[i + w], k.x[i + w] - k.x[i]))
        winkel = max(winkel, g)
        if g > 21 and k.querschnitt[i] > ha and hx == float(k.x[-1]):
            hx, ha = float(k.x[i]), float(k.querschnitt[i])
    if ha > 0.02 * stirn:
        rf = max(reib, 1e-9)
        heck = min(0.029 / np.sqrt(rf / ha), 0.25) * ha
    else:
        heck = 0.0
    if q < 2.5:                        # gedrungene Teile (Räder, Klötze)
        ges = (0.75 - 0.18 * q) * stirn
        heck = max(heck, ges - reib - nase)
    return KoerperWiderstand(name, reib + heck + nase, reib, heck, nase, stumpf, ha, float(winkel), hx, float(q), k.mitte)


def _polaren_setzen(st, v, nue):
    frei = [s for s in st if not s.verdeckt]
    pol = profil.polaren(np.array([s.kulfan for s in frei]), np.array([max(v * s.tiefe / nue, 5e3) for s in frei]))
    for s, p in zip(frei, pol):
        s.polare = p


def _reihe(git, st, s_ref, c_ref, b_ref, cw_fix, a0=-6.0, a1=24.0, da=1.0):
    """Anstellwinkelreihe bis hinter das Auftriebsmaximum."""
    frei = np.array([not s.verdeckt for s in st])
    clm = np.array([s.polare.cl_max if not s.verdeckt else 9.0 for s in st]) * git.cosL**2
    fl = np.array([s.flaechenmass for s in st])
    haupt = np.array([s.rolle in ("fluegel", "fluegel2") and not s.verdeckt for s in st])
    al_max = np.array([s.polare.alpha_max if not s.verdeckt else 99.0 for s in st])
    zeilen, start, bester, ende = [], None, -9.0, None
    a = a0
    while a <= a1 + 1e-9:
        u = git.anstroemung(a)
        g, delta, ae, cl, ok = git.loesen(u, start=start)
        start = delta if ok else start
        k = git.kraefte(g, u, np.zeros(3), s_ref, c_ref, b_ref)
        cdp = 0.0
        cdv = np.zeros(len(st))
        for i in np.nonzero(frei)[0]:
            p = st[i].polare
            cdv[i] = np.interp(ae[i], p.alpha, p.cd)
        cdp = float((cdv * fl)[frei].sum() / s_ref)
        zeilen.append((a, k["CL"], k["CDi"], cdp, k["Cm"], cl / clm, ae, cl, ok))
        # Ist mehr als die halbe Flügelfläche abgelöst, zählt weiterer Auftrieb nicht mehr als nutzbar
        if ende is None and fl[haupt & (ae > al_max + 0.5)].sum() > 0.5 * fl[haupt].sum():
            ende = len(zeilen)
        if ende is not None and len(zeilen) >= ende + 3:
            break
        if k["CL"] > bester + 1e-4:
            bester = k["CL"]
        elif a > 2 and k["CL"] < bester - 0.02:
            break
        # nahe am Abriss feiner rechnen
        a += 0.5 if np.max((cl / clm)[frei]) > 0.8 else da
    z = list(zip(*zeilen))
    ca = np.array(z[1])
    r = dict(alpha=np.array(z[0]), ca=ca, cwi=np.array(z[2]), cwp=np.array(z[3]), cm=np.array(z[4]),
             ausl=np.array(z[5]), ae=np.array(z[6]), cl=np.array(z[7]), ok=np.array(z[8]))
    r["cw"] = r["cwi"] + r["cwp"] + cw_fix
    r["i_max"] = int(np.argmax(ca[:ende]))
    return r


def rechne(f: Flugzeug, v: Vorgaben, fortschritt=None) -> Ergebnis:
    melde = fortschritt or (lambda *_: None)
    if not f.rolle("fluegel"):
        raise RechenFehler("In diesem Modell wurde kein Flügel gefunden. Bitte „Vorne“ und „Unten“ prüfen.")
    if v.masse <= 0:
        raise RechenFehler("Bitte ein Gewicht größer als 0 eingeben.")
    v = mit_cad(v, f.rotoren)
    rho, nue = v.dichte, v.nue
    W = v.masse * G
    S, c, b = f.fluegelflaeche, f.bezugstiefe, f.spannweite
    st = vlm.streifen_bauen(f)
    melde(0.1, "Wirbelgitter aufbauen")
    git = vlm.Gitter(st, b)
    e = Ergebnis(f, v, S, c, b, b**2 / sum(f._flaeche_mit_mitte(x) for x in f.rolle("fluegel")), st, git)
    haupt = [i for i, s in enumerate(st) if s.rolle in ("fluegel", "fluegel2")]

    def fest(vv):
        ks = [koerper_widerstand(k, vv, nue, "Rumpf" if i == 0 else f"Anbauteil {i}") for i, k in enumerate(f.koerper)]
        return ks, sum(k.cw_flaeche for k in ks) / S

    # 1. Mindestgeschwindigkeit mit passender Reynoldszahl bestimmen
    vs = np.sqrt(2 * W / (rho * S * 1.1))
    for _ in range(3):
        melde(0.25, "Profilpolaren und Abriss")
        _polaren_setzen(st, vs, nue)
        r = _reihe(git, st, S, c, b, 0.0, a0=2.0)
        vneu = np.sqrt(2 * W / (rho * S * max(r["ca"][r["i_max"]], 0.2)))
        if abs(vneu / vs - 1) < 0.02:
            vs = vneu
            break
        vs = vneu
    im = r["i_max"]
    if not 0.2 < r["ca"][im] < 5:                             # quer oder hochkant angeströmt
        raise RechenFehler("In dieser Lage erzeugt das Modell keinen brauchbaren Auftrieb. Bitte „Vorne“ und „Unten“ prüfen. "
                           "Ist es ein Quadrocopter, links oben auf „Quadrocopter“ umschalten.")
    e.ca_max, e.alpha_max, e.v_min = float(r["ca"][im]), float(r["alpha"][im]), float(vs)
    # Ort des Abrisses: erster Hauptflügelstreifen, der sein örtliches Maximum erreicht
    hw = np.array(haupt)
    hw = hw[[not st[i].verdeckt for i in hw]]
    voll = r["ausl"][: im + 1][:, hw]
    erst = np.nonzero(voll.max(1) > 0.985)[0]
    k0 = int(erst[0]) if len(erst) else im
    e.alpha_warn = float(r["alpha"][k0])
    zeile = voll[k0]
    nah = hw[zeile >= zeile.max() - 0.015]
    e.abriss_ort = float(np.average([abs(st[i].viertel[1]) for i in nah]) / (b / 2))
    re_, li = (max((zeile[n] for n, i in enumerate(hw) if st[i].seite == q), default=0.0) for q in (1, -1))
    e.abriss_seite = "beidseitig" if abs(re_ - li) < 0.04 else "rechts" if re_ > li else "links"
    abriss_reihe = r

    # 2. Reisegeschwindigkeit
    vr = v.geschwindigkeit or 1.45 * vs
    for _ in range(2):
        melde(0.5, "Widerstand und Flugleistungen")
        _polaren_setzen(st, vr, nue)
        e.koerper, cwk = fest(vr)
        r = _reihe(git, st, S, c, b, 0.0)
        zusch = 0.15 * (cwk + float(np.interp(0.4, r["ca"][: r["i_max"] + 1], r["cwp"][: r["i_max"] + 1])))
        r["cw"] = r["cwi"] + r["cwp"] + cwk + zusch
        e.cw_koerper, e.cw_zuschlag = cwk, zusch
        i1 = r["i_max"] + 1
        ca, cw = r["ca"][:i1], r["cw"][:i1]
        if v.geschwindigkeit:
            break
        g = np.where(ca > 0.05, ca / cw, 0)
        cag = float(ca[int(np.argmax(g))])
        vg = np.sqrt(2 * W / (rho * S * cag))
        vr = float(max(1.35 * vs, min(1.1 * vg, 1.9 * vs)))
    e.alpha, e.ca, e.cw, e.cwi, e.cwp, e.cm_nase = r["alpha"], r["ca"], r["cw"], r["cwi"], r["cwp"], r["cm"]
    e.auslastung, e.ae, e.cl = r["ausl"], r["ae"], r["cl"]
    e.i_max = r["i_max"]
    i1 = r["i_max"] + 1
    e.v_reise, e.re_reise = float(vr), float(vr * c / nue)

    # 3. Neutralpunkt
    melde(0.7, "Stabilität")
    a = np.radians(r["alpha"])
    lin = (r["ca"] > 0.0) & (r["ca"] < 0.65 * e.ca_max) & (np.arange(len(a)) < i1)
    if lin.sum() < 3:
        lin = np.arange(len(a)) < min(i1, 8)
    cn = r["ca"] * np.cos(a) + r["cw"] * np.sin(a)
    e.ca_alpha = float(np.polyfit(a[lin], r["ca"][lin], 1)[0])
    x_vlm = -float(np.polyfit(cn[lin], r["cm"][lin], 1)[0]) * c
    cma_r = _rumpf_nickmoment(f, e, S, c)
    e.x_np = x_vlm - cma_r / e.ca_alpha * c
    e.cm_nase = r["cm"] + cma_r * a
    hat_leitwerk = bool(f.rolle("hoehe", "vleit", "ente"))
    marge = 0.10 if hat_leitwerk else 0.06
    e.x_sp_empf = e.x_np - marge * c
    e.x_sp_hinten = e.x_np - (0.05 if hat_leitwerk else 0.03) * c
    e.x_sp_vorn = e.x_np - (0.22 if hat_leitwerk else 0.12) * c
    e.sp_vorgegeben = v.schwerpunkt is not None
    e.x_sp = v.schwerpunkt if e.sp_vorgegeben else e.x_sp_empf
    e.stabilitaet = (e.x_np - e.x_sp) / c * 100
    _trimmung(f, e, rho, W)
    _seite(f, e)
    melde(0.9, "Leistungen und Nutzlast")
    _leistungen(e, rho, W, i1)
    e.auslastung_abriss = abriss_reihe["ausl"][k0]
    e.wurzelmoment = _wurzelmoment(e, rho)
    _nutzlast(e, rho)
    e.start = start.flugzeugstart(e)
    melde(1.0, "Beiwerte fertig")
    return e


def _rumpf_nickmoment(f, e, S, c) -> float:
    """Destabilisierendes Rumpfmoment nach Multhopp, dCm/dalpha je rad."""
    fl = f.rolle("fluegel")
    w = mitte_schnitt(fl[0])
    x0, x1 = w.nase[0], w.ende[0]
    heck = f.rolle("hoehe", "vleit")
    xh = heck[0].x_viertel if heck else f.laenge
    de = 2 * e.ca_alpha / (np.pi * e.streckung)
    summe = 0.0
    for k in f.koerper:
        if k.laenge < 0.15 * f.laenge or len(k.x) < 3:
            continue
        faktor = np.where(k.x < x0, 1.0 + 0.35 * np.exp(-(x0 - k.x) / max(c, 1e-6)),
                          np.where(k.x < x1, 0.0, np.clip((k.x - x1) / max(xh - x1, 1e-6), 0, 1) * max(0.0, 1 - de)))
        summe += float(np.trapezoid(k.breite**2 * faktor, k.x))
    return np.pi / 2 * summe / (S * c)


def _trimmung(f, e, rho, W):
    """Welche Leitwerksverstellung hält das Modell im Reiseflug im Gleichgewicht?"""
    st, git = e.streifen, e.gitter
    if f.rolle("vleit"):
        steuer, vz, e.trimm_art = [i for i, s in enumerate(st) if s.rolle == "vleit"], 1.0, "V-Leitwerk"
    elif f.rolle("hoehe"):
        steuer, vz, e.trimm_art = [i for i, s in enumerate(st) if s.rolle == "hoehe"], 1.0, "Höhenleitwerk"
    elif f.rolle("ente"):
        steuer, vz, e.trimm_art = [i for i, s in enumerate(st) if s.rolle == "ente"], 1.0, "Entenflügel"
    else:
        b = e.b_ref / 2
        steuer = [i for i, s in enumerate(st) if s.rolle == "fluegel" and abs(s.viertel[1]) > 0.55 * b]
        vz, e.trimm_art = 1.0, "Elevons (äußerer Flügel)"
    if not steuer:
        return
    ca_r = 2 * W / (rho * e.v_reise**2 * e.s_ref)
    i1 = e.i_max + 1
    al = float(np.interp(ca_r, e.ca[:i1], e.alpha[:i1]))
    u = git.anstroemung(al)
    dr = np.zeros(len(st))
    dr[steuer] = np.radians(2.0) * vz
    werte = []
    for d in (None, dr):
        g, *_ = git.loesen(u, d)
        k = git.kraefte(g, u, np.array([e.x_sp, 0, 0]), e.s_ref, e.c_ref, e.b_ref)
        werte.append((k["CL"], k["Cm"]))
    dCL, dCm = (werte[1][0] - werte[0][0]) / 2, (werte[1][1] - werte[0][1]) / 2
    # Auftriebsänderung wird über den Anstellwinkel ausgeglichen
    cma = -e.ca_alpha * (e.x_np - e.x_sp) / e.c_ref
    wirk = dCm - dCL * cma / e.ca_alpha
    cm0 = float(np.interp(al, e.alpha, e.cm))
    if abs(wirk) > 1e-5:
        e.trimm_winkel = float(-cm0 / wirk)
    # Selbsttrimmung: Nulldurchgang des Moments
    cm = e.cm[:i1]
    for i in range(len(cm) - 1):
        if cm[i] >= 0 > cm[i + 1]:
            t = cm[i] / (cm[i] - cm[i + 1])
            cas = e.ca[i] + t * (e.ca[i + 1] - e.ca[i])
            if cas > 0.02:
                e.v_selbst = float(np.sqrt(2 * W / (rho * e.s_ref * cas)))
            break
    # x.flaeche ist der Schatten von oben; beim V-Leitwerk wirkt davon noch der Kosinus der Neigung (zusammen cos²)
    s_h = sum((x.flaeche + abs(x.schnitte[0].s) * x.schnitte[0].tiefe) * np.cos(np.radians(x.neigung)) for x in f.rolle("hoehe", "vleit", "ente"))
    if s_h:
        xw = np.average([x.x_viertel for x in f.rolle("fluegel")])
        xh = np.average([x.x_viertel for x in f.rolle("hoehe", "vleit", "ente")])
        e.v_hlw = float(s_h * abs(xh - xw) / (e.s_ref * e.c_ref))


def _seite(f, e):
    git = e.gitter
    sp = np.array([e.x_sp, 0.0, f.schwerpunkt_cad[2]])
    i1 = e.i_max + 1
    ca_r = 0.35 * e.ca_max
    al = float(np.interp(ca_r, e.ca[:i1], e.alpha[:i1]))
    r = []
    for be in (-4.0, 4.0):
        u = git.anstroemung(al, be)
        k = git.kraefte(git.gamma(u), u, sp, e.s_ref, e.c_ref, e.b_ref)
        r.append((k["Cn"], k["Cl"]))
    d = np.radians(8.0)
    cnb = (r[1][0] - r[0][0]) / d
    clb = (r[1][1] - r[0][1]) / d
    for k in f.koerper:
        if k.laenge > 0.15 * f.laenge:
            hb = np.clip(k.hoehe.max() / max(k.breite.max(), 1e-6), 0.5, 2.0)
            hebel = 1.3 * k.volumen / (e.s_ref * e.b_ref) * np.sqrt(hb)
            cnb -= hebel
    if f.koerper and f.koerper[0].laenge > 0.3 * f.laenge:
        k = f.koerper[0]
        fl = f.rolle("fluegel")[0]
        zw = float(np.interp(fl.x_viertel, k.x, k.z)) - fl.schnitte[0].nase[2]     # Flügel unter Rumpfmitte: positiv
        dm = k.durchmesser
        clb += 1.2 * np.sqrt(e.streckung) * np.clip(zw / e.b_ref, -dm / e.b_ref, dm / e.b_ref) * 2 * dm / e.b_ref
    e.cn_beta, e.cl_beta = float(cnb), float(clb)
    s_s = 0.0
    for x in f.rolle("seite", "vleit"):
        w = np.radians(x.neigung)
        s_s += x.flaeche * (np.sin(w) ** 2 / np.cos(w) if x.rolle == "vleit" else 1.0) * (x.x_viertel - e.x_sp)
    e.v_slw = float(s_s / (e.s_ref * e.b_ref))


def _leistungen(e, rho, W, i1):
    ca, cw = e.ca[:i1], e.cw[:i1]
    gut = ca > 0.03
    x = np.linspace(ca[gut].min(), ca[gut].max(), 300)
    y = np.interp(x, ca[gut], cw[gut])
    gz = x / y
    e.gleitzahl = float(gz.max())
    vv = np.sqrt(2 * W / (rho * e.s_ref * x))
    e.v_gleit = float(vv[np.argmax(gz)])
    sink = vv / gz
    e.v_sink, e.sink_min = float(vv[np.argmin(sink)]), float(sink.min())
    e.ca_reise = float(2 * W / (rho * e.v_reise**2 * e.s_ref))
    e.alpha_reise = float(np.interp(e.ca_reise, ca, e.alpha[:i1]))
    e.cw_reise = float(np.interp(e.ca_reise, ca, cw))
    q = 0.5 * rho * e.v_reise**2 * e.s_ref
    e.schub_reise = float(q * e.cw_reise)
    e.leistung_reise = e.schub_reise * e.v_reise
    i = int(np.argmin(np.abs(ca - np.clip(e.ca_reise, 0.25, 0.8))))
    e.oswald = float(ca[i] ** 2 / (np.pi * e.streckung * max(e.cwi[i], 1e-6)))
    e.wcl = e.v.masse / e.s_ref**1.5
    e.wcl_text = next(t for g, t in WCL_STUFEN if e.wcl <= g)
    e.flaechenbelastung = e.v.masse / e.s_ref
    # Höchstgeschwindigkeit: größte Geschwindigkeit, bei der der Schub den Widerstand noch deckt
    _antrieb(e, W)

    def groesste(fw=1.0, fs=1.0, ft=1.0):
        w = np.linspace(e.v_min, 14 * e.v_min, 2600)
        d = fw * widerstand(e, w)
        t = ft * _schub(e, w, fs)
        ueber = np.nonzero(t >= d)[0]
        return (float(w[ueber[-1]]), float(np.max((t - d) * w / W))) if len(ueber) else (0.0, float(np.max((t - d) * w / W)))
    e.v_max, e.steigen = groesste()
    fs = 0.15 if e.propeller_angenommen else 0.05                # ohne Propellerdaten ist der Schub bei Tempo ungewiss
    ft = 0.15 if e.motor else 0.0                                # Schub aus der Motorbezeichnung trifft auf etwa 15 %
    e.v_max_bereich = (groesste(1.15, 1 - fs, 1 - ft)[0], groesste(0.9, 1 + fs, 1 + ft)[0])
    if e.v_max:
        e.alpha_vmax = float(np.interp(2 * W / (rho * e.v_max**2 * e.s_ref), ca, e.alpha[:i1]))


def mit_cad(v: Vorgaben, rotoren) -> Vorgaben:
    """Ergänzt fehlende Propellerdaten aus den im CAD-Modell markierten Propellern."""
    if not rotoren:
        return v
    r = max(rotoren, key=lambda r: r.radius)
    return replace(v, durchmesser=v.durchmesser or 2 * r.radius, steigung=v.steigung or r.steigung or None, blaetter=v.blaetter or r.blaetter or None)


def antrieb_vorschau(v, spannweite, rotoren=()):
    """Antrieb ohne Strömungsrechnung: Objekt mit motor, vollgas, schub_max, propeller (für die Eingabemaske)."""
    v = mit_cad(v, rotoren)
    e = SimpleNamespace(v=v, b_ref=spannweite, motor=None, vollgas=None, schub_angenommen=False)
    _antrieb(e, v.masse * G)
    return e


def _antrieb(e, W):
    """Legt Standschub und Propeller fest: eingegeben, aus der Motorbezeichnung berechnet oder angenommen."""
    v = e.v
    n = max(v.antriebe, 1)
    d = v.durchmesser or PROP_ANNAHME[0] * e.b_ref / np.sqrt(n)
    e.blaetter = v.blaetter or 2
    e.propeller_angenommen = not (v.durchmesser and v.steigung)
    if v.motor is not None:
        rest = (v.steigung or PROP_ANNAHME[1] * d, e.blaetter, v.dichte)
        e.motor = zellen_waehlen(v.motor, d, *rest)
        while not v.durchmesser and d > 0.03:                    # Propeller unbekannt: so groß, dass der Motor ihn verträgt
            st = v.steigung or PROP_ANNAHME[1] * d
            if vollgas(e.motor, v.dichte, d, st, e.blaetter).auslastung <= 0.85:
                break
            d *= 0.96
    e.propeller = (float(d), float(v.steigung or PROP_ANNAHME[1] * d))
    if e.motor is not None:
        e.vollgas = vollgas(e.motor, v.dichte, *e.propeller, e.blaetter)
        e.schub_max = n * e.vollgas.schub
    else:
        e.schub_angenommen = not v.schub
        e.schub_max = v.schub or SCHUB_ANNAHME * W


def widerstand(e, w):
    """Widerstand im Horizontalflug [N] bei den Geschwindigkeiten w."""
    i1 = e.i_max + 1
    c = 2 * e.v.masse * G / (e.v.dichte * np.asarray(w, float) ** 2 * e.s_ref)
    return 0.5 * e.v.dichte * w**2 * e.s_ref * np.interp(c, e.ca[:i1], e.cw[:i1])


def _schub(e, w, streckung=1.0):
    """Verfügbarer Schub [N] bei der Geschwindigkeit w."""
    n = max(e.v.antriebe, 1)
    return n * Luftschraube(e.schub_max / n, e.v.dichte, *e.propeller, e.blaetter, e.motor).verfuegbar(np.asarray(w, float) / streckung)


def _wurzelmoment(e, rho) -> float:
    """Biegemoment an der Flügelwurzel im Geradeausflug [Nm] (eine Hälfte)."""
    i = int(np.argmin(np.abs(e.ca - e.ca_reise)))
    q = 0.5 * rho * e.v_reise**2
    fl = [k for k in e.halb("fluegel", 1)]
    if not fl:
        return 0.0
    innen = min(abs(e.streifen[k].s) - e.streifen[k].breite / 2 for k in fl)
    m = sum(e.cl[i][k] * q * e.streifen[k].flaechenmass * (abs(e.streifen[k].s) - innen) for k in fl)
    return float(m * e.ca_reise / max(e.ca[i], 1e-3))


def _nutzlast(e, rho):
    S = e.s_ref
    grenzen = {"Flächenbelastung": (WCL_EMPFOHLEN * S**1.5, WCL_GRENZE * S**1.5)}
    if e.v.geschwindigkeit:
        g = 0.5 * rho * e.v.geschwindigkeit**2 * S * e.ca_max / G
        grenzen["Fluggeschwindigkeit"] = (g / 1.4**2, g / 1.2**2)
    if not e.schub_angenommen:
        i1 = e.i_max + 1
        ca = e.ca_max / 1.3**2
        gz = ca / float(np.interp(ca, e.ca[:i1], e.cw[:i1]))
        t = float(_schub(e, 1.3 * e.v_min))
        grenzen["Schub"] = (t / G / (np.sin(np.radians(10)) + 1 / gz), t / G / (np.sin(np.radians(4)) + 1 / gz))
    e.grenze_text = min(grenzen, key=lambda k: grenzen[k][1])
    e.masse_empf = float(min(g[0] for g in grenzen.values()))
    e.masse_max = float(min(g[1] for g in grenzen.values()))


def geschwindigkeit_fuer_masse(e: Ergebnis, masse) -> np.ndarray:
    """Mindestgeschwindigkeit in Abhängigkeit der Gesamtmasse."""
    return np.sqrt(2 * np.asarray(masse) * G / (e.v.dichte * e.s_ref * e.ca_max))
