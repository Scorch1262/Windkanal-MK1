"""Bewertung eines Quadrocopters: Prüfpunkte, Schwachstellen mit Ort und Abhilfe."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .aero import G
from .bewertung import (ACHTUNG, GUT, INFO, KRITISCH, Pruefpunkt, Schwachstelle, _motorlast_pruefen, antrieb_text, laenge, masse, schub, tempo, urteilen, z)

MOTORNAMEN = ("vorne rechts", "vorne links", "hinten links", "hinten rechts")


def motorname(r) -> str:
    x, y = r.mitte[:2]
    if min(abs(x), abs(y)) < 0.25 * max(abs(x), abs(y)):              # Plus-Anordnung
        return ("vorne" if x < 0 else "hinten") if abs(x) > abs(y) else ("rechts" if y > 0 else "links")
    return ("vorne " if x < 0 else "hinten ") + ("rechts" if y > 0 else "links")


def drehrichtung_text(rotoren) -> str:
    """Wer dreht wie herum, von oben gesehen."""
    rotoren = sorted(rotoren, key=lambda r: (round(r.mitte[0], 3), -r.mitte[1]))                # vorne zuerst
    gegen = [motorname(r) for r in rotoren if r.drehsinn > 0]
    mit = [motorname(r) for r in rotoren if r.drehsinn < 0]
    return f"{' und '.join(gegen)} gegen den Uhrzeigersinn, {' und '.join(mit)} im Uhrzeigersinn (von oben gesehen)"


def bewerte(e, sim=None):
    f, v = e.f, e.v
    p: list[Pruefpunkt] = []
    s: list[Schwachstelle] = []
    W = v.masse * G
    d = e.c_ref
    r_netto = e.schub_netto / W
    mitte = np.array([0.0, 0.0, f.rotoren[0].mitte[2]])

    # ------------------------------------------------------------------ Schub
    if e.schub_angenommen:
        p.append(Pruefpunkt("Schubreserve", INFO, f"{z(r_netto, 1)}-fach angenommen",
                            f"Weder Motor noch Schub eingegeben. Gerechnet wird mit {schub(e.schub_max)} für alle vier Motoren zusammen, dem Doppelten "
                            "des Gewichts. Höchstgeschwindigkeit und Nutzlast gelten nur dafür."))
    else:
        st = GUT if r_netto >= 1.8 else ACHTUNG if r_netto >= 1.3 else KRITISCH
        t = {GUT: "Genug Reserve zum Steuern, Steigen und Abfangen.",
             ACHTUNG: "Der Quadrocopter schwebt, reagiert aber träge. Bei Wind oder schnellen Manövern fehlt Schub.",
             KRITISCH: "Der Schub reicht nicht zum Schweben." if r_netto < 1.02 else
                       "Fast der ganze Schub geht für das Schweben auf. Steuern und Abfangen sind nicht sicher möglich."}[st]
        p.append(Pruefpunkt("Schubreserve", st, f"{z(r_netto, 1)}-fach",
                            f"{t} Schweben braucht {z(min(e.last_schweben * 100, 999), 0)} % des Höchstschubs. {antrieb_text(e)}".strip()))
        _motorlast_pruefen(e, s, f.rotoren[0].mitte)
        if st != GUT:
            s.append(Schwachstelle(
                "Zu wenig Schub", 3 if st == KRITISCH else 2,
                f"{schub(e.schub_max)} Schub für {masse(v.masse)} Gewicht.",
                f"Gewicht auf {masse(e.masse_empf)} senken oder Motoren mit zusammen mindestens "
                f"{schub(2 * W / max(1 - e.verlust, 0.3))} Schub wählen.", mitte))

    # ------------------------------------------------------------ Schwerpunkt
    last = e.motorlast * 4
    ab = float(np.abs(last - 1).max())
    k = int(np.argmax(last))
    voll = e.motorlast[k] * W / max(e.schub_netto / 4, 1e-9)
    st = GUT if ab < 0.12 else ACHTUNG if ab < 0.35 else KRITISCH
    if voll > 0.95 and r_netto > 1.02:
        st = KRITISCH
    weit = float(np.linalg.norm(e.sp))
    name = motorname(f.rotoren[k])
    ri = _richtung(e.sp)
    t = "Alle vier Motoren sind im Schweben nahezu gleich belastet." if st == GUT else \
        f"Der Motor {name} trägt {z((last[k] - 1) * 100, 0)} % mehr als im Mittel und arbeitet mit {z(voll * 100, 0)} % seines Schubs."
    art = "angegebene Schwerpunkt" if e.sp_vorgegeben else "CAD-Schwerpunkt (gleichmäßig gefüllt)"
    p.append(Pruefpunkt("Schwerpunkt", st, "mittig" if weit < 0.01 * f.achsabstand else f"{laenge(weit)} {ri}",
                        f"{t} Der {art} liegt {laenge(weit)} von der Mitte der Motoren entfernt."))
    if st != GUT or ab > 0.07:
        s.append(Schwachstelle(
            "Schwerpunkt außermittig", 3 if st == KRITISCH else 2 if st == ACHTUNG else 1,
            f"{laenge(weit)} {ri} der Motormitte. Der Motor {name} bekommt dadurch {z((last[k] - 1) * 100, 0)} % mehr Last.",
            f"Akku oder andere schwere Teile um den Schwerpunkt neu ordnen, bis er unter {laenge(0.02 * f.achsabstand)} an der Mitte liegt.",
            np.array([e.sp[0], e.sp[1], f.schwerpunkt_cad[2]])))
    hoch = float(f.schwerpunkt_cad[2] - mitte[2])
    if abs(hoch) > 0.45 * f.achsabstand / 2:
        s.append(Schwachstelle(
            "Schwerpunkt weit " + ("über" if hoch > 0 else "unter") + " den Propellern", 1,
            f"{laenge(abs(hoch))} Höhenunterschied. Beim Beschleunigen und Bremsen entsteht ein Kippmoment, das die Regelung ausgleichen muss.",
            "Akku näher an die Propellerebene legen.", np.array([e.sp[0], e.sp[1], f.schwerpunkt_cad[2]])))

    # --------------------------------------------------------------- Propeller
    eng = min(((np.linalg.norm(a.mitte - b.mitte) - a.radius - b.radius, a, b) for a, b in combinations(f.rotoren, 2)), key=lambda q: q[0])
    luft = eng[0] / d
    st = GUT if luft >= 0.05 else ACHTUNG if luft >= 0.015 else KRITISCH
    t = {GUT: "Die Propeller haben genug Abstand zueinander.",
         ACHTUNG: "Die Propeller laufen dicht aneinander vorbei. Das kostet Wirkungsgrad und macht Lärm.",
         KRITISCH: "Die Propellerkreise überschneiden oder berühren sich."}[st]
    p.append(Pruefpunkt("Propellerabstand", st, laenge(eng[0]), f"{t} Durchmesser {z(d / 0.0254, 1)} Zoll."))
    zwischen = (eng[1].mitte + eng[2].mitte) / 2
    if st != GUT:
        s.append(Schwachstelle(
            "Propeller zu groß für den Motorabstand" if st == KRITISCH else "Propeller laufen sehr dicht", 3 if st == KRITISCH else 1,
            f"Zwischen den Propellerkreisen liegen {laenge(eng[0])}.",
            f"Propeller bis {z((d + eng[0]) / 1.05 / 0.0254, 1)} Zoll verwenden oder die Arme verlängern.", zwischen))
    text_ = drehrichtung_text(f.rotoren)
    falsch = [r for r in f.rotoren if r.spiegeln]
    ncm = z(float(np.mean(e.drehmoment)) * 100, 1)
    p.append(Pruefpunkt(
        "Drehrichtung", INFO if falsch else GUT, "2 rechts, 2 links",
        f"{text_[0].upper()}{text_[1:]}. Jeder Propeller dreht den Rahmen im Schweben mit rund {ncm} Ncm gegen seine eigene Richtung. "
        "Weil immer zwei gegen zwei laufen, hebt sich das auf und der Quadrocopter bleibt ruhig um die Hochachse."
        + (f" Die im CAD gezeichneten Propeller ({', '.join(motorname(r) for r in falsch)}) sind für die andere Drehrichtung gebaut." if falsch else "")))
    if falsch:
        s.append(Schwachstelle(
            "Propeller im CAD falsch herum gewunden", 1,
            f"Betroffen: {', '.join(motorname(r) for r in falsch)}. Andersherum gedreht blasen diese Propeller nach oben, und liefen alle vier in "
            "dieselbe Richtung, würde sich der Quadrocopter um die Hochachse drehen. Gerechnet und angezeigt wird mit gespiegelten Propellern.",
            "Diese Propeller im CAD spiegeln und beim Kauf auf Paare achten (zwei CW, zwei CCW).", falsch[0].mitte))
    trifft = [r for r in f.rotoren if r.beruehrt]
    ver = max(f.rotoren, key=lambda r: r.versperrt)
    st = KRITISCH if trifft else ACHTUNG if ver.versperrt > 0.15 else GUT
    p.append(Pruefpunkt(
        "Freiraum am Propeller", st, "Rahmen im Weg" if trifft else f"{z(ver.versperrt * 100, 0)} % verdeckt",
        "Teile des Rahmens ragen in die Drehebene. Der Propeller würde anschlagen." if trifft else
        f"Arme und Rumpf verdecken bis zu {z(ver.versperrt * 100, 0)} % eines Propellerkreises. Das kostet rund {z(e.verlust * 100, 0)} % Schub."))
    unter = lambda r: r.mitte * [1, 1, 0] * (1 - 0.6 * r.radius / max(np.linalg.norm(r.mitte[:2]), 1e-6)) + [0, 0, f.schwerpunkt_cad[2]]  # noqa: E731
    if trifft:
        s.append(Schwachstelle(
            "Propeller schlägt am Rahmen an", 3,
            f"Betroffen: Motor {', '.join(motorname(r) for r in trifft)}.",
            "Höhe oder Lage der Teile ändern oder kleinere Propeller verwenden.", unter(trifft[0]) * [1, 1, 0] + [0, 0, trifft[0].mitte[2]]))
    if ver.versperrt > 0.09:
        s.append(Schwachstelle(
            "Breite Arme im Propellerstrahl", 2 if ver.versperrt > 0.15 else 1,
            f"{z(ver.versperrt * 100, 0)} % des Propellerkreises liegen über oder unter dem Rahmen, der Abwind drückt darauf.",
            "Arme schmaler machen oder hochkant stellen, Kanten abrunden.", unter(ver)))

    # ------------------------------------------------------------------ Start
    a = e.start
    ang = " mit dem angenommenen Schub" if e.schub_angenommen else ""
    if a is None:
        p.append(Pruefpunkt("Start", KRITISCH, "hebt nicht ab" if r_netto < 1.02 else "kein Übergang",
                            "Der Schub reicht nicht, um abzuheben." if r_netto < 1.02 else
                            "Der Quadrocopter hebt ab, für den Übergang in den Vorwärtsflug fehlt der Schub."))
    else:
        st = INFO if e.schub_angenommen else GUT if a.schub_ab < 0.75 else ACHTUNG
        p.append(Pruefpunkt(
            "Start", st, f"in {z(a.t_ende, 1)} s im Schnellflug",
            f"Hebt{ang} bei {z(a.schub_ab * 100, 0)} % Schub ab, geht nach {z(a.t_uebergang, 1)} s in {z(a.h_uebergang, 1)} m Höhe in den "
            f"Vorwärtsflug über und erreicht nach {z(a.t_ende, 1)} s und {z(a.weg, 0)} m Strecke {tempo(0.95 * e.v_max)}. "
            f"Dabei neigt er sich bis {z(float(a.neigung.max()), 0)}° und hält die Höhe."))

    # --------------------------------------------------------- Horizontalflug
    if e.v_max > 0:
        st = GUT if e.v_max >= 11 else ACHTUNG if e.v_max >= 5 else KRITISCH
        ang = " mit dem angenommenen Schub" if e.schub_angenommen else ""
        p.append(Pruefpunkt(
            "Horizontalflug", st, f"bis {tempo(e.v_max)}",
            f"Bei {z(e.neigung_max, 0)}° Neigung hält der Quadrocopter{ang} {tempo(e.v_max)} ohne Höhe zu verlieren (Bereich {tempo(e.v_max_bereich[0])} bis "
            f"{tempo(e.v_max_bereich[1])}). Wind bis etwa {tempo(0.55 * e.v_max)} kann er ausgleichen."))
        if st != GUT:
            s.append(Schwachstelle("Kaum Reserve gegen Wind", 2 if st == ACHTUNG else 3,
                                   f"Schneller als {tempo(e.v_max)} geht es im Horizontalflug nicht.",
                                   "Mehr Schub, weniger Gewicht oder ein schlankerer Rahmen.", mitte))
        ant = np.array([np.interp(e.v_max, e.v_reihe, e.anteile[:, i]) for i in range(3)])
        ges = max(ant.sum(), 1e-9)
        if ant[1] / ges > 0.45 and e.neigung_max > 20:
            s.append(Schwachstelle(
                "Große Fläche von oben", 1,
                f"Bei {z(e.neigung_max, 0)}° Neigung trifft die Luft die Oberseite. Das verursacht {z(ant[1] / ges * 100, 0)} % des Widerstands.",
                "Rahmenplatten aussparen, Arme schmal halten oder die Motoren nach vorn neigen, damit der Rumpf flacher liegt.",
                np.array([0.0, 0.0, f.schwerpunkt_cad[2]])))
        if f.teile_x and ant[0] / ges > 0.15:
            an, ort = f.teile_x[0]
            stumpf = f.cwa[0] / max(f.a_vorn, 1e-9)
            if stumpf > 0.62:
                s.append(Schwachstelle(
                    "Kantiger Rahmen bremst", 2 if stumpf > 0.95 else 1,
                    f"Widerstandsbeiwert der Stirnfläche {z(stumpf, 2)}. Der markierte Bereich trägt {z(an * 100, 0)} % davon.",
                    "Vorderkanten abrunden, eine Haube aufsetzen und Kabel innen führen.", ort))
        rest = float(np.interp(e.v_max, e.v_reihe, e.schub_verf)) / max(e.schub_netto, 1e-9)
        if rest < 0.5 and e.grenze_text.endswith("Schub") and not e.schub_angenommen:
            s.append(Schwachstelle(
                "Propellersteigung begrenzt das Tempo", 1,
                f"Bei {tempo(e.v_max)} liefern die Propeller nur noch {z(rest * 100, 0)} % ihres Standschubs (Steigung {e.steigung_art}).",
                f"Für mehr Tempo Propeller mit mehr als {z(e.steigung / 0.0254, 1)} Zoll Steigung verwenden (braucht kräftigere Motoren).", mitte))
    else:
        p.append(Pruefpunkt("Horizontalflug", KRITISCH, "nicht möglich", "Der Schub reicht nicht, um die Höhe zu halten."))

    flaeche = W / e.rotorflaeche
    if flaeche > 130:
        s.append(Schwachstelle(
            "Propeller klein für das Gewicht", 2 if flaeche > 220 else 1,
            f"{z(flaeche / 9.80665, 1)} kg je m² Propellerfläche. Schon das Schweben kostet etwa {z(e.leistung_schweben, 0)} W Wellenleistung.",
            "Größere Propeller verwenden, sie brauchen für denselben Schub weniger Leistung.", f.rotoren[0].mitte))

    # --------------------------------------------------------------- Symmetrie
    if f.asymmetrie > 0.03:
        st = ACHTUNG if f.asymmetrie > 0.15 else INFO
        p.append(Pruefpunkt("Symmetrie", st, f"{z(f.asymmetrie * 100, 0)} % Abweichung",
                            "Linke und rechte Seite unterscheiden sich. Im schnellen Flug muss die Regelung ein Drehmoment ausgleichen."))
    else:
        p.append(Pruefpunkt("Symmetrie", GUT, "symmetrisch", "Linke und rechte Seite stimmen überein."))
    p.append(Pruefpunkt("Flugregler", INFO, "nötig",
                        "Ein Quadrocopter ist von sich aus nicht stabil. Die Bewertung setzt einen eingestellten Flugregler voraus."))
    vor = "" if f.quelle.startswith("Propeller") or v.durchmesser else \
        f" Propeller-Durchmesser angenommen: {z(d / 0.0254, 1)} Zoll."
    return urteilen(e, p, s, "Die Aerodynamik lässt einen sicheren Flug zu.", vor)


def _richtung(sp) -> str:
    x, y = sp
    t = []
    if abs(x) > 0.35 * abs(y):
        t.append("vor" if x < 0 else "hinter")
    if abs(y) > 0.35 * abs(x):
        t.append("rechts" if y > 0 else "links")
    return " ".join(t) if len(t) == 1 and t[0] in ("vor", "hinter") else (" und ".join(t) + " von")
