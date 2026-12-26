"""Bewertung: Flugtauglichkeit, Prüfpunkte, Schwachstellen mit Ort und Abhilfe."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aero import G, WCL_EMPFOHLEN

GUT, ACHTUNG, KRITISCH, INFO = "gut", "achtung", "kritisch", "info"
RANG = {KRITISCH: 0, ACHTUNG: 1, INFO: 2, GUT: 3}


@dataclass
class Pruefpunkt:
    titel: str
    status: str
    wert: str
    text: str


@dataclass
class Schwachstelle:
    titel: str
    schwere: int                 # 3 = kritisch, 2 = deutlich, 1 = gering
    text: str
    abhilfe: str
    ort: np.ndarray | None       # flugzeugfest [m]
    aus_simulation: bool = False


@dataclass
class Bewertung:
    urteil: str                  # FLUGTAUGLICH / BEDINGT FLUGTAUGLICH / NICHT FLUGTAUGLICH
    status: str
    kurz: str
    punkte: list
    schwachstellen: list
    nutzlast_empf: float         # kg, kann negativ sein (= zu schwer)
    nutzlast_max: float


def z(x, n=1) -> str:
    """Zahl mit Dezimalkomma."""
    s = f"{x:,.{n}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def masse(kg, n=None) -> str:
    if abs(kg) < 1:
        return f"{z(kg * 1000, 0)} g"
    return f"{z(kg, 2 if n is None else n)} kg"


def schub(n) -> str:
    """Kraft in N als Schub in g oder kg."""
    return masse(n / G)


def tempo(v) -> str:
    return f"{z(v * 3.6, 0)} km/h"


def laenge(m) -> str:
    return f"{z(m * 1000, 0)} mm" if abs(m) < 10 else f"{z(m, 2)} m"


def antrieb_text(e) -> str:
    """Woher der Schub stammt, als Halbsatz für Prüfpunkte."""
    if e.motor is None:
        return ""
    m, g = e.motor, e.vollgas
    n = 4 if e.typ == "drohne" else max(e.v.antriebe, 1)
    zellen = f"{m.zellen}S-Akku" + (" (angenommen)" if m.zellen_angenommen else "")
    return (f"Der Motor {m.text} dreht den Propeller an einem {zellen} mit {z(round(g.drehzahl, -2), 0)} U/min und liefert "
            f"{'je Motor ' if n > 1 else ''}{schub(g.schub)} Standschub bei {z(g.strom, 0)} A.")


def _motorlast_pruefen(e, s, ort):
    """Strom über der Belastbarkeit des Motors: Schwachstelle mit passender Abhilfe."""
    if e.motor is None or e.vollgas.auslastung <= 1.3:        # die Belastbarkeit ist selbst nur auf etwa ein Viertel bekannt
        return
    m, g = e.motor, e.vollgas
    s.append(Schwachstelle(
        "Motor überlastet", 3 if g.auslastung > 1.5 else 2,
        f"Bei Vollgas fließen {z(g.strom, 0)} A, der Motor {m.text} verträgt kurzzeitig nur etwa {z(m.strom_grenze, 0)} A. "
        "Der berechnete Schub steht nur für wenige Sekunden bereit.",
        "Kleineren oder flacheren Propeller, weniger Akkuzellen oder einen größeren Motor verwenden.", ort))


def bewerte(e, sim=None, abloesung: dict | None = None) -> Bewertung:
    if e.typ == "drohne":
        from .bewertung_drohne import bewerte as drohne
        return drohne(e, sim)
    f, v = e.f, e.v
    p: list[Pruefpunkt] = []
    s: list[Schwachstelle] = []
    haupt = f.rolle("fluegel")
    fl_r = max(haupt, key=lambda x: (x.seite > 0, x.flaeche))
    vl, vw = f.rolle("vleit"), np.radians(abs(f.v_leitwerk))
    leit = f.rolle("hoehe") + vl
    ente = f.rolle("ente")
    seiten = f.rolle("seite") or vl
    n_hoehe, n_seite = ("V-Leitwerk", "V-Leitwerk") if vl else ("Höhenleitwerk", "Seitenleitwerk")
    gross = e.s_ref > 3.0
    wurzel, spitze = fl_r.schnitte[0], fl_r.schnitte[-1]
    st_r = e.halb("fluegel", fl_r.seite)

    # ------------------------------------------------------------------ Auftrieb
    if v.geschwindigkeit and v.geschwindigkeit < e.v_min * 1.02:
        p.append(Pruefpunkt("Auftrieb", KRITISCH, f"mind. {tempo(e.v_min)}",
                            f"Bei {tempo(v.geschwindigkeit)} trägt der Flügel das Gewicht nicht. Das Modell braucht mindestens "
                            f"{tempo(e.v_min)}."))
    elif v.geschwindigkeit and v.geschwindigkeit < 1.2 * e.v_min:
        p.append(Pruefpunkt("Auftrieb", ACHTUNG, f"mind. {tempo(e.v_min)}",
                            "Die vorgegebene Geschwindigkeit liegt knapp über der Mindestgeschwindigkeit. Böen oder Kurven "
                            "führen zum Abriss."))
    else:
        if gross:
            st = GUT if e.v_min < 25 else ACHTUNG if e.v_min < 45 else KRITISCH
        else:
            st = GUT if e.wcl <= WCL_EMPFOHLEN else ACHTUNG if e.wcl <= 20 else KRITISCH
        text = {GUT: "Der Flügel trägt das Gewicht mit guter Reserve.",
                ACHTUNG: "Das Modell ist für seine Flügelfläche schwer. Es fliegt, muss aber schnell gelandet werden.",
                KRITISCH: "Das Modell ist für seine Flügelfläche viel zu schwer. Start und Landung wären nur bei sehr hoher "
                          "Geschwindigkeit möglich."}[st]
        p.append(Pruefpunkt("Auftrieb", st, f"ab {tempo(e.v_min)}",
                            f"{text} Flächenbelastung {z(e.flaechenbelastung * 10, 1)} g/dm² ({e.wcl_text})."))
        if st != GUT:
            s.append(Schwachstelle(
                "Zu hohe Flächenbelastung", 3 if st == KRITISCH else 2,
                f"{z(e.flaechenbelastung * 10, 0)} g/dm² bei {z(e.s_ref * 100, 1)} dm² Flügelfläche.",
                f"Gewicht auf höchstens {masse(e.masse_empf)} senken oder die Flügelfläche auf etwa "
                f"{z((v.masse / WCL_EMPFOHLEN) ** (2 / 3) * 100, 0)} dm² vergrößern." if not gross else
                "Gewicht senken oder Flügelfläche vergrößern.", (wurzel.nase + spitze.ende) / 2))

    # ------------------------------------------------------------- Längsstabilität
    x_cad = float(f.schwerpunkt_cad[0])
    sm = e.stabilitaet
    unten, oben = (5, 25) if (leit or ente) else (3, 14)
    if e.sp_vorgegeben:
        if sm < 0:
            st, t = KRITISCH, "Der Schwerpunkt liegt hinter dem Neutralpunkt. Das Modell bäumt sich auf und ist ohne " \
                              "Regelelektronik nicht steuerbar."
        elif sm < unten:
            st, t = ACHTUNG, "Sehr geringe Stabilität, das Modell reagiert nervös auf Höhenruder."
        elif sm <= oben:
            st, t = GUT, "Das Modell richtet sich nach Störungen selbst wieder aus."
        elif sm <= oben + 20:
            st, t = ACHTUNG, "Kopflastig: stabil, aber träge und mit viel Höhenruder zu fliegen."
        else:
            st, t = KRITISCH, f"Stark kopflastig: Das {n_hoehe} kann die Nase nicht oben halten."
        p.append(Pruefpunkt("Längsstabilität", st, f"{z(sm, 0)} %",
                            f"{t} Empfohlener Schwerpunkt: {laenge(e.x_sp_empf)} hinter der Nase."))
        if st != GUT:
            s.append(Schwachstelle(
                "Schwerpunkt falsch", 3 if st == KRITISCH else 2,
                f"Der Schwerpunkt liegt {laenge(e.x_sp)} hinter der Nase, der Neutralpunkt bei {laenge(e.x_np)}.",
                f"Schwerpunkt um {laenge(abs(e.x_sp - e.x_sp_empf))} nach {'vorn' if e.x_sp > e.x_sp_empf else 'hinten'} "
                f"verlegen, z. B. mit dem Akku.", np.array([e.x_sp, 0, f.schwerpunkt_cad[2]])))
    else:
        im_modell = 0.02 * f.laenge < e.x_sp_empf < 0.95 * f.laenge
        weit = abs(x_cad - e.x_sp_empf)
        st = GUT if im_modell and weit < 0.6 * e.c_ref else ACHTUNG if im_modell else KRITISCH
        ri = "vor" if x_cad < e.x_sp_empf else "hinter"
        t = f"Stabil, wenn der Schwerpunkt zwischen {laenge(e.x_sp_vorn)} und {laenge(e.x_sp_hinten)} hinter der Nase liegt " \
            f"(empfohlen {laenge(e.x_sp_empf)}). Der CAD-Schwerpunkt bei gleichmäßig gefülltem Körper liegt {laenge(weit)} {ri} " \
            f"dem empfohlenen Punkt."
        if not im_modell:
            t = "Der nötige Schwerpunkt läge außerhalb des Modells. So lässt es sich nicht stabil ausbalancieren."
        p.append(Pruefpunkt("Längsstabilität", st, f"SP {laenge(e.x_sp_empf)}", t))
        if st == ACHTUNG:
            s.append(Schwachstelle(
                "Schwerpunkt schwer erreichbar", 1,
                f"Zwischen CAD-Schwerpunkt und empfohlenem Schwerpunkt liegen {laenge(weit)}.",
                "Akku und Motor früh einplanen und den Schwerpunkt vor dem Erstflug auswiegen.",
                np.array([e.x_sp_empf, 0, f.schwerpunkt_cad[2]])))

    if leit and e.v_hlw < 0.35:
        q = leit[0].schnitte[len(leit[0].schnitte) // 2]
        steil = bool(vl) and np.degrees(vw) > 42 and e.cn_beta > 0.06
        s.append(Schwachstelle(
            f"{n_hoehe} {'zu steil' if steil else 'zu klein oder zu nah'}", 3 if e.v_hlw < 0.25 else 2,
            f"Leitwerksvolumen um die Querachse {z(e.v_hlw, 2)}, üblich sind 0,40 bis 0,70. Der nutzbare Schwerpunktbereich ist dadurch schmal "
            "und die Steuerung um die Querachse schwach.",
            (f"Hälften flacher stellen, z. B. 35° statt {z(np.degrees(vw), 0)}° zur Waagrechten. Sonst " if steil else "") +
            f"Leitwerksfläche oder Abstand zum Flügel um etwa {z((0.45 / max(e.v_hlw, 0.05) - 1) * 100, 0)} % vergrößern.",
            (q.nase + q.ende) / 2))
    if not leit and not ente:
        s.append(Schwachstelle(
            "Nurflügler: enger Schwerpunktbereich", 1,
            f"Ohne Höhenleitwerk sind nur {laenge(e.x_sp_hinten - e.x_sp_vorn)} Spielraum für den Schwerpunkt vorhanden.",
            "Schwerpunkt auf den Millimeter genau auswiegen. Hat das Modell doch ein Höhenleitwerk, links unter „Leitwerk“ anklicken.",
            np.array([e.x_sp_empf, 0, f.schwerpunkt_cad[2]])))

    # -------------------------------------------------------------------- Trimmung
    if e.trimm_winkel is not None:
        w = abs(e.trimm_winkel)
        st = GUT if w <= 5 else ACHTUNG if w <= 9 else KRITISCH
        ri = "ziehen" if (e.trimm_winkel < 0) != bool(ente and not leit) else "drücken"
        t = f"Im Reiseflug hält das Modell die Lage, wenn der Bereich „{e.trimm_art}“ um {z(w, 1)}° verstellt wird (Ruder {ri})."
        if st == KRITISCH:
            t += " Das übersteigt, was ein Ruder dauerhaft leisten kann."
        if e.v_selbst:
            t += f" Ohne Ruderausschlag stellt sich etwa {tempo(e.v_selbst)} ein."
        p.append(Pruefpunkt("Trimmung", st, f"{z(e.trimm_winkel, 1)}°", t))
        if st != GUT:
            o = (leit or ente or [fl_r])[0].schnitte
            s.append(Schwachstelle(
                "Einstellwinkel passen nicht zusammen", 3 if st == KRITISCH else 2,
                f"Im Reiseflug fehlen {z(w, 1)}° am Bereich „{e.trimm_art}“.",
                "Das gleicht kein Einstellwinkel aus. Zuerst die Leitwerksfläche oder den Abstand zum Flügel deutlich vergrößern."
                if w > 15 and (leit or ente) else f"Einstellwinkel dort um {z(e.trimm_winkel, 1)}° ändern (negativ = Vorderkante tiefer).",
                (o[len(o) // 2].nase + o[len(o) // 2].ende) / 2))

    # --------------------------------------------------------------- Seitenstabilität
    gr = 0.035 if (leit or ente) else 0.02
    st = GUT if e.cn_beta >= gr else ACHTUNG if e.cn_beta >= 0.01 else KRITISCH
    t = {GUT: f"Das {n_seite} hält das Modell sicher in Flugrichtung.",
         ACHTUNG: "Das Modell richtet sich nur schwach in Flugrichtung aus und neigt zum Pendeln.",
         KRITISCH: "Das Modell dreht sich nicht in die Flugrichtung zurück. Es schiebt und kann ins Trudeln geraten."}[st]
    p.append(Pruefpunkt("Richtungsstabilität", st, f"Cnβ {z(e.cn_beta, 3)}", t))
    if st != GUT:
        o = (seiten[0].schnitte[len(seiten[0].schnitte) // 2].ende if seiten else np.array([f.laenge, 0, f.schwerpunkt_cad[2]]))
        hebel = max(abs((np.mean([x.x_viertel for x in seiten]) if seiten else 0.95 * f.laenge) - e.x_sp), 0.1 * f.laenge)
        noetig = max(0.0, (0.06 - e.cn_beta) * e.s_ref * e.b_ref / (2.4 * hebel)) / (np.sin(vw) ** 2 if vl else 1.0)
        s.append(Schwachstelle(
            "V-Leitwerk wirkt zu schwach zur Seite" if vl else "Seitenleitwerk zu klein" if seiten else "Kein Seitenleitwerk gefunden",
            3 if st == KRITISCH else 2,
            "Die Leitwerkswirkung gleicht das destabilisierende Moment des Rumpfes nicht sicher aus." if seiten else
            "Ohne senkrechte Fläche fehlt die Stabilität um die Hochachse. Hat das Modell doch eine, links unter „Leitwerk“ anklicken.",
            f"{'Hälften steiler stellen oder das V-Leitwerk' if vl else 'Seitenleitwerk'} um rund {z(noetig * 100, 1)} dm² vergrößern.", o))
    if vl:
        _v_leitwerk(f, p, s, vl, vw)
    st = GUT if e.cl_beta <= -0.02 else INFO if e.cl_beta <= 0.01 else ACHTUNG
    p.append(Pruefpunkt("Rollstabilität", st, f"Clβ {z(e.cl_beta, 3)}",
                        "V-Form, Pfeilung und Flügellage richten das Modell nach einer Schräglage wieder auf." if st == GUT else
                        "Das Modell richtet sich nach einer Schräglage nicht selbst auf. Mit Querrudern fliegbar, ohne sie nicht."))
    if st != GUT:
        s.append(Schwachstelle("Kaum Eigenstabilität um die Längsachse", 1, "V-Form und Pfeilung wirken zu schwach.",
                               "2 bis 4° V-Form je Seite vorsehen oder Querruder einplanen.", (spitze.nase + spitze.ende) / 2))

    # ------------------------------------------------------------------ Abriss
    res = e.alpha_warn - e.alpha_reise
    y_ab = e.abriss_ort * e.b_ref / 2
    k = min(st_r, key=lambda i: abs(abs(e.streifen[i].viertel[1]) - y_ab)) if st_r else 0
    ort_ab = e.streifen[k].viertel
    st = GUT if e.abriss_ort < 0.5 else ACHTUNG
    if res < 3:
        st = ACHTUNG if res > 1 else KRITISCH
    t = f"Die Strömung reißt zuerst bei {z(e.abriss_ort * 100, 0)} % der Halbspannweite ab"
    t += ", also innen. Die Querruder bleiben wirksam, das Modell nickt nur ab." if e.abriss_ort < 0.5 else \
        ", also weit außen. Das Modell kippt dann über einen Flügel ab." if e.abriss_ort > 0.62 else "."
    t += f" Im Reiseflug bleiben {z(res, 1)}° Reserve bis zum Abriss."
    p.append(Pruefpunkt("Abreißverhalten", st, f"{z(res, 1)}° Reserve", t))
    if e.abriss_ort >= 0.5:
        s.append(Schwachstelle(
            "Strömungsabriss beginnt außen", 2 if e.abriss_ort > 0.62 else 1,
            f"Erster Abriss bei {z(e.abriss_ort * 100, 0)} % der Halbspannweite ({laenge(y_ab)} neben der Mitte), "
            f"ab {z(e.alpha_warn, 1)}° Anstellwinkel.",
            "Außenflügel um 2 bis 3° nach unten schränken, die Spitze breiter machen oder außen ein gutmütigeres Profil wählen.",
            ort_ab))
    if res < 3:
        s.append(Schwachstelle("Reiseflug zu nah am Abriss", 3 if res <= 1 else 2,
                               f"Nur {z(res, 1)}° Abstand zum Abreißwinkel.", "Schneller fliegen oder Gewicht senken.", ort_ab))

    # --------------------------------------------------------------- Widerstand
    gz = e.gleitzahl
    st = GUT if gz >= 9 else ACHTUNG if gz >= 4 else KRITISCH
    p.append(Pruefpunkt("Widerstand", st, f"Gleitzahl {z(gz, 1)}",
                        f"Aus 100 m Höhe gleitet das Modell ohne Motor etwa {z(round(gz * 100, -2), 0)} m weit. Der Wert gilt für das gezeichnete "
                        "Modell; Fahrwerk, Propeller und Anlenkungen, die nicht im CAD stehen, verschlechtern ihn."))
    ges = max(e.cw_reise, 1e-6)
    i = int(np.argmin(np.abs(e.ca - e.ca_reise)))
    ant_i, ant_r = float(e.cwi[i]) / ges, e.cw_koerper / ges
    # Antrieb und Höchstgeschwindigkeit
    sg = e.steigen
    bereich = f"{tempo(e.v_max_bereich[0])} bis {tempo(e.v_max_bereich[1])}" if e.v_max_bereich[0] else f"höchstens {tempo(e.v_max_bereich[1])}"
    prop = "" if not e.propeller_angenommen else \
        f" Propeller {z(e.propeller[0] / 0.0254, 1)} Zoll {'aus dem CAD' if f.rotoren else 'laut Eingabe'}, Steigung {z(e.propeller[1] / 0.0254, 1)} Zoll angenommen." \
        if v.durchmesser else f" Propeller angenommen: {z(e.propeller[0] / 0.0254, 0)} × {z(e.propeller[1] / 0.0254, 0)} Zoll."
    if not e.schub_angenommen:
        st = GUT if sg > 0.12 * e.v_reise else ACHTUNG if sg > 0.02 * e.v_reise and e.v_max else KRITISCH
        p.append(Pruefpunkt("Antrieb", st, f"bis {tempo(e.v_max)}" if e.v_max else "zu schwach",
                            f"{antrieb_text(e)} Mit {schub(e.schub_max)} Schub erreicht das Modell im Horizontalflug etwa {tempo(e.v_max)} (Bereich {bereich}) und "
                            f"steigt mit bis zu {z(max(sg, 0), 1)} m/s.{prop}" if e.v_max else
                            f"{antrieb_text(e)} Mit {schub(e.schub_max)} Schub kann das Modell die Höhe nicht halten.{prop}"))
        p[-1].text = p[-1].text.strip()
        _motorlast_pruefen(e, s, np.array([0, 0, f.schwerpunkt_cad[2]]))
        if st != GUT:
            s.append(Schwachstelle("Zu wenig Schub", 3 if st == KRITISCH else 2,
                                   f"Im Reiseflug werden {schub(e.schub_reise)} gebraucht, dazu Reserve für den Steigflug.",
                                   f"Antrieb mit mindestens {schub(max(0.4 * v.masse * G, 2.5 * e.schub_reise))} Standschub wählen.",
                                   np.array([0, 0, f.schwerpunkt_cad[2]])))
    else:
        p.append(Pruefpunkt("Antrieb", INFO, f"{schub(e.schub_reise)} nötig",
                            f"Weder Motor noch Schub eingegeben. Im Reiseflug braucht das Modell {schub(e.schub_reise)} Schub. Mit angenommenen {schub(e.schub_max)} "
                            f"Standschub (halbes Gewicht) wären etwa {tempo(e.v_max)} möglich (Bereich {bereich}).{prop}"))
    _start_pruefen(e, p)
    # Symmetrie
    if f.asymmetrie > 0.02:
        st = KRITISCH if f.asymmetrie > 0.12 else ACHTUNG
        p.append(Pruefpunkt("Symmetrie", st, f"{z(f.asymmetrie * 100, 1)} % Abweichung",
                            "Linke und rechte Seite unterscheiden sich. Das Modell dreht oder rollt im Geradeausflug."))
        s.append(Schwachstelle("Modell ist nicht symmetrisch", 3 if st == KRITISCH else 1,
                               f"{z(f.asymmetrie * 100, 1)} % des Volumens haben auf der anderen Seite kein Gegenstück.",
                               "Im CAD beide Hälften spiegeln und die Bauteillage prüfen.", None))
    else:
        p.append(Pruefpunkt("Symmetrie", GUT, "symmetrisch", "Linke und rechte Seite stimmen überein."))

    # ------------------------------------------------------- weitere Schwachstellen
    _profil_schwaechen(e, s, st_r, wurzel, spitze, fl_r)
    _rumpf_schwaechen(e, s, ges, ant_r)
    if ant_i > 0.55 and e.streckung < 5.5:
        s.append(Schwachstelle(
            "Hoher induzierter Widerstand", 2 if ant_i > 0.65 else 1,
            f"{z(ant_i * 100, 0)} % des Widerstands entstehen durch die Randwirbel (Streckung {z(e.streckung, 1)}).",
            "Spannweite vergrößern oder etwas schneller fliegen.", (spitze.nase + spitze.ende) / 2))
    if abs(e.alpha_reise) > 3.5 and e.koerper:
        ri = "erhöhen" if e.alpha_reise > 0 else "verringern"
        s.append(Schwachstelle(
            "Rumpf steht im Reiseflug schräg", 1,
            f"Der Rumpf fliegt mit {z(e.alpha_reise, 1)}° zur Anströmung.",
            f"Einstellwinkel des Flügels um rund {z(min(abs(e.alpha_reise) - 1, 4), 0)}° {ri}.",
            np.array([0.08 * f.laenge, 0, f.schwerpunkt_cad[2]])))
    if abloesung:
        _aus_simulation(e, s, abloesung)

    vor = "" if e.sp_vorgegeben else f" Voraussetzung: Schwerpunkt bei {laenge(e.x_sp_empf)} hinter der Nase."
    return urteilen(e, p, s, "Alle aerodynamischen Prüfpunkte sind bestanden.", vor)


def _v_leitwerk(f, p, s, vl, w):
    """Erklärt das V-Leitwerk und prüft beim nach unten zeigenden den Bodenabstand."""
    ab = f.v_leitwerk < 0
    wahr = sum((x.flaeche + abs(x.schnitte[0].s) * x.schnitte[0].tiefe) / np.cos(w) for x in vl)
    p.append(Pruefpunkt(
        "V-Leitwerk", INFO, f"nach {'unten' if ab else 'oben'}, {z(np.degrees(w), 0)}°",
        f"Beide Hälften zeigen {z(np.degrees(w), 0)}° nach {'unten' if ab else 'oben'} und haben zusammen {z(wahr * 100, 1)} dm². Sie wirken wie "
        f"{z(wahr * np.cos(w) ** 2 * 100, 1)} dm² Höhenleitwerk und {z(wahr * np.sin(w) ** 2 * 100, 1)} dm² Seitenleitwerk. "
        "Höhen- und Seitenruder teilen sich dieselben Klappen, der Sender braucht dafür den V-Leitwerk-Mischer."))
    if ab and f.koerper:
        spitze = min((x.schnitte[-1] for x in vl), key=lambda c: c.nase[2])
        tief = min(c.nase[2] for x in vl for c in x.schnitte)
        rest = min(float((k.z - k.hoehe / 2).min()) for k in f.koerper)
        if tief < rest - 0.004 * f.laenge:
            s.append(Schwachstelle(
                "V-Leitwerk setzt zuerst auf", 1, f"Die Spitzen liegen {laenge(rest - tief)} tiefer als der Rumpf{' samt Fahrwerk' if f.fahrwerk else ''}.",
                "Fahrwerk oder Kufe am Rumpf höher auslegen oder die Leitwerksspitzen verstärken.", (spitze.nase + spitze.ende) / 2))


def rollstrecke(r) -> str:
    """Rollstrecke gerundet, wie man sie auf dem Platz abschreiten würde."""
    if r.strecke is None:
        return "nicht möglich"
    m = r.strecke
    return f"{z(max(round(m), 1), 0)} m" if m < 30 else f"{z(5 * round(m / 5), 0)} m" if m < 200 else f"{z(10 * round(m / 10), 0)} m"


def _start_pruefen(e, p):
    a = e.start
    ang = " mit dem angenommenen Schub" if e.schub_angenommen else ""
    rasen, asphalt = a.rollen["kurzer Rasen"], a.rollen["Asphalt"]
    if rasen.strecke is not None and a.steigwinkel > 1.5:
        bahn = f"aus eigener Kraft nach etwa {rollstrecke(asphalt)} auf Asphalt oder {rollstrecke(rasen)} auf kurzem Rasen"
    elif asphalt.strecke is not None and a.steigwinkel > 1.5:
        bahn = f"aus eigener Kraft nach etwa {rollstrecke(asphalt)} auf Asphalt, auf Rasen reicht der Schub nicht"
    else:
        bahn = ""
    wurf = "" if a.v_wurf is None else \
        f"Geworfen braucht es mindestens {tempo(a.v_wurf)}, ein kräftiger Wurf mit Anlauf schafft bei diesem Gewicht etwa {tempo(a.v_hand)}."
    kat = "" if a.v_katapult is None else \
        f"Ein Katapult muss es auf {tempo(a.v_katapult)} bringen ({z(a.energie, 0)} J, auf 2 m Weg {z(a.beschleunigung, 1)}-fache Erdbeschleunigung)."
    t = {
        "Startbahn": f"Hebt ab {tempo(a.v_ab)} ab,{ang} {bahn}. Danach steigt es mit etwa {z(min(a.steigwinkel, 90), 0)}°. "
                     + (f"Auch ein Handstart ist möglich, nötig sind {tempo(a.v_wurf)}." if a.hand else "Für einen Handstart ist es "
                        + ("zu schwer oder zu groß." if a.hand_grund.startswith("zu") else "zu schnell.")),
        "Handstart": (f"Ohne Fahrwerk muss es geworfen werden. {wurf} " if not a.fahrwerk else f"Vom Boden kommt es nicht weg. {wurf} ")
                     + (f"Mit Fahrwerk würde es ab {tempo(a.v_ab)}{ang} {bahn} abheben." if bahn and not a.fahrwerk else ""),
        "Katapult": ("Ohne Fahrwerk kann es nicht rollen. " if not a.fahrwerk else "Vom Boden kommt es nicht weg. ")
                    + (f"Zum Werfen ist es {a.hand_grund.replace(' zum Werfen', '')}. " if a.hand_grund.startswith("zu") else f"{wurf} ") + kat
                    + (f" Mit Fahrwerk würde es ab {tempo(a.v_ab)}{ang} {bahn} abheben." if bahn and not a.fahrwerk else ""),
        "unmöglich": f"Der Schub reicht nicht, um nach dem Start die Höhe zu halten. Zum Abheben wären {tempo(a.v_ab)} nötig.",
    }[a.art]
    st = KRITISCH if a.art == "unmöglich" and not e.schub_angenommen else ACHTUNG if a.art == "Katapult" else INFO if e.schub_angenommen else GUT
    if a.art == "Startbahn" and (rasen.strecke is None or rasen.strecke > 120) and st == GUT:
        st = ACHTUNG
    p.append(Pruefpunkt("Start", st, STARTART[a.art], " ".join(t.split())))


STARTART = {"Startbahn": "von der Startbahn", "Handstart": "aus der Hand", "Katapult": "nur mit Katapult", "unmöglich": "nicht möglich"}


def urteilen(e, p, s, gut_text, zusatz="") -> Bewertung:
    """Ordnet Prüfpunkte und Schwachstellen und bildet das Gesamturteil."""
    s.sort(key=lambda x: -x.schwere)
    p.sort(key=lambda x: RANG[x.status] if x.status in (KRITISCH, ACHTUNG) else 2)
    krit = [x for x in p if x.status == KRITISCH]
    acht = [x for x in p if x.status == ACHTUNG]
    if krit:
        urteil, status = "NICHT FLUGTAUGLICH", KRITISCH
        kurz = "Nicht bestanden: " + ", ".join(x.titel for x in krit) + "."
    elif acht:
        urteil, status = "BEDINGT FLUGTAUGLICH", ACHTUNG
        kurz = "Mit Einschränkungen: " + ", ".join(x.titel for x in acht) + "."
    else:
        urteil, status, kurz = "FLUGTAUGLICH", GUT, gut_text
    return Bewertung(urteil, status, kurz + zusatz, p, s, e.masse_empf - e.v.masse, e.masse_max - e.v.masse)


def _profil_schwaechen(e, s, st_r, wurzel, spitze, fl_r):
    st = [e.streifen[i] for i in st_r]
    if not st:
        return
    # Hinterkante
    kante = np.average([x.kante for x in st], weights=[x.flaechenmass for x in st])
    if kante > 0.013:
        q = fl_r.schnitte[len(fl_r.schnitte) // 2]
        s.append(Schwachstelle(
            "Dicke Flügelhinterkante", 2 if kante > 0.025 else 1,
            f"Im Mittel {z(kante * 100, 1)} % der Flügeltiefe ({z(kante * e.c_ref * 1000, 1)} mm). Dahinter entsteht ein "
            "Nachlauf mit zusätzlichem Widerstand.",
            "Hinterkante auf unter 1 % der Tiefe auslaufen lassen.", q.ende))
    # Zuspitzung
    zu = spitze.tiefe / max(fl_r.tiefen.max(), 1e-9)
    if zu < 0.38 and e.abriss_ort >= 0.45:
        s.append(Schwachstelle(
            "Flügel zu stark zugespitzt", 2,
            f"Die Spitze hat nur {z(zu * 100, 0)} % der größten Tiefe und wird dadurch örtlich überlastet.",
            "Zuspitzung auf 50 bis 70 % ändern.", (spitze.nase + spitze.ende) / 2))
    # Reynoldszahl außen bei Mindestgeschwindigkeit
    re = [x.tiefe * e.v_min / e.v.nue for x in st]
    k = int(np.argmin(re))
    if re[k] < 70_000:
        s.append(Schwachstelle(
            "Sehr kleine Reynoldszahl am Außenflügel", 1,
            f"Re {z(re[k] / 1000, 0)} 000 im Langsamflug: Die Strömung bleibt laminar und löst leicht ab.",
            "Außen größere Tiefe wählen oder einen Turbulator (Zackenband) bei 20 bis 30 % der Tiefe aufkleben.",
            st[k].viertel))
    # Ablösung im Reiseflug laut Profilpolare
    i = int(np.argmin(np.abs(e.ca - e.ca_reise)))
    abl, bla, ver = [], [], []
    for n, x in zip(st_r, st):
        abl.append(np.interp(e.ae[i][n], x.polare.alpha, x.polare.abloesung))
        bla.append(np.interp(e.ae[i][n], x.polare.alpha, x.polare.blase))
        ver.append(np.interp(e.ae[i][n], x.polare.alpha, x.polare.vertrauen))
    abl, bla, ver = map(np.array, (abl, bla, ver))
    k = int(np.argmin(abl))
    fl = np.array([x.flaechenmass for x in st])
    anteil = float(fl[abl < 0.9].sum() / fl.sum())
    if anteil > 0.12:
        o = st[k].nase.mean(0) + abl[k] * (st[k].ende.mean(0) - st[k].nase.mean(0))
        s.append(Schwachstelle(
            "Strömung löst schon im Reiseflug ab", 2 if anteil > 0.4 and abl[k] < 0.8 else 1,
            f"Auf {z(anteil * 100, 0)} % der Spannweite liegt die Strömung nicht bis zur Hinterkante an, am ungünstigsten "
            f"Schnitt nur bis {z(abl[k] * 100, 0)} % der Tiefe.",
            "Dünneres oder weniger gewölbtes Profil verwenden, sonst einen Turbulator bei 25 bis 35 % der Tiefe anbringen.", o))
    elif bla.max() > 0.3:
        k = int(np.argmax(bla))
        s.append(Schwachstelle(
            "Lange laminare Ablöseblase", 1,
            f"Auf {z(bla[k] * 100, 0)} % der Tiefe hebt die Strömung oben kurz ab und legt sich wieder an. Das kostet Widerstand.",
            "Turbulator bei 25 bis 35 % der Tiefe anbringen.", st[k].viertel))
    dk = np.average([x.dicke for x in st], weights=[x.flaechenmass for x in st])
    if dk > 0.16 and e.re_reise < 3e5:
        s.append(Schwachstelle("Sehr dickes Profil", 1, f"{z(dk * 100, 0)} % Dicke bei kleiner Reynoldszahl.",
                               "8 bis 12 % Profildicke sind in diesem Bereich günstiger.", st[len(st) // 2].viertel))
    if np.median(ver) < 0.35:
        s.append(Schwachstelle(
            "Ungewöhnliches Profil", 1,
            "Die Profilform liegt außerhalb des Bereichs, für den die Polaren abgesichert sind. Widerstand und Abriss sind unsicher.",
            "Profil im CAD prüfen (Nase rund, Hinterkante spitz).", st[len(st) // 2].viertel))


def _rumpf_schwaechen(e, s, ges, ant_r):
    teile = e.koerper[1:]
    an = sum(k.cw_flaeche for k in teile) / e.s_ref / ges
    if an > 0.05:
        k = max(teile, key=lambda x: x.cw_flaeche)
        s.append(Schwachstelle(
            "Anbauteile bremsen", 2 if an > 0.15 else 1,
            f"{len(teile)} Teile außerhalb des Rumpfs, z. B. Fahrwerk, verursachen {z(an * 100, 0)} % des Widerstands."
            if len(teile) > 1 else f"Ein Teil außerhalb des Rumpfs verursacht {z(an * 100, 0)} % des Widerstands.",
            "Teile verkleiden, einziehen oder in den Rumpf verlegen.", k.mitte))
    if e.koerper:
        k = e.koerper[0]
        z0 = float(k.mitte[2])
        if k.stumpf > 0.3:
            s.append(Schwachstelle(
                "Stumpfe Rumpfnase", 2 if k.nase / e.s_ref / ges > 0.08 else 1,
                f"Die flache Stirnseite staut die Luft auf. Anteil am Gesamtwiderstand: {z(k.nase / e.s_ref / ges * 100, 0)} %.",
                "Nase abrunden oder eine Haube vorsetzen.", np.array([0.0, 0.0, z0])))
        if k.heckwinkel > 21 or k.heck / e.s_ref / ges > 0.03:
            s.append(Schwachstelle(
                "Strömung löst am Rumpfheck ab", 2 if k.heck / e.s_ref / ges > 0.08 else 1,
                (f"Das Heck zieht sich mit {z(k.heckwinkel, 0)}° ein, mehr als etwa 20° schafft die Strömung nicht. "
                 if k.heckwinkel > 21 else "Das Heck endet stumpf. ")
                + f"Anteil am Gesamtwiderstand: {z(k.heck / e.s_ref / ges * 100, 0)} %.",
                "Heck schlanker auslaufen lassen (höchstens 12 bis 15° je Seite).", np.array([k.heck_x, 0.0, z0])))
    if ant_r > 0.45 and not any("Rumpf" in x.titel for x in s):
        s.append(Schwachstelle("Rumpf verursacht viel Widerstand", 1, f"{z(ant_r * 100, 0)} % des Gesamtwiderstands.",
                               "Querschnitt verkleinern und Oberfläche glatt halten.", e.koerper[0].mitte))


def _aus_simulation(e, s, a):
    for name, grenze, titel in (("fluegel", 0.05, "Ablösung auf Flügel oder Leitwerk"), ("rumpf", 0.05, "Ablösung am Rumpf")):
        if name in a and a[name][0] > grenze:
            an, ort = a[name]
            s.append(Schwachstelle(
                titel + " (3D-Simulation)", 2 if an > 0.15 else 1,
                f"In der 3D-Strömung ist auf {z(an * 100, 0)} % dieser Oberfläche die Strömung abgerissen oder läuft zurück.",
                "Die roten Bereiche in der Ansicht „Ablösung“ zeigen, wo die Form geändert werden sollte.", ort, True))
