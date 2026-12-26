"""Bericht als PDF und Kennwerte als CSV."""
from __future__ import annotations

import csv
import html
import re

import numpy as np

from .. import APP_NAME, __version__
from .aero import G
from .bewertung import STARTART, Bewertung, laenge, masse, rollstrecke, schub, tempo, z
from .leitwerk import uebersicht

URTEIL_FARBE = {"gut": "#1E8E4E", "achtung": "#B26A00", "kritisch": "#C62828", "info": "#2B66B1"}
URTEIL_WORT = {"gut": "bestanden", "achtung": "Einschränkung", "kritisch": "nicht bestanden", "info": "Hinweis"}


def kennwerte(e, b: Bewertung, sim=None) -> list[tuple[str, str, str]]:
    """Alle Kennwerte als (Gruppe, Bezeichnung, Wert)."""
    if e.typ == "drohne":
        return _kennwerte_drohne(e, b, sim)
    f, v = e.f, e.v
    w = [
        ("Geometrie", "Spannweite", laenge(f.spannweite)), ("Geometrie", "Länge", laenge(f.laenge)),
        ("Geometrie", "Höhe", laenge(f.hoehe)), ("Geometrie", "Flügelfläche", f"{z(e.s_ref * 100, 2)} dm²"),
        ("Geometrie", "Bezugsflügeltiefe", laenge(e.c_ref)), ("Geometrie", "Streckung", z(e.streckung, 2)),
        ("Geometrie", "Körpervolumen", f"{z(f.volumen * 1e6, 0)} cm³"),
        ("Geometrie", "Oberfläche Rumpf und Anbauteile", f"{z(sum(k.oberflaeche for k in f.koerper) * 100, 1)} dm²"),
        ("Gewicht", "Abfluggewicht", masse(v.masse)), ("Gewicht", "Flächenbelastung", f"{z(e.flaechenbelastung * 10, 1)} g/dm²"),
        ("Gewicht", "Flächen-Kubik-Belastung", f"{z(e.wcl, 1)} kg/m³ ({e.wcl_text})"),
        ("Gewicht", "Empfohlenes Gesamtgewicht bis", masse(e.masse_empf)),
        ("Gewicht", "Höchstes Gesamtgewicht", f"{masse(e.masse_max)} (Grenze: {e.grenze_text})"),
        ("Gewicht", "Nutzlast empfohlen", masse(max(b.nutzlast_empf, 0))),
        ("Gewicht", "Nutzlast höchstens", masse(max(b.nutzlast_max, 0))),
        ("Leistung", "Höchstgeschwindigkeit im Horizontalflug", _vmax(e)),
        ("Leistung", "Standschub", schub(e.schub_max) + _herkunft(e)),
        ("Leistung", "Propeller", _propeller_flugzeug(e)),
        *_motor("Leistung", e),
        ("Leistung", "Bestes Steigen", f"{z(max(e.steigen, 0), 1)} m/s"),
        ("Leistung", "Mindestgeschwindigkeit", tempo(e.v_min)), ("Leistung", "Reisegeschwindigkeit", tempo(e.v_reise)),
        ("Leistung", "Geschwindigkeit bestes Gleiten", tempo(e.v_gleit)),
        ("Leistung", "Gleitzahl", z(e.gleitzahl, 1)), ("Leistung", "Geringstes Sinken", f"{z(e.sink_min, 2)} m/s"),
        ("Leistung", "Schubbedarf im Reiseflug", f"{schub(e.schub_reise)} ({z(e.schub_reise, 2)} N)"),
        ("Leistung", "Flugleistung im Reiseflug", f"{z(e.leistung_reise, 1)} W"),
        *_start_flugzeug(e.start),
        ("Beiwerte", "Höchster Auftriebsbeiwert", z(e.ca_max, 2)),
        ("Beiwerte", "Anstellwinkel beim Abriss", f"{z(e.alpha_warn, 1)}°"),
        ("Beiwerte", "Ort des ersten Abrisses", f"{z(e.abriss_ort * 100, 0)} % der Halbspannweite, {e.abriss_seite}"),
        ("Beiwerte", "Auftriebsbeiwert im Reiseflug", z(e.ca_reise, 3)),
        ("Beiwerte", "Widerstandsbeiwert im Reiseflug", z(e.cw_reise, 4)),
        ("Beiwerte", "Anstellwinkel im Reiseflug", f"{z(e.alpha_reise, 1)}°"),
        ("Beiwerte", "Auftriebsanstieg", f"{z(e.ca_alpha * np.pi / 180, 3)} je Grad"),
        ("Beiwerte", "Reynoldszahl", f"{z(round(e.re_reise, -3), 0)}"),
        ("Stabilität", "Neutralpunkt", f"{laenge(e.x_np)} hinter der Nase"),
        ("Stabilität", "Empfohlener Schwerpunkt", f"{laenge(e.x_sp_empf)} hinter der Nase"),
        ("Stabilität", "Erlaubter Bereich", f"{laenge(e.x_sp_vorn)} bis {laenge(e.x_sp_hinten)}"),
        ("Stabilität", "CAD-Schwerpunkt (volles Volumen)", f"{laenge(f.schwerpunkt_cad[0])} hinter der Nase"),
        ("Stabilität", "Stabilitätsmaß", f"{z(e.stabilitaet, 1)} %"),
        ("Stabilität", "Leitwerk", uebersicht(f.flaechen)),
        *([("Stabilität", "V-Leitwerk", f"nach {'oben' if f.v_leitwerk > 0 else 'unten'}, jede Hälfte {z(abs(f.v_leitwerk), 0)}° zur Waagrechten")]
          if f.v_leitwerk else []),
        ("Stabilität", "Leitwerksvolumen Höhe / Seite", f"{z(e.v_hlw, 2)} / {z(e.v_slw, 3)}"),
        ("Stabilität", "Cnβ / Clβ (je rad)", f"{z(e.cn_beta, 3)} / {z(e.cl_beta, 3)}"),
        ("Belastung", "Biegemoment Flügelwurzel, Geradeausflug", f"{z(e.wurzelmoment, 2)} Nm"),
        ("Belastung", "Biegemoment Flügelwurzel, 4-faches Lastvielfaches", f"{z(4 * e.wurzelmoment, 2)} Nm"),
    ]
    if sim is not None:
        ca = float(np.interp(sim.alpha, e.alpha[: e.i_max + 1], e.ca[: e.i_max + 1]))
        w += [("3D-Simulation", "Zellen", f"{z(sim.zellen / 1e6, 1)} Mio. ({z(sim.zellen_je_tiefe, 0)} je Flügeltiefe)"),
              ("3D-Simulation", "Flugzustand", f"{sim.zustand}, {tempo(sim.v_flug)}"),
              ("3D-Simulation", "Anstellwinkel", f"{z(sim.alpha, 1)}°"),
              ("3D-Simulation", "Auftriebsbeiwert der Simulation", z(sim.ca, 3)),
              ("3D-Simulation", "Auftriebsbeiwert der Hauptrechnung", z(ca, 3)),
              ("3D-Simulation", "Abweichung", f"{z((sim.ca / ca - 1) * 100, 0)} %" if abs(ca) > 0.05 else "–"),
              ("3D-Simulation", "Rechenzeit", f"{z(sim.dauer, 0)} s")]
    return w


def _herkunft(e) -> str:
    return " (angenommen)" if e.schub_angenommen else " (aus dem Motor berechnet)" if e.motor else ""


def _motor(gruppe, e):
    if e.motor is None:
        return []
    m, g = e.motor, e.vollgas
    return [
        (gruppe, "Motor", f"{m.text}, Stator {z(m.stator_d, 0)} × {z(m.stator_h, 1 if m.stator_h % 1 else 0)} mm"
         + (" (aus den Außenmaßen geschätzt)" if m.aussenmass else "")),
        (gruppe, "Akku", f"{m.zellen}S, {z(m.spannung, 1)} V unter Last" + (" (Zellenzahl angenommen)" if m.zellen_angenommen else "")),
        (gruppe, "Blätter je Propeller", str(e.blaetter) + (f" ({e.blaetter_art})" if e.typ == "drohne" else "" if e.v.blaetter else " (angenommen)")),
        (gruppe, "Drehzahl bei Vollgas im Stand", f"{z(round(g.drehzahl, -2), 0)} U/min"),
        (gruppe, "Strom je Motor bei Vollgas im Stand", f"{z(g.strom, 0)} A ({z(g.auslastung * 100, 0)} % der kurzzeitigen Belastbarkeit)"),
        (gruppe, "Elektrische Leistung je Motor", f"{z(round(g.leistung, -1), 0)} W")]


def _start_flugzeug(a):
    w = [("Start", "Startart", STARTART[a.art]), ("Start", "Abhebegeschwindigkeit", tempo(a.v_ab)),
         ("Start", "Fahrwerk", f"{'vorhanden' if a.fahrwerk else 'nicht vorhanden'} ({a.fahrwerk_art})")]
    for name, r in a.rollen.items():
        w.append(("Start", f"Rollstrecke auf {'Asphalt' if name == 'Asphalt' else 'kurzem Rasen'}",
                  rollstrecke(r) + (f" in {z(r.zeit, 1)} s" if r.strecke else "")))
    w += [("Start", "Steigwinkel nach dem Abheben", f"{z(max(a.steigwinkel, 0), 0)}°"),
          ("Start", "Nötige Wurfgeschwindigkeit", tempo(a.v_wurf) if a.v_wurf else "nicht möglich"),
          ("Start", "Wurfgeschwindigkeit von Hand", f"etwa {tempo(a.v_hand)}")]
    if a.v_katapult:
        w.append(("Start", "Katapult", f"{tempo(a.v_katapult)}, {z(a.energie, 0)} J, {z(a.beschleunigung, 1)}-fache Erdbeschleunigung auf 2 m"))
    return w


def _start_drohne(a):
    if a is None:
        return [("Start", "Start", "Schub reicht nicht")]
    w = [("Start", "Schub beim Abheben", f"{z(a.schub_ab * 100, 0)} % des Höchstschubs"),
         ("Start", "Beginn des Übergangs", f"nach {z(a.t_uebergang, 1)} s in {z(a.h_uebergang, 1)} m Höhe"),
         ("Start", "Größte Neigung im Übergang", f"{z(float(a.neigung.max()), 0)}°"),
         ("Start", "Größte Beschleunigung nach vorn", f"{z(a.a_max, 1)} m/s²")]
    w += [("Start", f"Vom Abheben bis {n} km/h", f"{z(t, 1)} s") for n, t in ((50, a.t_50), (100, a.t_100)) if t]
    return w + [("Start", "Zeit bis 95 % der Höchstgeschwindigkeit", f"{z(a.t_ende, 1)} s"),
                ("Start", "Strecke bis 95 % der Höchstgeschwindigkeit", f"{z(a.weg, 0)} m")]


def _vmax(e) -> str:
    if not e.v_max:
        return "Schub reicht nicht"
    return f"{tempo(e.v_max)} (Bereich {tempo(e.v_max_bereich[0])} bis {tempo(e.v_max_bereich[1])})" + \
        (" mit angenommenem Schub" if e.schub_angenommen else "")


def _propeller_flugzeug(e) -> str:
    d, st = e.propeller
    art = "" if not e.propeller_angenommen else " (Steigung angenommen)" if e.v.durchmesser else " (angenommen)"
    r = e.f.rotoren
    return (f"{len(r)} × " if len(r) > 1 else "") + f"{z(d / 0.0254, 1)} × {z(st / 0.0254, 1)} Zoll{art}" + \
        (", im CAD markiert" + (" (Scheibe)" if r[0].scheibe else "") if r else "")


def _kennwerte_drohne(e, b, sim):
    from .bewertung_drohne import drehrichtung_text, motorname
    f, v = e.f, e.v
    r = f.rotoren[0]
    w = [
        ("Geometrie", "Breite × Länge × Höhe", f"{laenge(f.spannweite)} × {laenge(f.laenge)} × {laenge(f.hoehe)}"),
        ("Geometrie", "Achsabstand (Diagonale)", laenge(f.achsabstand)),
        ("Geometrie", "Motoren erkannt an", f.quelle),
        ("Geometrie", "Propeller", f"{z(2 * r.radius / 0.0254, 1)} × {z(e.steigung / 0.0254, 1)} Zoll"
         + f" (Steigung {e.steigung_art})"),
        ("Geometrie", "Propellerfläche zusammen", f"{z(e.rotorflaeche * 100, 1)} dm²"),
        ("Geometrie", "Rahmenvolumen im CAD", f"{z(f.volumen * 1e6, 0)} cm³"),
        ("Geometrie", "Stirnfläche / Seitenfläche / Fläche von oben",
         f"{z(f.a_vorn * 1e4, 0)} / {z(f.a_seite * 1e4, 0)} / {z(f.a_oben * 1e4, 0)} cm²"),
        ("Gewicht", "Abfluggewicht", masse(v.masse)),
        ("Gewicht", "Empfohlenes Gesamtgewicht bis", masse(e.masse_empf)), ("Gewicht", "Höchstes Gesamtgewicht", masse(e.masse_max)),
        ("Gewicht", "Nutzlast empfohlen", masse(max(b.nutzlast_empf, 0))), ("Gewicht", "Nutzlast höchstens", masse(max(b.nutzlast_max, 0))),
        ("Schub", "Standschub aller Motoren", schub(e.schub_max) + _herkunft(e)),
        ("Schub", "Standschub je Motor", schub(e.schub_max / 4)),
        *_motor("Schub", e),
        ("Schub", "Verlust durch Rahmenteile im Propellerstrahl", f"{z(e.verlust * 100, 1)} %"),
        ("Schub", "Schub-Gewicht-Verhältnis", f"{z(e.schub_netto / (v.masse * G), 2)} : 1"),
        ("Schweben", "Schub im Schweben", f"{z(e.last_schweben * 100, 0)} % des Höchstschubs"),
        ("Schweben", "Abwind unter den Propellern", f"{z(2 * e.v_i, 1)} m/s"),
        ("Schweben", "Wellenleistung im Schweben", f"{z(e.leistung_schweben, 0)} W"),
        ("Schweben", "Drehmoment je Propeller", f"{z(float(np.mean(e.drehmoment)) * 100, 1)} Ncm"),
        ("Schweben", "Drehrichtung", drehrichtung_text(f.rotoren)),
        ("Schweben", "Giermoment aller vier zusammen", f"{z(abs(float(e.drehmoment @ [r.drehsinn for r in f.rotoren])) * 100, 1)} Ncm (hebt sich auf)"),
        ("Schweben", "Bestes Steigen", f"{z(e.steigen, 1)} m/s"),
        *_start_drohne(e.start),
        ("Horizontalflug", "Höchstgeschwindigkeit im Horizontalflug", _vmax(e)),
        ("Horizontalflug", "Neigung bei Höchstgeschwindigkeit", f"{z(e.neigung_max, 0)}° ({e.grenze_text})"),
        ("Horizontalflug", "Sparsamste Reisegeschwindigkeit" if not v.geschwindigkeit else "Reisegeschwindigkeit", tempo(e.v_reise)),
        ("Horizontalflug", "Neigung im Reiseflug", f"{z(e.neigung_reise, 0)}°"),
        ("Horizontalflug", "Wellenleistung im Reiseflug", f"{z(float(np.interp(e.v_reise, e.v_reihe, e.leistung)), 0)} W"),
        ("Horizontalflug", "Widerstandsflächen längs / quer / von oben",
         " / ".join(z(x * 1e4, 0) for x in f.cwa) + " cm²"),
        ("Schwerpunkt", "Lage zur Motormitte" + ("" if e.sp_vorgegeben else " (CAD, volles Volumen)"),
         f"{laenge(abs(e.sp[0]))} {'davor' if e.sp[0] < 0 else 'dahinter'}, {laenge(abs(e.sp[1]))} {'rechts' if e.sp[1] > 0 else 'links'}"),
    ]
    w += [("Schwerpunkt", f"Last Motor {motorname(x)}", f"{z(a * 100, 1)} %") for x, a in zip(f.rotoren, e.motorlast)]
    if sim is not None and sim.start is not None:
        w += [("3D-Simulation", "Zellen", f"{z(sim.zellen / 1e6, 1)} Mio. ({z(sim.zellen_je_tiefe, 0)} je Propellerdurchmesser)"),
              ("3D-Simulation", "Flugzustand", "kompletter Start"), ("3D-Simulation", "Rechenzeit", f"{z(sim.dauer, 0)} s")]
    elif sim is not None:
        w += [("3D-Simulation", "Zellen", f"{z(sim.zellen / 1e6, 1)} Mio. ({z(sim.zellen_je_tiefe, 0)} je Propellerdurchmesser)"),
              ("3D-Simulation", "Flugzustand", f"{sim.zustand}, {tempo(sim.v_flug)}")]
        if sim.v_flug > 0:
            a = np.radians(sim.alpha)
            d = float(sim.kraft @ np.array([np.cos(a), 0, np.sin(a)]))
            h = sum(float(np.interp(sim.v_flug, e.v_reihe, e.anteile[:, i])) for i in (0, 1))
            w += [("3D-Simulation", "Neigung", f"{z(-sim.alpha, 0)}°"),
                  ("3D-Simulation", "Widerstand des Rahmens, Simulation", f"{z(d, 2)} N"),
                  ("3D-Simulation", "Widerstand des Rahmens, Hauptrechnung", f"{z(h, 2)} N")]
        else:
            w += [("3D-Simulation", "Abwind drückt auf den Rahmen mit", f"{z(max(-float(sim.kraft[2]), 0), 2)} N")]
        w.append(("3D-Simulation", "Rechenzeit", f"{z(sim.dauer, 0)} s"))
    return w


GRENZEN_DROHNE = (
    "Die Rechnung prüft die Aerodynamik des gezeichneten Quadrocopters: Schub, Schweben, Horizontalflug und Schwerpunkt. Festigkeit, "
    "Schwingungen, Akku, Motortemperatur und die Einstellung des Flugreglers sind nicht enthalten. Der Schub bei Tempo folgt aus "
    "mittleren Propellerdaten, der Widerstand kantiger Rahmen ist auf etwa ±30 % bekannt. Schub aus einer Motorbezeichnung trifft "
    "Herstellermessungen auf etwa 15 %, einzelne Werte weichen stärker ab. Die Höchstgeschwindigkeit ist deshalb als "
    "Bereich angegeben. Das Ergebnis ersetzt keine Flugerprobung.")
GRENZEN = ("Die Rechnung prüft die Aerodynamik des gezeichneten Modells. Festigkeit, Flattern, Ruderwirkung im Detail "
           "und Bauqualität sind nicht enthalten. Den Propellerstrahl zeigt nur die 3D-Simulation, die Kennwerte gelten ohne ihn. Die Höchstgeschwindigkeit hängt stark vom Propeller ab, ohne dessen Maße ist sie "
           "nur eine Schätzung. Schub aus einer Motorbezeichnung trifft Herstellermessungen auf etwa 15 %, einzelne Werte weichen stärker ab. "
           "Rollstrecke und Handstart gelten bei Windstille, Gegenwind verkürzt beides. Verfahren dieser Art treffen den Auftrieb in der Regel auf etwa "
           "10 bis 20 %, Abriss und Gesamtwiderstand auch schlechter. Das Ergebnis ersetzt keine Flugerprobung und ist keine "
           "Zulassung für bemannte Luftfahrzeuge.")


def als_csv(pfad, e, b, sim=None):
    with open(pfad, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Gruppe", "Kennwert", "Wert"])
        w.writerows(kennwerte(e, b, sim))
        w.writerow([])
        if e.typ == "drohne":
            if e.start is not None:
                a = e.start
                w.writerow(["Zeit [s]", "Weg [m]", "Höhe [m]", "Tempo vorwärts [km/h]", "Steigen [m/s]", "Neigung [°]", "Schub [kg]", "Schub [% des verfügbaren]"])
                for i in range(0, len(a.t), 25):
                    w.writerow([z(a.t[i], 2), z(a.x[i], 2), z(a.h[i], 2), z(a.vx[i] * 3.6, 1), z(a.vz[i], 2), z(a.neigung[i], 1),
                                z(a.schub[i] / G, 3), z(a.anteil[i] * 100, 0)])
                w.writerow([])
            w.writerow(["Geschwindigkeit [km/h]", "Neigung [°]", "nötiger Schub [kg]", "verfügbarer Schub [kg]", "Wellenleistung [W]"])
            for i in range(len(e.v_reihe)):
                w.writerow([z(e.v_reihe[i] * 3.6, 1), z(e.neigung[i], 1), z(e.schub[i] / G, 3), z(e.schub_verf[i] / G, 3), z(e.leistung[i], 0)])
            return
        w.writerow(["Anstellwinkel [°]", "Auftriebsbeiwert", "Widerstandsbeiwert", "davon induziert", "Nickmoment (Schwerpunkt)"])
        cm = e.cm
        for i in range(len(e.alpha)):
            w.writerow([z(e.alpha[i], 1), z(e.ca[i], 4), z(e.cw[i], 5), z(e.cwi[i], 5), z(cm[i], 4)])
        for name, r in e.start.rollen.items():
            if r.strecke is not None:
                w.writerow([])
                w.writerow([f"Rollstrecke {name} [m]", "Geschwindigkeit [km/h]"])
                for i in range(0, len(r.weg), 21):
                    w.writerow([z(r.weg[i], 2), z(r.tempo[i] * 3.6, 1)])


def als_html(e, b, sim, bilder: list[str], schrift=1.0) -> str:
    """bilder: Namen der im Dokument hinterlegten Bilder (erstes = 3D-Ansicht). schrift: Faktor auf alle Schriftgrößen."""
    h = html.escape
    zeilen = "".join(
        f"<tr><td width='16%'><font color='{URTEIL_FARBE[p.status]}'><b>{URTEIL_WORT[p.status]}</b></font></td>"
        f"<td width='20%'><b>{h(p.titel)}</b><br>{h(p.wert)}</td><td>{h(p.text)}</td></tr>" for p in b.punkte)
    schw = "".join(
        f"<tr><td width='14%'><b>{('', 'gering', 'deutlich', 'kritisch')[s.schwere]}</b></td><td width='26%'><b>{h(s.titel)}</b></td>"
        f"<td>{h(s.text)}<br><i>Abhilfe:</i> {h(s.abhilfe)}</td></tr>" for s in b.schwachstellen) or \
        "<tr><td>Keine auffälligen Schwachstellen gefunden.</td></tr>"
    kw = kennwerte(e, b, sim)
    tab, gruppe = "", ""
    for g, n, w in kw:
        if g != gruppe:
            tab += f"<tr><td colspan='2' bgcolor='#EEF2F4'><b>{h(g)}</b></td></tr>"
            gruppe = g
        tab += f"<tr><td width='50%'>{h(n)}</td><td>{h(w)}</td></tr>"
    dia = "".join(f"<td><img src='{n}' width='{240 if len(bilder) > 9 else 300}'></td>" + ("</tr><tr>" if i % 2 else "") for i, n in enumerate(bilder[1:]))
    bild = f"<td width='262' align='right'><img src='{bilder[0]}' width='250'></td>" if bilder and bilder[0] else ""
    drohne = e.typ == "drohne"
    grenzen = GRENZEN_DROHNE if drohne else GRENZEN
    a = e.start
    if drohne:
        tempo_zeile = f"Reise {tempo(e.v_reise)} · Steigen {z(e.steigen, 1)} m/s" + \
            (f"<br>Start: nach {z(a.t_ende, 1)} s und {z(a.weg, 0)} m im schnellen Vorwärtsflug" if a else "")
    else:
        tempo_zeile = f"Mindestgeschwindigkeit {tempo(e.v_min)} · Reise {tempo(e.v_reise)}<br>Start {STARTART[a.art]}, Abheben ab {tempo(a.v_ab)}"
    seite = f"""<html><body style='font-family: "Segoe UI", "Helvetica Neue", "DejaVu Sans"; font-size: 8.5pt; color: #1A1E24;'>
<table cellpadding='0' cellspacing='0' width='100%'><tr><td>
<p style='font-size: 8pt; color: #66707C;'>{APP_NAME} v{__version__}</p>
<p style='font-size: 17pt;'><b>Strömungsanalyse „{h(e.f.name)}“</b></p>
<p style='font-size: 14pt; color: {URTEIL_FARBE[b.status]};'><b>{b.urteil}</b></p>
<p>{h(b.kurz)}</p>
<p>Gewicht {masse(e.v.masse)} · Schub {schub(e.schub_max)}{_herkunft(e)} ·
Nutzlast empfohlen {masse(max(b.nutzlast_empf, 0))}, höchstens {masse(max(b.nutzlast_max, 0))}<br>
<b>Höchstgeschwindigkeit im Horizontalflug: {_vmax(e)}</b> · {tempo_zeile}</p>
</td>{bild}</tr></table>
<p style='font-size: 12pt;'><b>Aerodynamische Schwachstellen</b></p>
<table cellpadding='4' cellspacing='0' width='100%'>{schw}</table>
<p style='font-size: 12pt;'><b>Prüfpunkte</b></p>
<table cellpadding='3' cellspacing='0' width='100%'>{zeilen}</table>
<p style='font-size: 12pt; page-break-before: always;'><b>Diagramme</b></p>
<table cellpadding='4' width='100%'><tr>{dia}</tr></table>
<p style='font-size: 12pt;'><b>Grenzen der Rechnung</b></p><p>{grenzen}</p>
<p style='font-size: 12pt; page-break-before: always;'><b>Kennwerte</b></p>
<table cellpadding='2' cellspacing='0' width='100%'>{tab}</table>
</body></html>"""
    return re.sub(r"(font-size: )([\d.]+)pt", lambda m: f"{m[1]}{float(m[2]) * schrift:g}pt", seite)
