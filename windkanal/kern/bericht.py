"""Bericht als PDF und Kennwerte als CSV."""
from __future__ import annotations

import csv
import html

import numpy as np

from .. import APP_NAME, __version__
from .bewertung import Bewertung, laenge, masse, tempo, z

URTEIL_FARBE = {"gut": "#1E8E4E", "achtung": "#B26A00", "kritisch": "#C62828", "info": "#2B66B1"}
URTEIL_WORT = {"gut": "bestanden", "achtung": "Einschränkung", "kritisch": "nicht bestanden", "info": "Hinweis"}


def kennwerte(e, b: Bewertung, sim=None) -> list[tuple[str, str, str]]:
    """Alle Kennwerte als (Gruppe, Bezeichnung, Wert)."""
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
        ("Leistung", "Mindestgeschwindigkeit", tempo(e.v_min)), ("Leistung", "Reisegeschwindigkeit", tempo(e.v_reise)),
        ("Leistung", "Geschwindigkeit bestes Gleiten", tempo(e.v_gleit)),
        ("Leistung", "Gleitzahl", z(e.gleitzahl, 1)), ("Leistung", "Geringstes Sinken", f"{z(e.sink_min, 2)} m/s"),
        ("Leistung", "Schubbedarf im Reiseflug", f"{z(e.schub_reise, 2)} N"),
        ("Leistung", "Flugleistung im Reiseflug", f"{z(e.leistung_reise, 1)} W"),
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
        ("Stabilität", "Leitwerksvolumen Höhe / Seite", f"{z(e.v_hlw, 2)} / {z(e.v_slw, 3)}"),
        ("Stabilität", "Cnβ / Clβ (je rad)", f"{z(e.cn_beta, 3)} / {z(e.cl_beta, 3)}"),
        ("Belastung", "Biegemoment Flügelwurzel, Geradeausflug", f"{z(e.wurzelmoment, 2)} Nm"),
        ("Belastung", "Biegemoment Flügelwurzel, 4-faches Lastvielfaches", f"{z(4 * e.wurzelmoment, 2)} Nm"),
    ]
    if sim is not None:
        ca = float(np.interp(sim.alpha, e.alpha[: e.i_max + 1], e.ca[: e.i_max + 1]))
        w += [("3D-Simulation", "Zellen", f"{z(sim.zellen / 1e6, 1)} Mio. ({z(sim.zellen_je_tiefe, 0)} je Flügeltiefe)"),
              ("3D-Simulation", "Anstellwinkel", f"{z(sim.alpha, 1)}°"),
              ("3D-Simulation", "Auftriebsbeiwert der Simulation", z(sim.ca, 3)),
              ("3D-Simulation", "Auftriebsbeiwert der Hauptrechnung", z(ca, 3)),
              ("3D-Simulation", "Abweichung", f"{z((sim.ca / ca - 1) * 100, 0)} %" if abs(ca) > 0.05 else "–"),
              ("3D-Simulation", "Rechenzeit", f"{z(sim.dauer, 0)} s")]
    return w


GRENZEN = ("Die Rechnung prüft die Aerodynamik des gezeichneten Modells. Festigkeit, Flattern, Ruderwirkung im Detail, "
           "Propellerstrahl und Bauqualität sind nicht enthalten. Verfahren dieser Art treffen den Auftrieb in der Regel auf etwa "
           "10 bis 20 %, Abriss und Gesamtwiderstand auch schlechter. Das Ergebnis ersetzt keine Flugerprobung und ist keine "
           "Zulassung für bemannte Luftfahrzeuge.")


def als_csv(pfad, e, b, sim=None):
    with open(pfad, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Gruppe", "Kennwert", "Wert"])
        w.writerows(kennwerte(e, b, sim))
        w.writerow([])
        w.writerow(["Anstellwinkel [°]", "Auftriebsbeiwert", "Widerstandsbeiwert", "davon induziert", "Nickmoment (Schwerpunkt)"])
        cm = e.cm
        for i in range(len(e.alpha)):
            w.writerow([z(e.alpha[i], 1), z(e.ca[i], 4), z(e.cw[i], 5), z(e.cwi[i], 5), z(cm[i], 4)])


def als_html(e, b, sim, bilder: list[str]) -> str:
    """bilder: Namen der im Dokument hinterlegten Bilder (erstes = 3D-Ansicht)."""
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
    dia = "".join(f"<td><img src='{n}' width='300'></td>" + ("</tr><tr>" if i % 2 else "") for i, n in enumerate(bilder[1:]))
    bild = f"<p align='center'><img src='{bilder[0]}' width='420'></p>" if bilder and bilder[0] else ""
    return f"""<html><body style='font-family: "Segoe UI", "DejaVu Sans"; font-size: 8.5pt; color: #1A1E24;'>
<p style='font-size: 8pt; color: #66707C;'>{APP_NAME} v{__version__}</p>
<p style='font-size: 17pt;'><b>Strömungsanalyse „{h(e.f.name)}“</b></p>
<p style='font-size: 14pt; color: {URTEIL_FARBE[b.status]};'><b>{b.urteil}</b></p>
<p>{h(b.kurz)}</p>
<p>Gewicht {masse(e.v.masse)} · Nutzlast empfohlen {masse(max(b.nutzlast_empf, 0))}, höchstens {masse(max(b.nutzlast_max, 0))} ·
Mindestgeschwindigkeit {tempo(e.v_min)} · Reise {tempo(e.v_reise)}</p>
{bild}
<p style='font-size: 12pt;'><b>Aerodynamische Schwachstellen</b></p>
<table cellpadding='4' cellspacing='0' width='100%'>{schw}</table>
<p style='font-size: 12pt;'><b>Prüfpunkte</b></p>
<table cellpadding='4' cellspacing='0' width='100%'>{zeilen}</table>
<p style='font-size: 12pt; page-break-before: always;'><b>Diagramme</b></p>
<table cellpadding='4' width='100%'><tr>{dia}</tr></table>
<p style='font-size: 12pt;'><b>Grenzen der Rechnung</b></p><p>{GRENZEN}</p>
<p style='font-size: 12pt; page-break-before: always;'><b>Kennwerte</b></p>
<table cellpadding='2' cellspacing='0' width='100%'>{tab}</table>
</body></html>"""
