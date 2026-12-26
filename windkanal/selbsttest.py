"""Selbsttest der fertigen exe (für GitHub Actions und das Offline-Kit): rechnet ein Flugzeug und einen Quadrocopter durch."""
from __future__ import annotations

import os
import re
import sys
import tempfile
import time
import traceback


def wie_solidworks(text: str) -> str:
    """Schreibt eine STEP-Datei so um, wie SolidWorks sie ausgibt: #1 = CARTESIAN_POINT ( 'NONE',  ( 1.0, 2.0, 3.0 ) ) ;"""
    kopf, daten = text.split("DATA;", 1)
    daten, ende = daten.split("ENDSEC;", 1)
    teile = re.split(r"('(?:[^']|'')*')", daten)                    # was in Hochkommas steht, bleibt unverändert
    platz = {"(": " ( ", ")": " ) ", ",": ",  ", "=": " = ", ";": ";\n"}
    for k in range(0, len(teile), 2):
        teile[k] = re.sub(r"\s*([(),=;])\s*", lambda f: platz[f[1]], teile[k])
    return kopf + "DATA;\n" + "".join(teile) + "ENDSEC;" + ende


def laufen(protokoll: str | None = None) -> int:
    zeilen, fehler = [], 0

    def sage(t):
        zeilen.append(t)
        try:
            print(t, flush=True)
        except Exception:  # noqa: BLE001
            pass

    def pruefe(name, ok, wert=""):
        nonlocal fehler
        fehler += 0 if ok else 1
        sage(f"[{'OK' if ok else 'FEHLER'}] {name}" + (f": {wert}" if wert else ""))

    try:
        from . import APP_NAME, __version__
        from .app import ressource
        sage(f"{APP_NAME} v{__version__} – Selbsttest, Python {sys.version.split()[0]}, {os.cpu_count()} Kerne")
        import numpy as np

        from .kern import aero, anzeigenetz, bewertung, drohne, geometrie, leitwerk, oberflaeche, propeller, simulation, step_gross, step_lader
        t = time.time()
        m = step_lader.lade_im_prozess(ressource("beispiele", "Trainer-1400.stp"))
        pruefe("STEP lesen (eigener Prozess)", m.anzahl_koerper == 4 and len(m.dreiecke) > 5000,
               f"{len(m.dreiecke)} Dreiecke, {time.time() - t:.1f} s")
        t = time.time()
        with tempfile.TemporaryDirectory(prefix="windkanal_", ignore_cleanup_errors=True) as ordner:
            d = step_gross.lade(ressource("beispiele", "Quadro-230.stp"), ordner, step_lader._aufruf, zahl=2)
        pruefe("Große STEP-Dateien paketweise lesen", d is not None and len(d["volumen"]) == 21 and d["verloren"] == 0
               and abs(d["volumen"].sum() / 257_600 - 1) < 0.01,
               "None" if d is None else f"{len(d['dreiecke'])} Dreiecke, {len(d['volumen'])} Körper, {time.time() - t:.1f} s")
        t = time.time()
        with tempfile.TemporaryDirectory(prefix="windkanal_", ignore_cleanup_errors=True) as ordner:
            with open(ressource("beispiele", "Trainer-1400.stp"), encoding="latin-1") as q, open(os.path.join(ordner, "sw.stp"), "w", encoding="latin-1") as z:
                z.write(wie_solidworks(q.read()))
            os.mkdir(os.path.join(ordner, "o"))
            d = step_gross.lade(os.path.join(ordner, "sw.stp"), os.path.join(ordner, "o"), step_lader._aufruf, zahl=2)
        pruefe("Schreibweise von SolidWorks lesen", d is not None and d["verloren"] == 0 and abs(d["volumen"].sum() / m.volumen.sum() - 1) < 0.01,
               "None" if d is None else f"{len(d['dreiecke'])} Dreiecke, {len(d['volumen'])} Körper, {time.time() - t:.1f} s")
        pruefe("Flugzeug nicht als Quadrocopter erkannt", drohne.lage_vorschlagen(m) is None)
        lage = geometrie.lage_vorschlagen(m)
        pruefe("Lage erkennen", lage == ("+X", "-Z"), str(lage))
        t = time.time()
        f = geometrie.analysiere(m, *lage)
        rollen = sorted(x.rolle for x in f.flaechen)
        pruefe("Flügel und Leitwerke finden", rollen == ["fluegel", "fluegel", "hoehe", "hoehe", "seite"], ", ".join(rollen))
        pruefe("Flügelfläche", abs(f.fluegelflaeche - 0.294) < 0.006, f"{f.fluegelflaeche:.4f} m²")
        e = aero.rechne(f, aero.Vorgaben(1.4))
        pruefe("Beiwerte", 1.0 < e.ca_max < 1.5 and 4.2 < e.ca_alpha < 6 and 10 < e.gleitzahl < 22,
               f"ca_max {e.ca_max:.2f}, Gleitzahl {e.gleitzahl:.1f}, {time.time() - t:.1f} s")
        pruefe("Höchstgeschwindigkeit", 45 < e.v_max * 3.6 < 95 and e.v_max > e.v_reise, f"{e.v_max * 3.6:.0f} km/h")
        t = time.time()
        s = simulation.simuliere(e, simulation.REISE, 2.5e5, bilder=8)
        pruefe("3D-Strömung", abs(s.ca / e.ca_reise - 1) < 0.45,
               f"ca {s.ca:.3f} (Hauptrechnung {e.ca_reise:.3f}), {s.zellen * s.schritte / s.dauer / 1e6:.0f} Mio. Zellen/s, "
               f"{time.time() - t:.0f} s")
        b = bewertung.bewerte(e, s, oberflaeche.ablose_auswertung(f, s))
        pruefe("Bewertung", b.urteil == "FLUGTAUGLICH", b.urteil)
        m = step_lader.lade_im_prozess(ressource("beispiele", "Quadro-230.stp"))
        lage = drohne.lage_vorschlagen(m)
        pruefe("Quadrocopter erkennen", lage == ("-X", "-Z"), str(lage))
        f = drohne.analysiere(m, *(lage or ("-X", "-Z")))
        pruefe("Motoren und Propeller finden", abs(f.achsabstand - 0.230) < 0.002 and abs(f.rotoren[0].steigung - 0.109) < 0.006,
               f"Achsabstand {f.achsabstand * 1000:.0f} mm, Steigung {f.rotoren[0].steigung * 1000:.0f} mm")
        e = drohne.rechne(f, aero.Vorgaben(0.62, schub=5 * aero.G))
        pruefe("Quadrocopter Höchstgeschwindigkeit", 130 < e.v_max * 3.6 < 210, f"{e.v_max * 3.6:.0f} km/h bei {e.neigung_max:.0f}°")
        t = time.time()
        s = simulation.simuliere(e, simulation.SCHWEBEN, 2e5, bilder=6)
        ab = -float(s.u[2].min()) * s.v
        pruefe("3D-Strömung mit Propellern", 1.2 * e.v_i < ab < 4 * e.v_i,
               f"stärkster Abwind {ab:.1f} m/s (Theorie im Mittel {2 * e.v_i:.1f}), {time.time() - t:.0f} s")
        b = bewertung.bewerte(e, s)
        pruefe("Bewertung Quadrocopter", b.urteil == "FLUGTAUGLICH", b.urteil)
        from .kern.antrieb import motor_lesen
        e = drohne.rechne(f, aero.Vorgaben(0.62, motor=motor_lesen("2205 2300kV")))
        g = e.vollgas
        pruefe("Schub aus der Motorbezeichnung", 700 < g.schub / aero.G * 1000 < 1200 and e.motor.zellen == 4,
               f"{g.schub / aero.G * 1000:.0f} g je Motor bei {g.strom:.0f} A an {e.motor.zellen}S")
        a = e.start
        pruefe("Startbahn des Quadrocopters", a is not None and a.t_ab < a.t_uebergang < a.t_ende < 15 and a.h.max() > 1,
               f"nach {a.t_ende:.1f} s und {a.weg:.0f} m bei {0.95 * e.v_max * 3.6:.0f} km/h")
        t = time.time()
        s = simulation.simuliere(e, simulation.START, 1.5e5, bilder=10)
        pruefe("3D-Strömung beim Start", s.start is not None and s.start.hoehe[0] == 0 and s.start.vx[-1] > 0.7 * e.v_max,
               f"{s.schritte} Schritte, {time.time() - t:.0f} s")
        from .kern.erkennen import erkenne
        m, lage, art = erkenne(step_lader.lade_im_prozess(ressource("beispiele", "Doppelrumpf-1400.stp")))
        f = geometrie.analysiere(m, *lage, propeller=propeller.am_flugzeug_suchen(m, geometrie.ACHSEN[lage[0]]))
        pruefe("V-Leitwerk nach unten erkennen", art == "flugzeug" and lage == ("+X", "-Z") and abs(f.v_leitwerk + 42) < 1.5, f"{f.v_leitwerk:.0f}°")
        pruefe("Propellerscheibe am Flugzeug", len(f.rotoren) == 1 and abs(f.rotoren[0].radius - 0.115) < 0.001, f"{len(f.rotoren)} Propeller")
        ohne = [q for q in f.flaechen if q.rolle != "vleit"]
        c = f.rolle("vleit")[0].schnitte[len(f.rolle("vleit")[0].schnitte) // 2]
        hand, fehlt = leitwerk.anwenden(f.dreiecke, ohne, [(leitwerk.nah_an(f.dreiecke, (c.nase + c.ende) / 2, 0.02), leitwerk.AUTO)], f.laenge)
        neu = [q for q in hand if q.von_hand]
        pruefe("Leitwerk anklicken", fehlt == [""] and [q.rolle for q in neu] == ["vleit"] * 2 and abs(neu[0].neigung + 42) < 1.5, leitwerk.beschreibung(hand))
        netz = anzeigenetz.aufbereiten(f.dreiecke)
        aussen_am_fluegel = float((np.abs(netz.haut[:, 1]) > 0.25).mean())
        pruefe("Anzeige der Strömung am Flügel", 0.35 < aussen_am_fluegel < 0.85, f"{aussen_am_fluegel * 100:.0f} % der Ansatzpunkte am Außenflügel")
        m, lage, art = erkenne(step_lader.lade_im_prozess(ressource("beispiele", "Quadro-Scheiben.stp")))
        r = drohne.analysiere(m, *lage).rotoren if art == "drohne" else []
        pruefe("Propellerscheiben am Quadrocopter", len(r) == 4 and all(q.scheibe for q in r) and sum(q.drehsinn for q in r) == 0,
               ", ".join("links herum" if q.drehsinn > 0 else "rechts herum" for q in r))
        from .ui import ansicht3d, bausteine, diagramm, fenster, video  # noqa: F401
        pruefe("Oberfläche laden", True, "Module vorhanden")

        with tempfile.TemporaryDirectory() as o:
            for endung in (".mp4", ".mov"):
                p = os.path.join(o, "probe" + endung)
                w = video.Schreiber(p, 320, 180)
                for i in range(20):
                    bild = np.zeros((180, 320, 4), np.uint8)
                    bild[:, 10 * i:10 * i + 40] = 200
                    w.bild(bild)
                w.fertig()
                import av
                with av.open(p) as d:
                    n = sum(1 for _ in d.decode(video=0))
                pruefe(f"Video schreiben ({endung[1:].upper()})", n == 20, f"{n} Bilder, {os.path.getsize(p) / 1000:.0f} kB")
    except Exception:  # noqa: BLE001
        fehler += 1
        sage("[FEHLER] " + traceback.format_exc())
    sage("ERGEBNIS: " + ("alles in Ordnung" if not fehler else f"{fehler} Fehler"))
    if protokoll:
        with open(protokoll, "w", encoding="utf-8") as d:
            d.write("\n".join(zeilen) + "\n")
    return 1 if fehler else 0
