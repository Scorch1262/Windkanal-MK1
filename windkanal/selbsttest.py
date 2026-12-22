"""Selbsttest der fertigen exe (für GitHub Actions und das Offline-Kit): rechnet das Beispielmodell durch."""
from __future__ import annotations

import os
import sys
import time
import traceback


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
        sage(f"[{'OK' if ok else 'FEHLER'}] {name}: {wert}")

    try:
        from . import APP_NAME, __version__
        from .app import ressource
        sage(f"{APP_NAME} v{__version__} – Selbsttest, Python {sys.version.split()[0]}, {os.cpu_count()} Kerne")
        from .kern import aero, bewertung, geometrie, oberflaeche, simulation, step_lader
        t = time.time()
        m = step_lader.lade_im_prozess(ressource("beispiele", "Trainer-1400.stp"))
        pruefe("STEP lesen (eigener Prozess)", m.anzahl_koerper == 4 and len(m.dreiecke) > 5000,
               f"{len(m.dreiecke)} Dreiecke, {time.time() - t:.1f} s")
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
        t = time.time()
        s = simulation.simuliere(e, e.alpha_reise, 2.5e5, bilder=8)
        pruefe("3D-Strömung", abs(s.ca / e.ca_reise - 1) < 0.45,
               f"ca {s.ca:.3f} (Hauptrechnung {e.ca_reise:.3f}), {s.zellen * s.schritte / s.dauer / 1e6:.0f} Mio. Zellen/s, "
               f"{time.time() - t:.0f} s")
        b = bewertung.bewerte(e, s, oberflaeche.ablose_auswertung(f, s))
        pruefe("Bewertung", b.urteil == "FLUGTAUGLICH", b.urteil)
        from .ui import ansicht3d, bausteine, diagramm, fenster  # noqa: F401
        pruefe("Oberfläche laden", True, "Module vorhanden")
    except Exception:  # noqa: BLE001
        fehler += 1
        sage("[FEHLER] " + traceback.format_exc())
    sage("ERGEBNIS: " + ("alles in Ordnung" if not fehler else f"{fehler} Fehler"))
    if protokoll:
        with open(protokoll, "w", encoding="utf-8") as d:
            d.write("\n".join(zeilen) + "\n")
    return 1 if fehler else 0
