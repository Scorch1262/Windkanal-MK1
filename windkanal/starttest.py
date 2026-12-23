"""Probelauf mit Fenster für den Build: lädt ein Beispiel, rechnet grob, zeichnet, nimmt ein kurzes Video auf.

Aufruf: Windkanal-MK1 --starttest <Ordner>. Dort liegen danach fenster.png, probe.mp4 und starttest.txt.
Bleibt das Programm hängen, beendet es sich nach drei Minuten und schreibt vorher auf, wo es steht.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time

GRENZE = 180      # s


def laufen(app, f, ordner) -> int:
    os.makedirs(ordner, exist_ok=True)
    zeilen, t0 = [], time.time()
    protokoll = open(os.path.join(ordner, "starttest.txt"), "w", encoding="utf-8")
    faulthandler.dump_traceback_later(GRENZE, exit=True, file=protokoll)

    def sage(t):
        zeilen.append(t)
        for z in (protokoll, sys.stdout):
            print(f"{time.time() - t0:6.1f} s  {t}", file=z, flush=True)

    meldungen = []

    def warte(fertig, sekunden):
        ende = time.time() + sekunden
        while not fertig() and time.time() < ende:
            app.processEvents()
            time.sleep(0.005)
        if not fertig():
            raise RuntimeError(f"nach {sekunden} s nicht fertig")
        if meldungen:
            raise RuntimeError("Das Programm meldet: " + meldungen[0])
    try:
        import numpy as np
        from PySide6.QtGui import QImage

        from .kern import simulation
        from .ui import bildflaeche, fenster
        from .ui.ansicht3d import Ansicht3D

        class Meldung(fenster.QMessageBox):         # niemand kann hier ein Meldungsfenster schließen
            warning = staticmethod(lambda _f, _titel, text: meldungen.append(text))
        fenster.QMessageBox = Meldung
        rw = f.ansicht.rw
        sage(f"Fenster offen, {'Bild im Hintergrund' if bildflaeche.ALS_BILD else 'direkt im Fenster'}, "
             f"Bildschirm {f.devicePixelRatioF():.1f}-fach, {rw.GetClassName()}")
        if not rw.SupportsOpenGL():
            raise RuntimeError("OpenGL 3.2 ist auf diesem Rechner nicht verfügbar")
        f.lade(os.path.join(f.beispiele, "Quadro-230.stp"))
        warte(lambda: f.arbeit is None, 60)
        sage(f"Beispiel geladen: {f.typ}")
        lage, iren = (f.vorne.currentText(), f.unten.currentText()), f.ansicht.iren
        b, h = rw.GetSize()
        f.k_unten.setChecked(True)
        for y in (0.5, 0.45, 0.55, 0.4, 0.6):
            if f.k_unten.isChecked():
                iren.SetEventInformation(b // 2, int(h * y))
                iren.LeftButtonPressEvent()
                iren.LeftButtonReleaseEvent()
        assert not f.k_unten.isChecked(), "Der Klick auf das Modell kommt nicht an"
        sage(f"Klick auf das Modell trifft ({f.status.text()})")
        f.vorne.setCurrentText(lage[0])
        f.unten.setCurrentText(lage[1])
        f.gewicht.setValue(620)
        f.motor.setText("2205 2300kV")
        simulation.QUALITAET[f.genau.itemData(0)] = 1.5e5                      # nur für diesen Lauf
        f.genau.setCurrentIndex(0)
        f.zustand.setCurrentIndex(0)
        f.analyse()
        warte(lambda: f.arbeit is None, 120)
        sage(f"Analyse: {f.urteil.text()}, 3D-Rechnung {f.sim.dauer:.0f} s")
        ab, n, t = f.ansicht.takt, 0, time.time()
        while time.time() - t < 3:
            app.processEvents()
        n = f.ansicht.takt - ab
        sage(f"Animation läuft mit {n / 3:.0f} Bildern je Sekunde")
        q = os.path.join(ordner, "ansicht.png")
        f.ansicht.bild_speichern(q)
        b = QImage(q).convertToFormat(QImage.Format.Format_RGB888)
        a = np.frombuffer(b.constBits(), np.uint8)
        sage(f"3D-Bild {b.width()} x {b.height()}, Streuung der Helligkeit {a.std():.0f}")
        f.grab().save(os.path.join(ordner, "fenster.png"))
        assert isinstance(f.ansicht, Ansicht3D) and n > 5 and a.std() > 8, "Die 3D-Ansicht bleibt leer oder steht"
        p = os.path.join(ordner, "probe.mp4")
        ok = f.video_schreiben(p, groesse=(640, 360), sekunden=1, starttempo=0.5, drehen=True, beschriftung=True)
        assert ok and os.path.getsize(p) > 5000, "Das Video fehlt"
        sage(f"Video geschrieben, {os.path.getsize(p) / 1000:.0f} kB")
        sage("STARTTEST BESTANDEN")
        code = 0
    except Exception as e:  # noqa: BLE001
        import traceback
        sage("STARTTEST FEHLGESCHLAGEN: " + "".join(traceback.format_exception(e)))
        code = 1
    faulthandler.cancel_dump_traceback_later()
    protokoll.close()
    return code
