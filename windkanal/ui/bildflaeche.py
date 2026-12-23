"""3D-Fläche für macOS: VTK zeichnet unsichtbar im Hintergrund, Qt malt das fertige Bild ins Fenster.

Hängt VTK dort seinen eigenen OpenGL-Kontext an ein Qt-Fenster, kann die ganze Oberfläche beim Neuzeichnen stehen bleiben.
Unter Windows und Linux zeichnet VTK direkt ins Fenster, das ist schneller. Zum Ausprobieren lässt sich die Art mit der
Umgebungsvariablen WINDKANAL_DARSTELLUNG=bild oder =fenster vorgeben.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import vtkmodules.qt

vtkmodules.qt.PyQtImpl = "PySide6"
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402
from vtkmodules.util import numpy_support as nps  # noqa: E402
from vtkmodules.vtkCommonCore import vtkUnsignedCharArray  # noqa: E402
from vtkmodules.vtkRenderingCore import vtkRenderWindow  # noqa: E402

from . import theme  # noqa: E402

ALS_BILD = (os.environ.get("WINDKANAL_DARSTELLUNG") or ("bild" if sys.platform == "darwin" else "fenster")).lower() == "bild"


class Bildflaeche(QVTKRenderWindowInteractor):
    """Nimmt Maus und Größe wie das VTK-Fenster entgegen, zeigt aber nur ein Bild an."""

    def __init__(self, parent=None):
        rw = vtkRenderWindow()
        rw.SetOffScreenRendering(1)
        self.bild, self._puffer = None, None
        self.bereit, self.fehlt, self._alt = False, False, True
        self._stufe = None                          # Bildpunkte je Qt-Punkt, None = wie der Bildschirm
        self._dauer = 0.0
        super().__init__(parent, rw=rw)
        self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen, False)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._Iren.EnableRenderOff()                # Drehen und Zoomen meldet nur, dass neu gezeichnet werden soll
        self._Iren.AddObserver("RenderEvent", lambda *_: self.auffrischen())
        self._getPixelRatio = self.stufe            # Mausort in Bildpunkte umrechnen

    def winId(self):  # noqa: N802
        return 0                                    # VTK fragt danach; ein echtes Fenster soll gar nicht erst entstehen

    def paintEngine(self):  # noqa: N802
        return QWidget.paintEngine(self)

    def stufe(self) -> float:
        return self._stufe or self.devicePixelRatioF()

    def starten(self) -> bool:
        """Erst aufrufen, wenn das Fenster sichtbar ist. Liefert False, wenn der Rechner kein OpenGL 3.2 bietet."""
        rw = self.GetRenderWindow()
        if not rw.SupportsOpenGL():
            self.fehlt = True
            self.update()
            return False
        self._anpassen()
        self.Initialize()
        self.bereit = True
        self.auffrischen()
        return True

    def auffrischen(self):
        """Merkt ein neues Bild vor. Gezeichnet wird es beim nächsten Malen des Fensters, mehrere Wünsche ergeben ein Bild."""
        self._alt = True
        self.update()

    def _anpassen(self):
        s = self.stufe()
        b, h = max(int(round(self.width() * s)), 1), max(int(round(self.height() * s)), 1)
        rw = self.GetRenderWindow()
        rw.SetDPI(int(round(72 * s)))
        rw.SetSize(b, h)
        self._Iren.SetSize(b, h)

    def resizeEvent(self, ev):  # noqa: N802
        self._anpassen()
        self._Iren.ConfigureEvent()
        self.auffrischen()

    def _zeichnen(self):
        t = time.perf_counter()
        rw = self.GetRenderWindow()
        rw.Render()
        b, h = rw.GetSize()
        a = vtkUnsignedCharArray()
        rw.GetRGBACharPixelData(0, 0, b - 1, h - 1, 0, a)
        self._puffer = np.ascontiguousarray(nps.vtk_to_numpy(a).reshape(h, b, 4)[::-1])        # muss so lange leben wie das Bild
        self.bild = QImage(self._puffer.data, b, h, 4 * b, QImage.Format.Format_RGBX8888)
        self._alt = False
        # Bei sehr feinen Bildschirmen und langsamer Grafik mit halber Auflösung weiterzeichnen
        self._dauer = 0.9 * self._dauer + 0.1 * (time.perf_counter() - t)
        if self._stufe is None and self.devicePixelRatioF() > 1.2 and self._dauer > 0.05:
            self._stufe = 1.0
            self._anpassen()

    def paintEvent(self, ev):  # noqa: N802
        if self.bereit and self._alt:
            self._zeichnen()
        p = QPainter(self)
        if self.bild is None:
            p.fillRect(self.rect(), QColor("#0B0E12"))
            if self.fehlt:
                p.setPen(QColor(theme.TEXT_GEDAEMPFT))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                           "3D-Ansicht nicht verfügbar:\nDieser Rechner bietet kein OpenGL 3.2.")
        else:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(QRectF(self.rect()), self.bild)
        p.end()
