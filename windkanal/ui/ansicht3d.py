"""3D-Ansicht (VTK in Qt): Modell, Lagepfeile, Druck, Oberflächenströmung, Kräfte, Partikel, Stromlinien, Wirbel, Schnitt."""
from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

import vtkmodules.qt
vtkmodules.qt.PyQtImpl = "PySide6"
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402

import vtkmodules.vtkInteractionStyle  # noqa: F401,E402
import vtkmodules.vtkRenderingFreeType  # noqa: F401,E402
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401,E402
from vtkmodules.util import numpy_support as nps  # noqa: E402
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData  # noqa: E402
from vtkmodules.vtkCommonMath import vtkMatrix4x4  # noqa: E402
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D  # noqa: E402
from vtkmodules.vtkFiltersSources import vtkArrowSource, vtkSphereSource  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: E402
from vtkmodules.vtkIOImage import vtkPNGWriter  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor, vtkBillboardTextActor3D, vtkCellPicker, vtkPolyDataMapper, vtkRenderer, vtkRenderWindow, vtkTextActor,
    vtkWindowToImageFilter,
)

from ..kern import anzeigenetz, leitwerk, oberflaeche  # noqa: E402
from ..kern.propeller import ausrichten  # noqa: E402
from ..kern.bewertung import masse, tempo, z  # noqa: E402
from ..kern.start import PHASEN  # noqa: E402
from . import theme  # noqa: E402
from .bildflaeche import ALS_BILD, Bildflaeche  # noqa: E402

N_PARTIKEL = 3200
N_SCHWEIF = 12
MODELLFARBE = "#8D97A5"
BILD = 0.033                 # s je Bild der Anzeige
NACHLAUF = 1.5               # s, die das letzte Bild des Starts stehen bleibt, bevor es von vorn beginnt
START_POTENZ = 0.5           # gestauchte Farbskala beim Start, damit auch der langsame Abwind am Boden zu sehen ist


def lage(alpha) -> np.ndarray:
    """Achsen der Anzeige in Modellachsen (Spalten): Windrichtung, rechts, senkrecht nach oben."""
    a = np.radians(alpha)
    return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])


def farben(werte, skala, a, b, potenz=1.0) -> np.ndarray:
    """Werte -> RGB uint8. potenz < 1 streckt den Bereich der kleinen Werte."""
    x = np.linspace(0, 1, 256)
    st = [s for s, _ in skala]
    f = np.array([theme.rgb(c) for _, c in skala]) * 255
    tab = np.stack([np.interp(x, st, f[:, k]) for k in range(3)], -1).astype(np.uint8)
    q = np.clip((werte - a) / (b - a), 0, 1)
    return tab[((q if potenz == 1 else q**potenz) * 255).astype(np.uint8)]


def _punkte(p) -> vtkPoints:
    v = vtkPoints()
    v.SetData(nps.numpy_to_vtk(np.ascontiguousarray(p, np.float32), deep=True))
    return v


def _zellen(laengen, n_punkte, start=None) -> vtkCellArray:
    c = vtkCellArray()
    off = np.concatenate([[0], np.cumsum(laengen)]).astype(np.int64)
    con = np.arange(n_punkte, dtype=np.int64) if start is None else start
    c.SetData(nps.numpy_to_vtkIdTypeArray(off, deep=True), nps.numpy_to_vtkIdTypeArray(con, deep=True))
    return c


def _rgba(poly, werte):
    a = nps.numpy_to_vtk(np.ascontiguousarray(werte, np.uint8), deep=True, array_type=3)
    a.SetName("Farbe")
    poly.GetPointData().SetScalars(a)


def _einfacher_propeller(radius, motor, sinn, n=10) -> np.ndarray:
    """Zweiblattpropeller als Platzhalter, wenn im CAD keiner gezeichnet ist."""
    r = np.linspace(max(motor / radius, 0.1), 1, n) * radius
    c = 0.17 * radius * np.sqrt(np.clip(1.02 - (r / radius) ** 6, 0, 1))
    w = np.arctan(0.6 * 2 * radius / (2 * np.pi * r))
    t = []
    for q in (0, np.pi):
        e, k = np.array([np.cos(q), np.sin(q), 0]), np.array([-np.sin(q), np.cos(q), 0]) * sinn
        vorn = e * r[:, None] + (k * np.cos(w)[:, None] + np.array([0, 0, 1]) * np.sin(w)[:, None]) * c[:, None] / 2
        hint = e * r[:, None] - (k * np.cos(w)[:, None] + np.array([0, 0, 1]) * np.sin(w)[:, None]) * c[:, None] / 2
        for i in range(n - 1):
            t += [[vorn[i], hint[i], hint[i + 1]], [vorn[i], hint[i + 1], vorn[i + 1]]]
    return np.array(t)


class Ansicht3D(QWidget):
    gewaehlt = Signal(object, object)        # Punkt, Normale (flugzeugfest)

    def __init__(self, unsichtbar=None):
        """unsichtbar: (Breite, Höhe) – zeichnet ohne Fenster in ein Bild dieser Größe (für die Videoaufnahme)."""
        super().__init__()
        self.mass = min(unsichtbar[0] / 1200, unsichtbar[1] / 720) if unsichtbar else 1.0        # Schriften und Linien mitskalieren
        if unsichtbar:
            self.vtk = self.iren = None
            self.rw = vtkRenderWindow()
            self.rw.SetOffScreenRendering(1)
            self.rw.SetSize(*unsichtbar)
        else:
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            self.vtk = Bildflaeche(self) if ALS_BILD else QVTKRenderWindowInteractor(self)
            lay.addWidget(self.vtk)
            self.rw = self.vtk.GetRenderWindow()
        self.strich = self.mass * (self.devicePixelRatioF() if ALS_BILD and not unsichtbar else 1.0)       # Linienbreite je Bildpunkt
        self.ren = vtkRenderer()
        self.ren.SetBackground(*theme.rgb("#0B0E12"))
        self.ren.SetBackground2(*theme.rgb("#1A2028"))
        self.ren.GradientBackgroundOn()
        self.ren.SetUseFXAA(True)
        self.rw.SetMultiSamples(0)
        self.rw.AddRenderer(self.ren)
        # zweite Ebene: Beschriftungen und Kraftpfeile liegen immer vor dem Modell
        self.vorn = vtkRenderer()
        self.vorn.SetLayer(1)
        self.vorn.InteractiveOff()
        self.vorn.SetActiveCamera(self.ren.GetActiveCamera())
        self.rw.SetNumberOfLayers(2)
        self.rw.AddRenderer(self.vorn)
        if not unsichtbar:
            self.iren = self.rw.GetInteractor()
            self.stil = vtkInteractorStyleTrackballCamera()
            self.iren.SetInteractorStyle(self.stil)
            # am Stil lauschen, nicht am Interaktor: Während einer Drehung bekommt nur der Stil das Loslassen gemeldet
            self.stil.AddObserver("LeftButtonPressEvent", self._druck)
            self.stil.AddObserver("LeftButtonReleaseEvent", self._los)
        self.sucher = vtkCellPicker()
        self.sucher.SetTolerance(0.0005)
        self._start = None
        self.waehlen = False

        self.hinweis = vtkTextActor()
        self.hinweis.SetInput("STEP-Datei hierher ziehen\noder links öffnen")
        t = self.hinweis.GetTextProperty()
        t.SetFontSize(20)
        t.SetColor(*theme.rgb(theme.TEXT_GEDAEMPFT))
        t.SetJustificationToCentered()
        t.SetVerticalJustificationToCentered()
        t.SetLineSpacing(1.5)
        self.hinweis.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.hinweis.SetPosition(0.5, 0.5)
        self.ren.AddViewProp(self.hinweis)

        self.titel = vtkTextActor()
        t = self.titel.GetTextProperty()
        t.SetFontSize(15)
        t.SetColor(*theme.rgb(theme.TEXT))
        t.SetVerticalJustificationToTop()
        t.SetLineSpacing(1.25)
        self.titel.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.titel.SetPosition(0.015, 0.98)
        self.titel.VisibilityOff()
        self.vorn.AddViewProp(self.titel)

        self.modell = self.kanten = None
        self.fz = self.feld = self.erg = None
        self.film = None
        self.alpha = 0.0                     # Lage zum Wind, in der das Modell gerade gezeigt wird
        self.rotoren, self.rotor_teile, self.kraft_teile = [], [], []
        self.klickbar = False
        self._blick = ("", np.zeros(3))
        self.lage_teile = []
        self.leitwerk, self._leit_farben = [], None      # hervorgehobene Leitwerke, Farben je Punkt des Modells
        self.marken = []
        self.oberfl_art = "modell"
        self.zeige = dict(partikel=True, oberfluss=True, kraefte=False, linien=False, wirbel=False, schnitt=False)
        self.schnitt_achse, self.schnitt_lage = "laengs", 0.0
        self.tempo = 0.35                    # Durchläufe pro Sekunde
        self.flugzeit, self.bild_alt = 0.0, 0.0        # nur Start: Stelle auf der Flugbahn [s], zuletzt gezeigtes Bild
        self.titeltext, self.zuletzt = "", 0.0
        self.ruhe = 1.0                      # Tempo der ungestörten Luft im gezeigten Augenblick, bezogen auf film.v
        self.laeuft = True
        self.zeit = 0.0
        self.takt = 0
        self._linien = self._wirbel = self._fluss = None
        self._part = {}
        self._aktoren_bauen()
        self.uhr = QTimer(self)
        self.uhr.setInterval(33)
        self.uhr.timeout.connect(self._tick)

    def starten(self):
        if ALS_BILD:
            self.vtk.starten()
            return
        self.vtk.Initialize()
        self.vtk.Start()

    def zeichne(self):
        if self.modell is not None:                     # Kraftpfeile ragen über das Modell hinaus
            r = (32 if self.a_boden[0].GetVisibility() else 1.5) * self.gr
            self.ren.ResetCameraClippingRange([float(x) for a, b in zip(self.lo, self.hi) for x in (a - r, b + r)])
        if ALS_BILD and self.vtk is not None:
            self.vtk.auffrischen()
        else:
            self.rw.Render()

    def _weg(self, a):
        self.ren.RemoveActor(a)
        self.vorn.RemoveActor(a)

    # -------------------------------------------------------------------- Grundgerüst
    def _aktoren_bauen(self):
        def aktor(licht=False, breite=1.0):
            m = vtkPolyDataMapper()
            m.SetInputData(vtkPolyData())
            m.SetColorModeToDirectScalars()
            a = vtkActor()
            a.SetMapper(m)
            a.PickableOff()
            q = a.GetProperty()
            q.SetLineWidth(breite)
            if not licht:
                q.LightingOff()
            a.VisibilityOff()
            self.ren.AddActor(a)
            return a
        self.a_boden = [aktor(), aktor(), aktor(breite=1.2 * self.strich), aktor(breite=1.2 * self.strich)]   # Fläche, Schatten, Linien längs, quer
        self.ren.SetNearClippingPlaneTolerance(0.001)
        self.a_partikel = aktor(breite=1.5 * self.strich)
        self.a_linien = aktor(breite=1.8 * self.strich)
        self.a_fluss = aktor(breite=1.8 * self.strich)
        self.a_schnitt = aktor()
        self.a_schnitt.GetProperty().SetOpacity(0.92)
        self.a_wirbel = aktor(licht=True)
        self.a_wirbel.GetMapper().ScalarVisibilityOff()
        q = self.a_wirbel.GetProperty()
        q.SetColor(*theme.rgb(theme.TEAL))
        q.SetAmbient(0.25)
        q.SetOpacity(0.45)
        q.SetSpecular(0.3)

    def modell_setzen(self, dreiecke: np.ndarray, kamera=True, rotoren=(), propeller=None, netz=None):
        """Zeigt das Modell in flugzeugfesten Achsen (Meter). propeller: Rotornummer je Dreieck oder -1.

        netz: im Hintergrund vorbereitetes ``anzeigenetz.aufbereiten`` für alles außer den Propellern.
        """
        self.feld_loeschen()
        self.fz = None
        for a in (self.modell, self.kanten):
            if a is not None:
                self.ren.RemoveActor(a)
        self.hinweis.SetVisibility(False)
        self.leitwerk, self._leit_farben = [], None
        self.lo, self.hi = dreiecke.reshape(-1, 3).min(0), dreiecke.reshape(-1, 3).max(0)
        self.rotoren_setzen(rotoren, dreiecke, propeller)
        self.gr = float(np.linalg.norm(self.hi - self.lo))
        if netz is None:
            netz = anzeigenetz.aufbereiten(dreiecke if propeller is None else dreiecke[propeller < 0])
        self.eingang = (dreiecke, rotoren, propeller, netz)
        self.pd = vtkPolyData()
        self.pd.SetPoints(_punkte(netz.punkte))
        self.pd.GetPointData().SetNormals(nps.numpy_to_vtk(netz.normalen, deep=True))
        self.pd.SetPolys(_zellen(np.full(len(netz.zellen), 3), 0, netz.zellen.ravel()))
        m = vtkPolyDataMapper()
        m.SetInputData(self.pd)
        m.SetColorModeToDirectScalars()
        m.ScalarVisibilityOff()
        self.modell = vtkActor()
        self.modell.SetMapper(m)
        q = self.modell.GetProperty()
        q.SetColor(*theme.rgb(MODELLFARBE))
        q.SetAmbient(0.22)
        q.SetDiffuse(0.8)
        q.SetSpecular(0.22)
        q.SetSpecularPower(28)
        self.ren.AddActor(self.modell)
        roh = vtkPolyData()
        roh.SetPoints(_punkte(netz.kanten.reshape(-1, 3)))
        roh.SetLines(_zellen(np.full(len(netz.kanten), 2), 2 * len(netz.kanten)))
        km = vtkPolyDataMapper()
        km.SetInputData(roh)
        km.ScalarVisibilityOff()
        self.kanten = vtkActor()
        self.kanten.SetMapper(km)
        self.kanten.PickableOff()
        self.kanten.GetProperty().SetColor(*theme.rgb("#20262E"))
        self.kanten.GetProperty().SetLineWidth(1.2 * self.strich)
        self.ren.AddActor(self.kanten)
        self.oberfl_art = "modell"
        self.alpha = 0.0
        self._marken_weg()
        self.lagepfeile()
        if kamera:
            self.blick("iso")
        self.zeichne()

    def leitwerk_setzen(self, flaechen):
        """Erkannte und angeklickte Leitwerke farbig hervorheben und beschriften."""
        self.leitwerk, self._leit_farben = list(flaechen), None
        if self.leitwerk:
            p = nps.vtk_to_numpy(self.pd.GetPoints().GetData())
            dazu = np.zeros(len(p), bool)
            for f in self.leitwerk:
                dazu |= leitwerk.punkte_auf(f, p)
            f = np.array([theme.rgb(MODELLFARBE), theme.rgb(theme.TEAL)])
            f[1] = 0.3 * f[0] + 0.7 * f[1]
            self._leit_farben = (255 * f[dazu.astype(int)]).astype(np.uint8)
        if self.erg is None:
            self.lagepfeile(bool(self.lage_teile))
        if self.oberfl_art == "modell":
            self.oberflaeche("modell")
        self.zeichne()

    @property
    def drohne(self) -> bool:
        """Quadrocopter? Rotoren allein sagen das nicht, auch ein Flugzeug kann Propeller haben."""
        return self.erg is not None and self.erg.typ == "drohne"

    def netzpunkte(self):
        """Punkte und Normalen des angezeigten Netzes, für die Aufzeichnung des Drucks."""
        n = nps.vtk_to_numpy(self.pd.GetPointData().GetNormals())
        p = nps.vtk_to_numpy(self.pd.GetPoints().GetData())
        return p.astype(np.float64), n.astype(np.float64)

    # ------------------------------------------------------------------------ Rotoren
    def rotoren_setzen(self, rotoren, dreiecke=None, propeller=None):
        """Propeller drehbar anzeigen; ohne Propeller im CAD wird ein einfacher gezeichnet."""
        for a, *_ in self.rotor_teile:
            self.ren.RemoveActor(a)
        self.rotoren, self.rotor_teile = list(rotoren), []

        def aktor(p, zellen, linien=False):
            pd = vtkPolyData()
            pd.SetPoints(_punkte(p))
            (pd.SetLines if linien else pd.SetPolys)(zellen)
            m = vtkPolyDataMapper()
            m.SetInputData(pd)
            a = vtkActor()
            a.SetMapper(m)
            a.PickableOff()
            self.ren.AddActor(a)
            return a
        for i, r in enumerate(self.rotoren):
            M = ausrichten(r.achse)                                                    # Zeilen: Achsen der Propellerebene, dritte = Schub
            echt = not r.scheibe and propeller is not None and (propeller == i).any()
            if echt:
                t = dreiecke[propeller == i] - r.mitte
                if r.spiegeln:                                                         # im CAD für die andere Drehrichtung gezeichnet
                    t = (t - 2 * (t @ M[0])[..., None] * M[0])[:, ::-1]
            else:
                t = _einfacher_propeller(r.radius, r.motor, r.drehsinn) @ M
            a = aktor(t.reshape(-1, 3), _zellen(np.full(len(t), 3), 3 * len(t)))
            a.SetPosition(*r.mitte)
            q = a.GetProperty()
            q.SetColor(*theme.rgb("#C9CFD8" if echt else "#8FE3D6"))
            q.SetOpacity(1.0 if echt else 0.85)
            q.SetAmbient(0.3)
            self.rotor_teile.append((a, r, True))
            w = np.linspace(0, 2 * np.pi, 73)
            k = np.stack([np.cos(w), np.sin(w), 0 * w], 1) @ M * r.radius
            s = aktor(np.concatenate([[[0, 0, 0]], k]), _zellen(np.full(72, 3), 0, np.stack(
                [np.zeros(72, int), np.arange(1, 73), np.arange(2, 74)], 1).reshape(-1).astype(np.int64)))
            s.GetProperty().SetOpacity(0.10)
            o = aktor(k, _zellen(np.array([73]), 73), True)
            o.GetProperty().SetLineWidth(1.6 * self.strich)
            o.GetProperty().SetOpacity(0.75)
            # Pfeilspitzen am Rand zeigen die Laufrichtung, gegenläufige Propeller haben eine zweite Farbe
            sp = []
            for w in np.arange(3) * 2 * np.pi / 3 + 0.5:
                e, q = np.array([np.cos(w), np.sin(w), 0]), np.array([-np.sin(w), np.cos(w), 0]) * r.drehsinn
                sp += [e + 0.20 * q, 0.90 * e, 1.10 * e]
            f = aktor(np.array(sp) @ M * r.radius, _zellen(np.full(3, 3), 9))
            f.GetProperty().SetOpacity(0.95)
            for b in (s, o, f):
                b.SetPosition(*r.mitte)
                b.GetProperty().SetColor(*theme.rgb(theme.TEAL if r.drehsinn > 0 else theme.BLAU))
                b.GetProperty().LightingOff()
                self.rotor_teile.append((b, r, False))
            quer = r.radius * np.sqrt(np.maximum(1 - r.achse**2, 0))
            self.lo = np.minimum(self.lo, r.mitte - quer)
            self.hi = np.maximum(self.hi, r.mitte + quer)
        self.rotoren_klickbar(self.klickbar)

    def rotoren_klickbar(self, an):
        """Beim Markieren lassen sich schon markierte Propeller wieder anklicken."""
        self.klickbar = an
        for a, *_ in self.rotor_teile:
            a.SetPickable(an)

    # --------------------------------------------------------------------- Lagepfeile
    def lagepfeile(self, an=True):
        for a in self.lage_teile:
            self._weg(a)
        self.lage_teile = []
        if not an:
            return
        m = (self.lo + self.hi) / 2
        l = 0.16 * self.gr
        for p0, ri, name, farbe in (
                (np.array([self.lo[0] - 0.05 * self.gr, m[1], m[2]]), np.array([-1, 0, 0]), "VORNE", theme.TEAL),
                (np.array([m[0], m[1], self.lo[2] - 0.05 * self.gr]), np.array([0, 0, -1]), "UNTEN", theme.AMBER)):
            q = vtkArrowSource()
            q.SetTipLength(0.3)
            q.SetTipRadius(0.09)
            q.SetShaftRadius(0.03)
            q.SetTipResolution(24)
            q.SetShaftResolution(16)
            mm = vtkPolyDataMapper()
            mm.SetInputConnection(q.GetOutputPort())
            a = vtkActor()
            a.SetMapper(mm)
            a.SetScale(l, l, l)
            if ri[0]:
                a.RotateZ(180)
            else:
                a.RotateY(90)
            a.SetPosition(*p0)
            a.PickableOff()
            a.GetProperty().SetColor(*theme.rgb(farbe))
            a.GetProperty().SetAmbient(0.35)
            self.ren.AddActor(a)
            self.lage_teile.append(a)
            self.lage_teile.append(self._schild(p0 + ri * l * 1.12, name, farbe, 15))
        schon = []
        for f in self.leitwerk:                                   # je Art ein Schild am freien Ende
            if f.rolle not in schon:
                schon.append(f.rolle)
                c = f.schnitte[-1]
                self.lage_teile.append(self._schild((c.nase + c.ende) / 2, leitwerk.ROLLEN[f.rolle], theme.TEXT, 12, (0, 16 * len(schon) - 2)))

    def _schild(self, p, name, farbe, groesse=13, versatz=(0, 0)):
        t = vtkBillboardTextActor3D()
        t.SetInput(name)
        t.SetPosition(*[float(x) for x in p])
        t.SetDisplayOffset(*(int(v * self.mass) for v in versatz))
        q = t.GetTextProperty()
        q.SetFontSize(int(groesse * self.mass))
        q.BoldOn()
        q.SetColor(*theme.rgb(farbe))
        q.SetBackgroundColor(*theme.rgb(theme.FELD))
        q.SetBackgroundOpacity(0.72)
        q.SetJustificationToCentered()
        q.SetVerticalJustificationToCentered()
        t.PickableOff()
        self.vorn.AddActor(t)
        return t

    # ------------------------------------------------------------------------- Marken
    def _marken_weg(self):
        for a in self.marken:
            self._weg(a)
        self.marken = []

    def _kugel(self, p, r, farbe):
        s = vtkSphereSource()
        s.SetRadius(r)
        s.SetThetaResolution(24)
        s.SetPhiResolution(16)
        s.SetCenter(*[float(x) for x in p])
        m = vtkPolyDataMapper()
        m.SetInputConnection(s.GetOutputPort())
        a = vtkActor()
        a.SetMapper(m)
        a.PickableOff()
        a.GetProperty().SetColor(*theme.rgb(farbe))
        a.GetProperty().SetAmbient(0.5)
        self.vorn.AddActor(a)
        return a

    def punkte_zeigen(self, punkte, hoch=0.09):
        """Bezugspunkte markieren: Liste (Ort, Name, Farbe, Versatz der Beschriftung). hoch: Abstand über dem Ort je Baugröße."""
        self._marken_weg()
        self.punkte_eingang = (punkte, hoch)
        for p, name, farbe, v in punkte:
            p = np.asarray(p, float) + [0, 0, hoch * self.gr]
            self.marken += [self._kugel(p, 0.006 * self.gr, farbe), self._schild(p, name, theme.TEXT, 12, v)]
        self.fest = len(self.marken)

    def stelle_zeigen(self, p, name, farbe):
        """Schwachstelle hervorheben und Kamera hinfahren."""
        for a in self.marken[getattr(self, "fest", 0):]:
            self._weg(a)
        self.marken = self.marken[: getattr(self, "fest", 0)]
        if p is not None:
            r = 0.011 * self.gr
            k = self._kugel(p, r, farbe)
            k.GetProperty().SetOpacity(0.55)
            self.marken += [k, self._kugel(p, r * 0.4, farbe), self._schild(p, name, theme.TEXT, 13, (0, 34))]
            cam = self.ren.GetActiveCamera()
            d = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
            d = d / np.linalg.norm(d) * 1.35 * self.gr
            cam.SetFocalPoint(*p)
            cam.SetPosition(*(np.asarray(p) + d))
            self.ren.ResetCameraClippingRange()
        self.zeichne()

    # -------------------------------------------------------------------------- Kamera
    def blick(self, name, malen=True):
        if self.modell is None:
            return
        richt = {"iso": ((-1.0, -0.95, 0.62), (0, 0, 1)), "vorn": ((-1, 0, 0), (0, 0, 1)), "hinten": ((1, 0, 0), (0, 0, 1)),
                 "links": ((0, -1, 0), (0, 0, 1)), "rechts": ((0, 1, 0), (0, 0, 1)), "oben": ((0, 0, 1), (-1, 0, 0)),
                 "unten": ((0, 0, -1), (-1, 0, 0)), "heck": ((1.0, -0.9, 0.55), (0, 0, 1))}
        d, hoch = richt[name]
        achsen = lage(self.alpha)
        c = (self.lo + self.hi) / 2
        if self.film is not None:                              # Platz für den Nachlauf bzw. den Abwind lassen
            ru = self.film.ruhe if self.film.start is None else 0.5
            c = c + achsen @ np.array([0.12 * (self.hi - self.lo)[0] * ru, 0, -0.20 * self.gr * (1 - ru)])
        cam = self.ren.GetActiveCamera()
        d = achsen @ (np.array(d, float) / np.linalg.norm(d))
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + d * self.gr * 1.95))
        cam.SetViewUp(*(achsen @ np.array(hoch, float)))
        self._blick = (name, np.array(cam.GetPosition()))
        if malen:
            self.zeichne()

    def _lage_zeigen(self, alpha):
        """Dreht den Blick so, dass der Wind waagrecht kommt und das Modell seine Fluglage zeigt."""
        name, ort = self._blick
        if name and np.allclose(ort, self.ren.GetActiveCamera().GetPosition()):       # Blick noch nicht verändert
            self.alpha = alpha
            self.blick(name, False)
            return
        if abs(alpha - self.alpha) < 0.05:
            return
        m = lage(alpha) @ lage(self.alpha).T
        self.alpha = alpha
        cam = self.ren.GetActiveCamera()
        f = np.array(cam.GetFocalPoint())
        cam.SetPosition(*(f + m @ (np.array(cam.GetPosition()) - f)))
        cam.SetViewUp(*(m @ np.array(cam.GetViewUp())))
        self.ren.ResetCameraClippingRange()

    def _druck(self, *_):
        self._start = self.iren.GetEventPosition()
        self.stil.OnLeftButtonDown()

    def _los(self, *_):
        self.stil.OnLeftButtonUp()
        p, self._start = self._start, None
        if p is None or not self.waehlen or self.modell is None:
            return
        q = self.iren.GetEventPosition()
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) > 4:
            return
        if self.sucher.Pick(q[0], q[1], 0, self.ren) and (
                self.sucher.GetActor() is self.modell or self.klickbar and any(self.sucher.GetActor() is a for a, *_ in self.rotor_teile)):
            self.gewaehlt.emit(np.array(self.sucher.GetPickPosition()), np.array(self.sucher.GetPickNormal()))

    def bild_speichern(self, pfad, faktor=1):
        f = vtkWindowToImageFilter()
        f.SetInput(self.rw)
        f.SetScale(faktor)
        f.SetInputBufferTypeToRGB()
        f.ReadFrontBufferOff()
        still = ALS_BILD and self.vtk is not None               # dort zeichnet der Interaktor sonst nicht selbst, das Bild wäre veraltet
        if still:
            self.iren.EnableRenderOn()
        f.Update()
        if still:
            self.iren.EnableRenderOff()
        w = vtkPNGWriter()
        w.SetFileName(pfad)
        w.SetInputConnection(f.GetOutputPort())
        w.Write()

    # ----------------------------------------------------------------------- Strömung
    def feld_loeschen(self):
        self.uhr_stopp()
        self.titel.VisibilityOff()
        self.feld = self.erg = self.film = None
        self._linien = self._wirbel = self._fluss = None
        self._part = {}
        self._saaten, self._linien_bild = None, -1
        for a in (self.a_partikel, self.a_linien, self.a_schnitt, self.a_wirbel, self.a_fluss, *self.a_boden):
            a.VisibilityOff()
        self._kraefte_weg()

    def uhr_stopp(self):
        if hasattr(self, "uhr"):
            self.uhr.stop()

    def ergebnis_setzen(self, fz, erg):
        """Beiwerte sind da (noch ohne 3D-Simulation)."""
        self.fz, self.erg = fz, erg
        self.lagepfeile(False)

    def titel_setzen(self, t):
        """Beschriftung links oben: gezeigter Flugzustand."""
        self.titeltext = t
        self.titel.SetInput(t)
        self.titel.SetVisibility(bool(t) and self.vtk is not None)       # im Video malt Qt den Text

    def live(self, film):
        """Zwischenstand der laufenden Simulation."""
        neu = self.film is None
        self.film = film
        self._feld_mittel = film.bilder[0]
        if neu:
            self.live_zahl = 0
            self._lage_zeigen(film.alpha)
            self._ziele()
            self._saat()
            if film.start is not None:
                self._boden_bauen()
            self.uhr.start()
        self.live_zahl += 1
        if film.start is not None and self.live_zahl % 6 == 0:              # die Strömung ändert sich laufend
            self._saat()
        self._schnitt_malen(film.bilder[0])

    def feld_setzen(self, fz, erg, feld):
        """Fertige Simulation übernehmen."""
        self.fz, self.erg, self.feld = fz, erg, feld
        self.film = feld.aufz
        st = self.film.start
        self._feld_mittel = feld.aufz.bilder[0 if st is None else int(0.85 * len(st.t)):].mean(0)
        self.zeit = 0.0
        self.flugzeit = self.bild_alt = 0.0
        self._lage_zeigen(feld.alpha if st is None else 0.0)
        self._ziele()
        if st is not None:
            self._boden_bauen()
            self._saaten = []
            for i in np.linspace(0.12, 0.97, 9) * (len(st.t) - 1):           # Rauchquellen passend zum Abschnitt des Starts
                self._saat(self.film.bilder[int(i)], float(st.vx[int(i)] / self.film.v))
                self._saaten.append((int(i), self._saatpunkte))
            self._part = {}
            self._saat(self.film.bilder[0], 0.0)
        else:
            self._saat()
            self._linien_rechnen()
        self._wirbel = {}
        p, n = self.netzpunkte()
        self._cp, self._abl = oberflaeche.auf_oberflaeche(fz, feld, p, n)
        self._cp = self._cp * (feld.v / self.film.v) ** 2
        self._fluss_rechnen()
        self._kraefte_bauen()
        self.oberflaeche(self.oberfl_art)
        self.uhr.start()
        self._tick()

    def oberflaeche(self, art):
        """Einfärbung des Modells: modell, druck, abloesung, reserve. Liefert die Legende."""
        self.oberfl_art = art
        if self.modell is None:
            return None
        m = self.modell.GetMapper()
        legende = None
        werte = None
        if art == "druck" and self.feld is not None:
            werte = farben(self._cp, theme.SKALA_DRUCK, -1.5, 1.0)
            q = 0.5 * self.erg.v.dichte * self.film.v**2
            n = 0 if q > 20 else 1
            legende = ("Druck (Sog bis Stau)", theme.SKALA_DRUCK,
                       [(0, f"{z(-1.5 * q, n)} Pa"), (0.6, "0"), (1, f"+{z(q, n)} Pa")])
        elif art == "abloesung" and self.feld is not None:
            werte = farben(self._abl, theme.SKALA_ABLOESUNG, 0, 1)
            legende = ("Strömung an der Oberfläche" + ("" if self.film.start is None else " im Schnellflug"), theme.SKALA_ABLOESUNG, [(0, "anliegend"), (1, "abgelöst")])
        elif art == "reserve" and self.erg is not None and self.erg.typ == "flugzeug":
            werte = farben(self._reserve(), theme.SKALA_RESERVE, 0, 1)
            legende = ("Auslastung bis zum Abriss", theme.SKALA_RESERVE, [(0, "0 %"), (0.5, "50 %"), (1, "100 %")])
        kanten = werte is None
        if art == "modell":
            werte = self._leit_farben
        if werte is None:
            m.ScalarVisibilityOff()
        else:
            _rgba(self.pd, werte)
            m.ScalarVisibilityOn()
            m.SetScalarModeToUsePointData()
        self.kanten.SetVisibility(kanten)
        self.pd.Modified()
        self.zeichne()
        return legende

    def _reserve(self):
        """Örtliche Auslastung kurz vor dem Abriss, auf die Flügelflächen übertragen."""
        e = self.erg
        p = nps.vtk_to_numpy(self.pd.GetPoints().GetData())
        aus = np.zeros(len(p))
        ausl = e.auslastung_abriss
        for rolle in {s.rolle for s in e.streifen}:
            for seite in (1, -1):
                idx = [i for i, s in enumerate(e.streifen) if s.rolle == rolle and s.seite == seite and not s.verdeckt]
                if not idx:
                    continue
                st = [e.streifen[i] for i in idx]
                a = 2 if st[0].senkrecht else 1
                s = np.array([q.s for q in st])
                o = np.argsort(s)
                w = np.abs(ausl[idx])[o]
                n = np.array([q.nase.mean(0) for q in st])[o]
                h = np.array([q.ende.mean(0) for q in st])[o]
                rand = 0.3 * np.array([q.breite for q in st]).max()
                quer = 1 if a == 2 else 2
                x = p[:, a]
                m = (x > s.min() - rand) & (x < s.max() + rand)
                x0, x1 = np.interp(x[m], s[o], n[:, 0]), np.interp(x[m], s[o], h[:, 0])
                qm = np.interp(x[m], s[o], (n[:, quer] + h[:, quer]) / 2)
                t = x1 - x0
                drin = (p[m, 0] > x0 - 0.05 * t) & (p[m, 0] < x1 + 0.05 * t) & (np.abs(p[m, quer] - qm) < 0.16 * t)
                j = np.nonzero(m)[0][drin]
                aus[j] = np.interp(x[m][drin], s[o], w)
        return aus

    # ---------------------------------------------------------------- Saat, Partikel, Linien
    def _ziele(self):
        """Punkte nahe der Oberfläche, an denen Rauchfäden vorbeiführen sollen."""
        z, fest = [], []
        f = self.fz
        c = self.erg.c_ref
        haut, haut_n = self.eingang[3].haut, self.eingang[3].haut_n
        rng = np.random.default_rng(3)
        if self.drohne:
            for r in self.rotoren:
                for a, n in ((0.45, 14), (0.75, 22), (0.98, 30), (1.12, 24)):
                    w = (np.arange(n) + rng.random()) / n * 2 * np.pi
                    z.append(r.mitte + np.stack([np.cos(w) * a, np.sin(w) * a, 0 * w + 0.06], 1) * r.radius)
            if self.film.ruhe > 0 or self.film.start is not None:
                i = rng.choice(len(haut), 160)
                z.append(haut[i] + 0.05 * c * haut_n[i])
            self._ziel = np.concatenate(z).astype(np.float64)
            return
        for fl in f.flaechen:
            s = fl.schnitte
            n = 46 if fl.rolle.startswith("fluegel") else 16
            for i in np.linspace(0, len(s) - 1, n).astype(int):
                q = np.array([0, 1.0, 0]) if fl.senkrecht else np.array([0, 0, 1.0])
                for h in (-0.10, -0.03, 0.04, 0.12):
                    z.append(s[i].nase + np.array([-0.05 * s[i].tiefe, 0, 0]) + q * h * c)
            # Randwirbel: enger Kranz an der Spitze
            e = s[-1]
            for w in np.linspace(0, 2 * np.pi, 14, endpoint=False):
                k = np.array([0, np.cos(w), np.sin(w)]) * 0.10 * c
                fest.append((e.nase + e.ende) / 2 + k)
        for k in f.koerper[:3]:
            if k.laenge < 0.1 * f.laenge:
                continue
            for a in (0.25, 0.55):
                i = int(a * (len(k.x) - 1))
                for w in np.linspace(0, 2 * np.pi, 18, endpoint=False):
                    r = np.array([0, np.cos(w) * (k.breite[i] / 2 + 0.05 * c), np.sin(w) * (k.hoehe[i] / 2 + 0.05 * c)])
                    z.append(np.array([k.x[i], k.y[i], k.z[i]]) + r)
        for r in self.rotoren:                                    # Propellerstrahl
            q = np.cross(r.achse, [0, 0, 1.0] if abs(r.achse[2]) < 0.9 else [0, 1.0, 0])
            q /= np.linalg.norm(q)
            h = np.cross(r.achse, q)
            for a, n in ((0.5, 12), (0.85, 20)):
                w = (np.arange(n) + 0.5) / n * 2 * np.pi
                z.extend(r.mitte + a * r.radius * (np.cos(w)[:, None] * q + np.sin(w)[:, None] * h))
        # dazu einige rundum: So bleibt auch ein Teil, das die Auswertung nicht als Fläche oder Körper erkannt hat, nicht ohne Strömung
        i = rng.choice(len(haut), min(160, len(haut)), replace=False)
        self._ziel = np.array([*z, *fest, *(haut[i] + 0.05 * c * haut_n[i])], np.float64)

    def _saat(self, u=None, ruhe=None):
        fi = self.film
        u = self._feld_mittel if u is None else u
        ruhe = fi.ruhe if ruhe is None else ruhe
        h = 0.6 * fi.dx
        lang = 1.5 * (self.hi[0] - self.lo[0] + 2 * self.erg.c_ref) if ruhe > 0.12 else 0.9 * self.erg.c_ref
        p, v, von, bis = oberflaeche.stromlinien(self._ziel, u, fi.urspr, fi.dx, fi.halb, h, 1, int(lang / h))
        x0 = fi.urspr[0] + 1.6 * fi.dx
        anfang = p[np.arange(len(p)), von]
        gut = anfang[:, 0] < x0 + 0.35 * self.erg.c_ref if not self.drohne else np.linalg.norm(anfang - self._ziel, axis=1) > 0.2 * lang
        s = anfang[gut] if gut.sum() > 20 else anfang
        # leicht streuen, damit Bänder statt einzelner Fäden entstehen
        rng = np.random.default_rng(5)
        s = np.repeat(s, 4, 0) + rng.normal(0, 0.012 * self.erg.c_ref, (4 * len(s), 3)) * [0, 1, 1]
        self._saatpunkte = np.ascontiguousarray(s, np.float64)
        alt = self._part.get("p")
        if alt is None:
            p = s[rng.integers(0, len(s), N_PARTIKEL)].astype(np.float64)
            # gleichmäßig über die Strecke verteilen
            weg = 1.3 * float((fi.urspr[0] + fi.dx * u.shape[1] - p[:, 0]).max()) if not self.drohne else 2.2 * self.gr
            z = rng.random(N_PARTIKEL)
            lin, tempo, von, bis = oberflaeche.stromlinien(p, u, fi.urspr, fi.dx, fi.halb, h, int(weg / h), 0)
            i = (z * bis).astype(int)
            p = lin[np.arange(N_PARTIKEL), i].astype(np.float64)
            self._part = dict(p=p, alter=np.full(N_PARTIKEL, 99), tempo=tempo[np.arange(N_PARTIKEL), i].astype(np.float64),
                              spur=np.repeat(p[:, None], N_SCHWEIF, 1).astype(np.float32),
                              v=np.ones((N_PARTIKEL, N_SCHWEIF), np.float32))
            pd = vtkPolyData()
            con = np.arange(N_PARTIKEL * N_SCHWEIF, dtype=np.int64)
            pd.SetLines(_zellen(np.full(N_PARTIKEL, N_SCHWEIF), 0, con))
            self._part["pd"] = pd
            self.a_partikel.GetMapper().SetInputData(pd)

    def _linien_rechnen(self):
        fi = self.film
        n = len(self._ziel)
        z = self._ziel[np.linspace(0, n - 1, min(n, 420)).astype(int)]
        h = 0.5 * fi.dx
        m = int(1.6 * (self.hi[0] - self.lo[0] + 3 * self.erg.c_ref) / h) if fi.ruhe > 0 else int(2.2 * self.gr / h)
        p, v, von, bis = oberflaeche.stromlinien(z, self._feld_mittel, fi.urspr, fi.dx, fi.halb, h, m, m)
        ps, vs, ls, phase = [], [], [], []
        rng = np.random.default_rng(1)
        for i in range(len(p)):
            a, b = von[i], bis[i] + 1
            if b - a < 12:
                continue
            ps.append(p[i, a:b])
            vs.append(v[i, a:b])
            ls.append(b - a)
            phase.append(np.cumsum(h / np.maximum(v[i, a:b], 0.15)) + rng.random() * 0.6 * self.gr)
        pd = vtkPolyData()
        pp = np.concatenate(ps)
        pd.SetPoints(_punkte(pp))
        pd.SetLines(_zellen(np.array(ls), len(pp)))
        self._linien = (pd, farben(np.concatenate(vs), *self.tempo_skala()), np.concatenate(phase))
        self._linien_zeigen(pd)

    def _linien_start(self, i):
        """Stromlinien im augenblicklichen Feld des Starts."""
        if i == self._linien_bild:
            return
        self._linien_bild = i
        fi, u = self.film, self.film.bilder[i]
        z = self._ziel[np.linspace(0, len(self._ziel) - 1, 200).astype(int)]
        h = 0.7 * fi.dx
        m = int(1.6 * self.gr / h)
        p, v, von, bis = oberflaeche.stromlinien(z, u, fi.urspr, fi.dx, fi.halb, h, m, m)
        n = np.arange(p.shape[1])[None]
        gut = (n >= von[:, None]) & (n <= bis[:, None])
        gut &= (gut.sum(1) > 8)[:, None]
        if not gut.any():
            self._linien = None
            return
        pd = vtkPolyData()
        pd.SetPoints(_punkte(p[gut]))
        zl = gut.sum(1)
        pd.SetLines(_zellen(zl[zl > 0], int(zl.sum())))
        fb = farben(v[gut], *self.tempo_skala())
        _rgba(pd, np.concatenate([fb, np.full((len(fb), 1), 170, np.uint8)], 1))
        self._linien = (pd, None, None)
        self._linien_zeigen(pd)

    def _linien_zeigen(self, pd):
        self.a_linien.GetMapper().SetInputData(pd)

    def tempo_skala(self):
        """Farbskala der Luftgeschwindigkeit: (Skala, von, bis[, Potenz]), bezogen auf film.v."""
        if self.film is not None and self.film.start is not None:
            return theme.SKALA_START, 0.0, 1.45, START_POTENZ
        r = self.film.ruhe if self.film is not None else 1.0
        if r < 0.3:                                      # Schweben: ruhende Luft ist der Nullpunkt
            return theme.SKALA_STRAHL, 0.0, 1.3
        return theme.SKALA_TEMPO, r - 0.6 * max(r, 0.5), r + 0.6 * max(r, 0.5)

    def tempo_legende(self):
        """Eintrag für die Farblegende: (Titel, Skala, [(Lage, Text)])."""
        skala, u, o, *pot = self.tempo_skala()
        v = self.film.v if self.film is not None else 0.0
        mitte = 0.5 ** (1 / pot[0]) if pot else 0.5
        return "Luftgeschwindigkeit", skala, [(0, z(max(u, 0) * v * 3.6, 0)), (0.5, z((u + mitte * (o - u)) * v * 3.6, 0)), (1, tempo(o * v))]

    # ----------------------------------------------------------------------------- Start
    def _boden_bauen(self):
        """Boden mit Linien, die unter dem Modell nach hinten wandern, und ein Schatten."""
        g = self.gr
        self.boden_masche = m = next(a for a in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if a >= 0.8 * g)
        weit = 26 * g
        s = np.arange(-int(weit / m), int(weit / m) + 1) * m
        t = np.linspace(-weit, weit, 61)
        fe = lambda r: np.clip(1 - r / weit, 0, 1) ** 1.5                                                     # noqa: E731
        for a, laengs in ((self.a_boden[2], True), (self.a_boden[3], False)):
            p = np.zeros((len(s), len(t), 3), np.float32)
            p[..., 0 if laengs else 1], p[..., 1 if laengs else 0] = t[None], s[:, None]
            r = np.hypot(p[..., 0], p[..., 1]).reshape(-1)
            pd = vtkPolyData()
            pd.SetPoints(_punkte(p.reshape(-1, 3)))
            pd.SetLines(_zellen(np.full(len(s), len(t)), len(s) * len(t)))
            _rgba(pd, np.concatenate([np.tile(np.array([[92, 104, 120]]), (len(r), 1)), (215 * fe(r))[:, None]], 1))
            a.GetMapper().SetInputData(pd)
        for a, radius, farbe, deck in ((self.a_boden[0], weit, (38, 46, 56), 190), (self.a_boden[1], 0.62 * g, (4, 6, 9), 200)):
            ringe, n = np.array([0, 0.15, 0.35, 0.6, 0.8, 1.0]) * radius, 48
            w = np.linspace(0, 2 * np.pi, n, endpoint=False)
            p = np.stack([np.outer(ringe, np.cos(w)), np.outer(ringe, np.sin(w)), np.zeros((len(ringe), n))], -1).reshape(-1, 3)
            i, j = np.meshgrid(np.arange(len(ringe) - 1), np.arange(n), indexing="ij")
            k = (j + 1) % n
            vier = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + k, i * n + k], -1).reshape(-1, 4)
            pd = vtkPolyData()
            pd.SetPoints(_punkte(p))
            pd.SetPolys(_zellen(np.full(len(vier), 4), 0, vier.reshape(-1).astype(np.int64)))
            al = deck * np.clip(1 - np.repeat(ringe, n) / radius, 0, 1) ** (0.7 if radius > g else 0.9)
            _rgba(pd, np.concatenate([np.tile(np.array([farbe]), (len(p), 1)), al[:, None]], 1))
            a.GetMapper().SetInputData(pd)

    def _boden_malen(self, hoehe, weg, v):
        """hoehe: Modell über dem Boden, weg: zurückgelegte Strecke, v: Tempo [m/s]."""
        st, g = self.film.start, self.gr
        achsen = lage(self.alpha)
        m = self.boden_masche
        unten = st.boden - hoehe - 0.004 * g
        schritt = self.startrate * BILD * v                              # Weg je Bild: schnelle Querlinien verwischen
        quer = float(np.clip(1.25 - 2.2 * schritt / m, 0, 1))
        for i, a in enumerate(self.a_boden):
            x = weg % m if i == 3 else 0.0
            e = np.eye(4)
            e[:3, :3] = achsen
            e[:3, 3] = achsen @ np.array([x, 0.0, unten + (0.0015 * g * min(i, 2))])
            t = vtkMatrix4x4()
            t.DeepCopy(e.reshape(-1).tolist())
            a.SetUserMatrix(t)
            a.SetVisibility(i != 3 or quer > 0.02)
        self.a_boden[3].GetProperty().SetOpacity(quer)
        self.a_boden[1].GetProperty().SetOpacity(float(np.clip(1.1 - 0.12 * hoehe / g, 0.12, 1)))

    @property
    def startrate(self) -> float:
        """Abspieltempo des Starts bezogen auf Echtzeit."""
        return self.tempo / 0.7

    def _startzeile(self, w) -> str:
        t = f"{PHASEN[int(round(w['phase']))]}\n{z(w['t'], 1)} s  ·  Höhe {z(w['hoehe'], 1)} m  ·  {tempo(w['vx'])}"
        return t + (f"  ·  {z(w['neigung'], 0)}° nach vorn geneigt" if w["neigung"] > 1 else "")

    def _start_bild(self, schritt):
        """Rückt auf der Flugbahn weiter. Liefert (Bild, Mischung, Luftweg, Werte im Augenblick)."""
        st = self.film.start
        n = len(st.t)
        if n > 1:
            if self.laeuft:
                self.flugzeit += schritt * self.startrate
            if self.flugzeit > st.t[-1] + NACHLAUF * self.startrate:
                self.flugzeit = self.bild_alt = 0.0
                self._part = {}
                self._saat(self.film.bilder[0], 0.0)
            pos = float(np.interp(self.flugzeit, st.t, np.arange(n)))
            i = min(int(pos), n - 2)
            dt = max(pos - self.bild_alt, 0.0) * float(np.interp(pos, np.arange(n), st.luftweg))
            if self.laeuft and self.flugzeit >= st.t[-1]:                    # am Ende strömt die Luft weiter
                dt = 0.5 * st.luftweg[-1]
            self.bild_alt = pos
            self._saatpunkte = min(self._saaten, key=lambda q: abs(q[0] - pos))[1]
        else:
            pos, i, dt = 0.0, 0, self.tempo * ((self.hi - self.lo)[0] + 2 * self.erg.c_ref) * schritt if self.laeuft else 0.0
        w = {k: float(np.interp(pos, np.arange(n), getattr(st, k))) for k in ("t", "hoehe", "weg", "vx", "vz", "neigung", "schub")}
        w["phase"] = st.phase[int(round(pos))]
        self._lage_zeigen(-w["neigung"])
        self._boden_malen(w["hoehe"], w["weg"], w["vx"])
        self.ruhe = float(np.hypot(w["vx"], w["vz"])) / self.film.v
        self.titel_setzen(self._startzeile(w))
        return i, pos - i, dt, w

    def _fluss_rechnen(self):
        """Kurze Bahnen der Luft direkt auf der von außen sichtbaren Oberfläche."""
        s, netz = self.feld, self.eingang[3]
        lang = min(0.14 * self.gr, 0.9 * self.erg.c_ref)
        # beim Flugzeug weniger Bahnen, damit die Druckfarben darunter sichtbar bleiben
        ln, zeit, gut = oberflaeche.oberflaechenbahnen(netz.haut, netz.haut_n, s, 2300 if self.drohne else 1300, lang)
        ln, zeit, gut = ln[gut.sum(1) > 5], zeit[gut.sum(1) > 5], gut[gut.sum(1) > 5]
        if not len(ln):
            self._fluss = None
            return
        pd = vtkPolyData()
        pd.SetPoints(_punkte(ln[gut]))
        pd.SetLines(_zellen(gut.sum(1), int(gut.sum())))
        rng = np.random.default_rng(2)
        ende = np.where(gut, zeit, 0).max(1)
        takt = np.maximum(ende * 1.15, 0.25 * lang)
        start = rng.random(len(ln)) * takt
        zl = gut.sum(1)
        self._fluss = (pd, zeit[gut], np.repeat(takt, zl), np.repeat(start, zl), np.repeat(np.maximum(0.30 * ende, 1e-6), zl))
        self.a_fluss.GetMapper().SetInputData(pd)

    def _fluss_malen(self):
        pd, t, takt, start, breit = self._fluss
        w = (self.zeit + start) % takt - t                  # Zeit, seit der Kopf hier vorbeikam
        a = np.where(w >= 0, np.clip(1 - w / breit, 0, 1) ** 1.3, 0) * 235
        if self.film.start is not None:                       # die Bahnen gelten für den Schnellflug
            a = a * np.clip((self.ruhe / max(self.film.ruhe, 1e-6) - 0.45) / 0.3, 0, 1)
        fb = np.full((len(a), 4), 255, np.uint8)
        fb[:, 3] = a
        _rgba(pd, fb)
        pd.Modified()

    # ---------------------------------------------------------------------------- Kräfte
    def _kraefte_weg(self):
        for t in self.kraft_teile:
            for a in t["teile"]:
                self._weg(a)
        self.kraft_teile = []

    def _pfeil(self, name, ort, richtung, kraft, farbe, regel, bezug, schild=True, verlauf=None):
        """Kraftpfeil, der an ort beginnt. regel(bild) liefert den augenblicklichen Faktor.

        verlauf: beim Start je Bild (Kraft [N], Richtung); dann ändern sich Länge, Richtung und Beschriftung.
        """
        q = vtkArrowSource()
        q.SetTipLength(0.24)
        q.SetTipRadius(0.055)
        q.SetShaftRadius(0.02)
        q.SetTipResolution(20)
        q.SetShaftResolution(14)
        m = vtkPolyDataMapper()
        m.SetInputConnection(q.GetOutputPort())
        a = vtkActor()
        a.SetMapper(m)
        a.PickableOff()
        a.GetProperty().SetColor(*theme.rgb(farbe))
        a.GetProperty().SetAmbient(0.45)
        self.vorn.AddActor(a)
        teile = [a]
        if schild:
            teile.append(self._schild(ort, f"{name} {masse(kraft / 9.80665)}", farbe, 12))
        # Länge mit der Wurzel, sonst wäre der Widerstand neben dem Gewicht nicht zu sehen
        self.kraft_teile.append(dict(teile=teile, ort=np.asarray(ort, float), ri=np.asarray(richtung, float) / np.linalg.norm(richtung),
                                     lang=0.30 * self.gr * np.sqrt(max(kraft, 0) / bezug), regel=regel, farbe=farbe, name=name,
                                     bezug=bezug, verlauf=verlauf))

    def _kraefte_bauen(self):
        """Pfeile für Auftrieb, Gewicht, Schub und Widerstand, dazu die Auftriebsverteilung am Flügel."""
        self._kraefte_weg()
        e, f, s = self.erg, self.fz, self.feld
        wind, _, hoch = lage(s.alpha).T
        W = e.v.masse * 9.80665
        k = self.film.kraft
        laengs, quer = k @ wind, k @ hoch
        eins = lambda i: 1.0                                          # noqa: E731
        if s.start is not None:
            self._kraefte_start(eins, W)
            return

        def nach(reihe):
            m = np.mean(reihe)
            return (lambda i: float(np.clip(reihe[i] / m, 0.3, 1.8))) if abs(m) > 1e-9 else eins
        if e.typ == "drohne":
            sp = np.array([e.sp[0], e.sp[1], f.schwerpunkt_cad[2]])
            schweben = s.v_flug <= 0
            T = W / max(1 - e.verlust, 0.3) if schweben else float(np.interp(s.v_flug, e.v_reihe, e.schub))
            for r, a in zip(f.rotoren, e.motorlast):
                self._pfeil("Schub", r.mitte, (0, 0, 1), min(T, e.schub_max) * a, theme.TEAL, eins, W)
            if not schweben:
                d = sum(float(np.interp(s.v_flug, e.v_reihe, e.anteile[:, i])) for i in range(3))
                self._pfeil("Widerstand", sp, wind, d, theme.ROT, nach(laengs), W)
                ab = T * float(np.cos(np.radians(s.alpha))) - W             # der geneigte Rahmen wird auch nach unten gedrückt
                if ab > 0.08 * W:
                    self._pfeil("Abtrieb", sp + 0.05 * self.gr * wind, -hoch, ab, theme.ROT, eins, W)
        else:
            sp = np.array([e.x_sp, 0, f.schwerpunkt_cad[2]])
            d = float(0.5 * e.v.dichte * s.v_flug**2 * e.s_ref * np.interp(s.alpha, e.alpha[: e.i_max + 1], e.cw[: e.i_max + 1]))
            ca = float(np.interp(s.alpha, e.alpha[: e.i_max + 1], e.ca[: e.i_max + 1]))
            L = 0.5 * e.v.dichte * s.v_flug**2 * e.s_ref * ca
            self._pfeil("Auftrieb", sp, hoch, L, theme.TEAL, nach(quer), W)
            hinten = np.array([self.hi[0], 0, f.schwerpunkt_cad[2]])
            self._pfeil("Widerstand", hinten, wind, d, theme.ROT, nach(laengs), W)
            for r in f.rotoren:
                self._pfeil("Schub", r.mitte, r.achse, d / len(f.rotoren), theme.BLAU, eins, W)
            if not f.rotoren:
                self._pfeil("Schub", [self.lo[0], 0, f.schwerpunkt_cad[2]], -wind, d, theme.BLAU, eins, W)
            i = int(np.argmin(np.abs(e.alpha - s.alpha)))
            st = [(n, x) for n, x in enumerate(e.streifen) if x.rolle.startswith("fluegel") and not x.verdeckt]
            cl = np.array([e.cl[i][n] * x.tiefe for n, x in st])
            gr = max(np.abs(cl).max(), 1e-9)
            for (n, x), c in zip(st, cl):
                self._pfeil("", x.viertel, hoch * np.sign(c or 1), W * 0.35 * (c / gr) ** 2, theme.TEAL, nach(quer), W, False)
        self._pfeil("Gewicht", sp, -hoch, W, theme.AMBER, eins, W)

    def _kraefte_start(self, eins, W):
        """Kräfte während des Starts: Schub je Motor, Gewicht und Luftwiderstand, je Bild neu."""
        e, f, st = self.erg, self.fz, self.film.start
        sp = np.array([e.sp[0], e.sp[1], f.schwerpunkt_cad[2]])
        achsen = [lage(-n) for n in st.neigung]
        for r, a in zip(f.rotoren, e.motorlast):
            self._pfeil("Schub", r.mitte, (0, 0, 1), W / 4, theme.TEAL, eins, W, verlauf=[(q * a, np.array([0, 0, 1.0])) for q in st.schub])
        self._pfeil("Gewicht", sp, (0, 0, -1), W, theme.AMBER, eins, W, verlauf=[(W, -q[:, 2]) for q in achsen])
        d = [sum(float(np.interp(v, e.v_reihe, e.anteile[:, i])) for i in range(3)) for v in st.vx]
        self._pfeil("Widerstand", sp, (1, 0, 0), W, theme.ROT, eins, W, verlauf=[(x, q[:, 0]) for x, q in zip(d, achsen)])

    def _kraefte_malen(self, i):
        an = self.zeige["kraefte"]
        for t in self.kraft_teile:
            for a in t["teile"]:
                a.SetVisibility(an)
            if not an:
                continue
            l = max(t["lang"] * t["regel"](i), 1e-6)
            x = t["ri"]
            if t["verlauf"] is not None:
                kraft, x = t["verlauf"][i]
                l = max(0.30 * self.gr * np.sqrt(max(kraft, 0) / t["bezug"]), 1e-6)
                da = bool(kraft > 0.03 * t["bezug"])                          # winzige Pfeile weglassen
                for a in t["teile"]:
                    a.SetVisibility(da)
                t["teile"][1].SetInput(f"{t['name']} {masse(kraft / 9.80665)}")
            y = np.cross([0, 1.0, 0] if abs(x[1]) < 0.9 else [1.0, 0, 0], x)
            y /= np.linalg.norm(y)
            m = np.eye(4)
            # Dicke unabhängig von der Länge, damit kurze Pfeile sichtbar bleiben
            dick = max(0.5 * l, 0.11 * self.gr) if len(t["teile"]) > 1 else 0.05 * self.gr
            m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x * l, y * dick, np.cross(x, y) * dick, t["ort"]
            v = vtkMatrix4x4()
            v.DeepCopy(m.reshape(-1).tolist())
            t["teile"][0].SetUserMatrix(v)
            if len(t["teile"]) > 1:
                t["teile"][1].SetPosition(*(t["ort"] + x * (l + 0.035 * self.gr)))

    # ------------------------------------------------------------------------- Animation
    def _tick(self):
        if self.film is not None:
            jetzt = time.monotonic()                          # nach der Uhr gehen, damit das angezeigte Tempo auch auf langsamen Rechnern stimmt
            self.weiter(float(np.clip(jetzt - self.zuletzt, 0.4 * BILD, 4 * BILD)))
            self.zuletzt = jetzt
            self.zeichne()

    def weiter(self, schritt):
        """Rückt die Animation um schritt Sekunden Anzeigezeit weiter, ohne zu zeichnen."""
        fi = self.film
        self.takt += 1
        lx = (self.hi - self.lo)[0] + 2 * self.erg.c_ref
        dt = self.tempo * lx * schritt if self.laeuft else 0.0        # Weg der Anströmung in diesem Bild
        self.ruhe = fi.ruhe
        n = len(fi.bilder)
        drehzahl = 1.0
        if fi.start is not None:
            i, misch, dt, w = self._start_bild(schritt)
            f0, f1 = fi.bilder[i], fi.bilder[min(i + 1, n - 1)]
            drehzahl = float(np.clip(np.sqrt(max(w["schub"], 0) / max(self.erg.v.masse * 9.80665, 1e-9)), 0, 1.5))
        self.zeit += dt
        if fi.start is not None:
            pass
        elif n > 1:
            pos = (self.zeit / fi.v / fi.dt) % n
            i, misch = int(pos), pos - int(pos)
            f0, f1 = fi.bilder[i], fi.bilder[(i + 1) % n]
        else:
            i, misch, f0, f1 = 0, 0.0, fi.bilder[0], fi.bilder[0]
        if self.laeuft:
            for a, r, dreht in self.rotor_teile:                 # stark verlangsamt, sonst wäre nur Flimmern zu sehen
                if dreht:
                    a.RotateWXYZ(r.drehsinn * min(17.0, 9.0 + 14.0 * self.tempo) * min(drehzahl, 1.0) * schritt / BILD, *r.achse)
        self.a_fluss.SetVisibility(self.zeige["oberfluss"] and self._fluss is not None)
        if self.zeige["oberfluss"] and self._fluss is not None:
            self._fluss_malen()
        if self.kraft_teile:
            self._kraefte_malen(min(int(round(i + misch)), n - 1) if fi.start is not None else i)
        if self.oberfl_art == "druck" and self.feld is not None and fi.cp is not None and (self.laeuft or self.takt < 3):
            w = (1 - misch) * fi.cp[i].astype(np.float32) + misch * fi.cp[(i + 1) % n].astype(np.float32)        # Start: i + 1 < n
            _rgba(self.pd, farben(w, theme.SKALA_DRUCK, -1.5, 1.0))
            self.pd.Modified()
        self.a_partikel.SetVisibility(self.zeige["partikel"])
        if self.zeige["partikel"] and (self.laeuft or self.takt < 3):
            self._partikel(dt, f0, f1, misch)
        if self.zeige["linien"] and fi.start is not None:
            self._linien_start(i)
        self.a_linien.SetVisibility(self.zeige["linien"] and self._linien is not None)
        if self.zeige["linien"] and self._linien is not None and fi.start is None:
            pd, fb, ph = self._linien
            w = (ph - self.zeit) / (0.28 * self.gr) % 1.0
            a = 45 + 200 * np.clip(1 - np.abs(w - 0.5) * 3.2, 0, 1) ** 1.5
            _rgba(pd, np.concatenate([fb, a[:, None]], 1))
            pd.Modified()
        wirb = self.zeige["wirbel"] and self.feld is not None
        self.a_wirbel.SetVisibility(wirb)
        if wirb:
            self.a_wirbel.GetMapper().SetInputData(self._wirbel_bild(i // 2 * 2))
        self.a_schnitt.SetVisibility(self.zeige["schnitt"])
        if self.zeige["schnitt"]:
            self._schnitt_malen((1 - misch) * f0 + misch * f1 if n > 1 else f0)

    def _partikel(self, dt, f0, f1, misch):
        q, fi = self._part, self.film
        ende = fi.urspr[0] + fi.dx * (f0.shape[1] - 2.2) if not self.drohne else 1e9
        teil = max(1, int(np.ceil(dt / (1.2 * fi.dx))))
        rng = np.random.default_rng(self.takt)
        for _ in range(teil):
            oberflaeche.partikel_schritt(q["p"], q["alter"], q["tempo"], f0, f1, misch, fi.urspr, fi.dx, fi.halb,
                                         dt / teil, self._saatpunkte, ende, rng.random(N_PARTIKEL))
        neu = q["alter"] < teil
        q["spur"][:, 1:] = q["spur"][:, :-1]
        q["v"][:, 1:] = q["v"][:, :-1]
        q["spur"][:, 0] = q["p"]
        q["v"][:, 0] = q["tempo"]
        q["spur"][neu] = q["p"][neu, None]
        pd = q["pd"]
        pd.SetPoints(_punkte(q["spur"].reshape(-1, 3)))
        # Luft mit unveränderter Geschwindigkeit tritt zurück, beschleunigte und gebremste Luft fällt auf
        a = np.tile(np.linspace(1, 0.03, N_SCHWEIF) ** 1.2, N_PARTIKEL)
        if fi.start is None:
            stark = np.abs(q["v"].reshape(-1) - fi.ruhe) / (0.22 if fi.ruhe > 0.3 else 0.45)
        else:                                                    # der Maßstab wächst mit dem Tempo des Quadrocopters
            stark = np.abs(q["v"].reshape(-1) - self.ruhe) / max(0.22 * self.ruhe, 0.45 * 2 * self.erg.v_i / fi.v)
        a = a * (42 + 200 * np.clip(stark, 0, 1))
        _rgba(pd, np.concatenate([farben(q["v"].reshape(-1), *self.tempo_skala()), a[:, None]], 1))
        pd.Modified()

    def _wirbel_bild(self, i):
        if i in self._wirbel:
            return self._wirbel[i]
        fi = self.film
        q = oberflaeche.q_kriterium(fi.bilder[i], fi.fest | fi.nah, fi.dx / self.erg.c_ref)
        if fi.start is not None:                           # auf das Tempo des Augenblicks beziehen
            q /= max(float(fi.start.bezug[i]), 0.05) ** 2
        if "grenze" not in self._wirbel or fi.start is not None:            # beim Start wechselt die Strömung, daher je Bild
            pos = q[q > 0]
            anteil, oben = (97.5, 8.0) if fi.start is None else (98.0, 500.0)
            self._wirbel["grenze"] = float(np.clip(np.percentile(pos, anteil), 0.12, oben)) if len(pos) else 1.0
        urspr = fi.urspr.copy()
        if fi.halb:                                        # auf beide Seiten spiegeln
            q = np.concatenate([q[:, :0:-1], q[:, 1:]], 1)
            urspr[1] = -(fi.urspr[1] + (fi.fest.shape[1] - 1) * fi.dx)
        img = vtkImageData()
        img.SetDimensions(*q.shape)
        img.SetOrigin(*urspr)
        img.SetSpacing(fi.dx, fi.dx, fi.dx)
        img.GetPointData().SetScalars(nps.numpy_to_vtk(q.ravel(order="F"), deep=True))
        k = vtkFlyingEdges3D()
        k.SetInputData(img)
        k.SetValue(0, self._wirbel["grenze"])
        k.ComputeNormalsOn()
        k.Update()
        pd = vtkPolyData()
        pd.ShallowCopy(k.GetOutput())
        self._wirbel[i] = pd
        return pd

    # ------------------------------------------------------------------------ Schnittebene
    def schnitt_grenzen(self):
        """Verschiebebereich der aktuellen Schnittebene in Metern."""
        if self.schnitt_achse == "laengs":
            return -float(self.hi[1]), float(self.hi[1])
        if self.schnitt_achse == "quer":
            return float(self.lo[0]), float(self.hi[0] + 1.2 * self.erg.c_ref if self.erg else self.hi[0])
        return float(self.lo[2]), float(self.hi[2])

    def _schnitt_malen(self, u):
        fi = self.film
        nx, ny, nz = u.shape[1:]
        g = [fi.urspr[a] + np.arange(m) * fi.dx for a, m in enumerate((nx, ny, nz))]
        lage = self.schnitt_lage
        if self.schnitt_achse == "laengs":
            k, a, (s, t) = 1, g[1], (0, 2)
        elif self.schnitt_achse == "quer":
            k, a, (s, t) = 0, g[0], (1, 2)
        else:
            k, a, (s, t) = 2, g[2], (0, 1)
        wo = abs(lage) if fi.halb and k == 1 else lage            # halbes Rechengebiet: linke Seite ist gespiegelt
        i = int(np.clip(np.searchsorted(a, wo) - 1, 0, len(a) - 2))
        w = float(np.clip((wo - a[i]) / fi.dx, 0, 1))
        sch = np.take(u, i, k + 1) * (1 - w) + np.take(u, i + 1, k + 1) * w
        fest = np.take(fi.fest, i if w < 0.5 else i + 1, k)
        tempo = np.sqrt((sch**2).sum(0))
        gs, gt = g[s], g[t]
        if fi.halb and 1 in (s, t):                                # auf beide Seiten spiegeln
            if s == 1:
                gs = np.concatenate([-gs[:0:-1], gs[1:]])
                tempo, fest = np.concatenate([tempo[:0:-1], tempo[1:]]), np.concatenate([fest[:0:-1], fest[1:]])
            else:
                gt = np.concatenate([-gt[:0:-1], gt[1:]])
                tempo = np.concatenate([tempo[:, :0:-1], tempo[:, 1:]], 1)
                fest = np.concatenate([fest[:, :0:-1], fest[:, 1:]], 1)
        n, m = tempo.shape
        p = np.zeros((n, m, 3), np.float32)
        p[..., s], p[..., t], p[..., k] = gs[:, None], gt[None], lage
        idx = np.arange(n * m).reshape(n, m)
        vier = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        pd = vtkPolyData()
        pd.SetPoints(_punkte(p.reshape(-1, 3)))
        pd.SetPolys(_zellen(np.full(len(vier), 4), 0, vier.reshape(-1).astype(np.int64)))
        fb = farben(tempo.reshape(-1), *self.tempo_skala())
        rand = np.minimum(np.minimum(np.arange(n), np.arange(n)[::-1])[:, None], np.minimum(np.arange(m), np.arange(m)[::-1])[None])
        al = np.where(fest, 0, np.clip(rand * 60, 0, 235))
        if fi.start is not None:                                     # unter dem Boden nichts zeigen
            j = min(int(round(self.bild_alt)), len(fi.start.t) - 1)
            if fi.start.neigung[j] < 1:
                al = np.where(p[..., 2] < fi.start.boden - fi.start.hoehe[j], 0, al)
        al = al.reshape(-1, 1)
        _rgba(pd, np.concatenate([fb, al], 1))
        self.a_schnitt.GetMapper().SetInputData(pd)
        self.a_schnitt.SetVisibility(self.zeige["schnitt"])

    def zeitlupe(self) -> float:
        """Verhältnis wirkliche Zeit : Anzeigezeit."""
        if self.erg is None or self.film is None:
            return 0.0
        if self.film.start is not None:
            return 1 / self.startrate
        lx = (self.hi - self.lo)[0] + 2 * self.erg.c_ref
        return self.film.v / (self.tempo * lx)

    # ------------------------------------------------------------------------------ Video
    def kopie(self, breite, hoehe) -> "Ansicht3D":
        """Zweite Ansicht ohne Fenster mit demselben Inhalt, Blick und denselben Schaltern."""
        a = Ansicht3D((breite, hoehe))
        a.modell_setzen(self.eingang[0], kamera=False, rotoren=self.eingang[1], propeller=self.eingang[2], netz=self.eingang[3])
        a.zeige = dict(self.zeige)
        a.schnitt_achse, a.schnitt_lage, a.tempo, a.oberfl_art = self.schnitt_achse, self.schnitt_lage, self.tempo, self.oberfl_art
        a.ergebnis_setzen(self.fz, self.erg)
        if getattr(self, "fest", 0) and self.marken:
            a.punkte_zeigen(*self.punkte_eingang)
        a.alpha = self.alpha
        q, k = self.ren.GetActiveCamera(), a.ren.GetActiveCamera()
        for w in ("FocalPoint", "Position", "ViewUp"):
            getattr(k, "Set" + w)(*getattr(q, "Get" + w)())
        # im Hochformat weiter weg gehen, damit das Modell in die Breite passt
        b, h = self.rw.GetSize()
        k.SetViewAngle(q.GetViewAngle())
        eng = min(b / max(h, 1), 1.6) / (breite / hoehe)
        if eng > 1:
            f, o = np.array(k.GetFocalPoint()), np.array(k.GetPosition())
            k.SetPosition(*(f + (o - f) * eng))
        a._blick = ("", np.zeros(3))
        titel = self.titeltext
        a.feld_setzen(self.fz, self.erg, self.feld)
        a.uhr_stopp()
        if self.film.start is None:
            a.titel_setzen(titel)
        return a

    def pixel(self) -> np.ndarray:
        """Zeichnet und liefert das Bild als (Höhe, Breite, 3) uint8, oberste Zeile zuerst."""
        self.zeichne()
        b, h = self.rw.GetSize()
        a = vtkUnsignedCharArray()
        self.rw.GetPixelData(0, 0, b - 1, h - 1, 0, a, 0)
        return nps.vtk_to_numpy(a).reshape(h, b, 3)[::-1]

    def drehen(self, grad):
        """Kamera um die Senkrechte durch den Blickpunkt drehen."""
        cam = self.ren.GetActiveCamera()
        hoch = lage(self.alpha)[:, 2]
        f, p, u = (np.array(x()) for x in (cam.GetFocalPoint, cam.GetPosition, cam.GetViewUp))
        w = np.radians(grad)
        k = np.array([[0, -hoch[2], hoch[1]], [hoch[2], 0, -hoch[0]], [-hoch[1], hoch[0], 0]])
        r = np.eye(3) + np.sin(w) * k + (1 - np.cos(w)) * k @ k
        cam.SetPosition(*(f + r @ (p - f)))
        cam.SetViewUp(*(r @ u))

    def schliessen(self):
        """Gibt die Ansicht ohne Fenster frei."""
        self.uhr_stopp()
        self.rw.Finalize()
        self.deleteLater()
