"""3D-Ansicht (VTK in Qt): Modell, Lagepfeile, Druck, Partikel, Stromlinien, Wirbel, Schnittebene."""
from __future__ import annotations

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
from vtkmodules.vtkCommonCore import vtkLookupTable, vtkPoints  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData  # noqa: E402
from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkFeatureEdges, vtkFlyingEdges3D, vtkPolyDataNormals  # noqa: E402
from vtkmodules.vtkFiltersSources import vtkArrowSource, vtkSphereSource  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: E402
from vtkmodules.vtkIOImage import vtkPNGWriter  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor, vtkBillboardTextActor3D, vtkCellPicker, vtkPolyDataMapper, vtkRenderer, vtkTextActor, vtkWindowToImageFilter,
)

from ..kern import oberflaeche  # noqa: E402
from . import theme  # noqa: E402

N_PARTIKEL = 3200
N_SCHWEIF = 12


def farbtabelle(skala, a, b, n=256) -> vtkLookupTable:
    t = vtkLookupTable()
    t.SetNumberOfTableValues(n)
    t.SetRange(a, b)
    x = np.linspace(0, 1, n)
    st = [s for s, _ in skala]
    f = np.array([theme.rgb(c) for _, c in skala])
    for i in range(n):
        t.SetTableValue(i, *(float(np.interp(x[i], st, f[:, k])) for k in range(3)), 1.0)
    t.SetNanColor(0, 0, 0, 0)
    return t


def farben(werte, skala, a, b) -> np.ndarray:
    """Werte -> RGB uint8."""
    x = np.clip((werte - a) / (b - a), 0, 1)
    st = [s for s, _ in skala]
    f = np.array([theme.rgb(c) for _, c in skala]) * 255
    return np.stack([np.interp(x, st, f[:, k]) for k in range(3)], -1).astype(np.uint8)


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


class Ansicht3D(QWidget):
    gewaehlt = Signal(object, object)        # Punkt, Normale (flugzeugfest)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.vtk = QVTKRenderWindowInteractor(self)
        lay.addWidget(self.vtk)
        self.rw = self.vtk.GetRenderWindow()
        self.ren = vtkRenderer()
        self.ren.SetBackground(*theme.rgb("#0B0E12"))
        self.ren.SetBackground2(*theme.rgb("#1A2028"))
        self.ren.GradientBackgroundOn()
        self.ren.SetUseFXAA(True)
        self.rw.SetMultiSamples(0)
        self.rw.AddRenderer(self.ren)
        self.iren = self.rw.GetInteractor()
        self.stil = vtkInteractorStyleTrackballCamera()
        self.iren.SetInteractorStyle(self.stil)
        self.iren.AddObserver("LeftButtonPressEvent", self._druck, 10.0)
        self.iren.AddObserver("LeftButtonReleaseEvent", self._los, 10.0)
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

        self.modell = self.kanten = None
        self.fz = self.feld = self.erg = None
        self.film = None
        self.lage_teile = []
        self.marken = []
        self.oberfl_art = "modell"
        self.zeige = dict(partikel=True, linien=False, wirbel=False, schnitt=False)
        self.schnitt_achse, self.schnitt_lage = "laengs", 0.0
        self.tempo = 0.35                    # Durchläufe pro Sekunde
        self.laeuft = True
        self.zeit = 0.0
        self.takt = 0
        self._linien = self._wirbel = None
        self._part = {}
        self._aktoren_bauen()
        self.uhr = QTimer(self)
        self.uhr.setInterval(33)
        self.uhr.timeout.connect(self._tick)

    def starten(self):
        self.vtk.Initialize()
        self.vtk.Start()

    def zeichne(self):
        self.rw.Render()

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
        self.a_partikel = aktor(breite=1.5)
        self.a_linien = aktor(breite=1.8)
        self.a_schnitt = aktor()
        self.a_schnitt.GetProperty().SetOpacity(0.92)
        self.a_wirbel = aktor(licht=True)
        self.a_wirbel.GetMapper().ScalarVisibilityOff()
        q = self.a_wirbel.GetProperty()
        q.SetColor(*theme.rgb(theme.TEAL))
        q.SetAmbient(0.25)
        q.SetOpacity(0.45)
        q.SetSpecular(0.3)

    def modell_setzen(self, dreiecke: np.ndarray, kamera=True):
        """Zeigt das Modell in flugzeugfesten Achsen (Meter)."""
        self.feld_loeschen()
        self.fz = None
        for a in (self.modell, self.kanten):
            if a is not None:
                self.ren.RemoveActor(a)
        self.hinweis.SetVisibility(False)
        self.lo, self.hi = dreiecke.reshape(-1, 3).min(0), dreiecke.reshape(-1, 3).max(0)
        self.gr = float(np.linalg.norm(self.hi - self.lo))
        fein, _ = oberflaeche.verfeinern(dreiecke, float((self.hi - self.lo).max()) / 170, 700_000)
        pd = vtkPolyData()
        pd.SetPoints(_punkte(fein.reshape(-1, 3)))
        pd.SetPolys(_zellen(np.full(len(fein), 3), 3 * len(fein)))
        rein = vtkCleanPolyData()
        rein.SetInputData(pd)
        rein.SetTolerance(1e-6)
        nor = vtkPolyDataNormals()
        nor.SetInputConnection(rein.GetOutputPort())
        nor.SetFeatureAngle(38)
        nor.SplittingOn()
        nor.ConsistencyOff()
        nor.Update()
        self.pd = nor.GetOutput()
        m = vtkPolyDataMapper()
        m.SetInputData(self.pd)
        m.SetColorModeToDirectScalars()
        m.ScalarVisibilityOff()
        self.modell = vtkActor()
        self.modell.SetMapper(m)
        q = self.modell.GetProperty()
        q.SetColor(*theme.rgb("#8D97A5"))
        q.SetAmbient(0.22)
        q.SetDiffuse(0.8)
        q.SetSpecular(0.22)
        q.SetSpecularPower(28)
        self.ren.AddActor(self.modell)
        # Umrisskanten aus dem ursprünglichen Netz
        roh = vtkPolyData()
        roh.SetPoints(_punkte(dreiecke.reshape(-1, 3)))
        roh.SetPolys(_zellen(np.full(len(dreiecke), 3), 3 * len(dreiecke)))
        rein2 = vtkCleanPolyData()
        rein2.SetInputData(roh)
        rein2.SetTolerance(1e-6)
        kf = vtkFeatureEdges()
        kf.SetInputConnection(rein2.GetOutputPort())
        kf.SetFeatureAngle(38)
        kf.BoundaryEdgesOff()
        kf.NonManifoldEdgesOff()
        kf.ColoringOff()
        km = vtkPolyDataMapper()
        km.SetInputConnection(kf.GetOutputPort())
        km.ScalarVisibilityOff()
        self.kanten = vtkActor()
        self.kanten.SetMapper(km)
        self.kanten.PickableOff()
        self.kanten.GetProperty().SetColor(*theme.rgb("#20262E"))
        self.kanten.GetProperty().SetLineWidth(1.2)
        self.ren.AddActor(self.kanten)
        self.oberfl_art = "modell"
        self._marken_weg()
        self.lagepfeile()
        if kamera:
            self.blick("iso")
        self.zeichne()

    # --------------------------------------------------------------------- Lagepfeile
    def lagepfeile(self, an=True):
        for a in self.lage_teile:
            self.ren.RemoveActor(a)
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

    def _schild(self, p, name, farbe, groesse=13, versatz=(0, 0)):
        t = vtkBillboardTextActor3D()
        t.SetInput(name)
        t.SetPosition(*[float(x) for x in p])
        t.SetDisplayOffset(*versatz)
        q = t.GetTextProperty()
        q.SetFontSize(groesse)
        q.BoldOn()
        q.SetColor(*theme.rgb(farbe))
        q.SetBackgroundColor(*theme.rgb(theme.FELD))
        q.SetBackgroundOpacity(0.72)
        q.SetJustificationToCentered()
        q.SetVerticalJustificationToCentered()
        t.PickableOff()
        self.ren.AddActor(t)
        return t

    # ------------------------------------------------------------------------- Marken
    def _marken_weg(self):
        for a in self.marken:
            self.ren.RemoveActor(a)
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
        self.ren.AddActor(a)
        return a

    def punkte_zeigen(self, x_sp, x_np, z):
        """Schwerpunkt und Neutralpunkt markieren."""
        self._marken_weg()
        oben = np.array([0, 0, 0.09 * self.gr])
        for x, name, farbe, v in ((x_sp, "Schwerpunkt", theme.TEAL, (-46, 0)), (x_np, "Neutralpunkt", theme.AMBER, (50, 18))):
            p = np.array([x, 0, z]) + oben
            self.marken += [self._kugel(p, 0.006 * self.gr, farbe), self._schild(p, name, theme.TEXT, 12, v)]
        self.fest = len(self.marken)

    def stelle_zeigen(self, p, name, farbe):
        """Schwachstelle hervorheben und Kamera hinfahren."""
        for a in self.marken[getattr(self, "fest", 0):]:
            self.ren.RemoveActor(a)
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
    def blick(self, name):
        if self.modell is None:
            return
        richt = {"iso": ((-1.0, -0.95, 0.62), (0, 0, 1)), "vorn": ((-1, 0, 0), (0, 0, 1)), "hinten": ((1, 0, 0), (0, 0, 1)),
                 "links": ((0, -1, 0), (0, 0, 1)), "rechts": ((0, 1, 0), (0, 0, 1)), "oben": ((0, 0, 1), (-1, 0, 0)),
                 "unten": ((0, 0, -1), (-1, 0, 0)), "heck": ((1.0, -0.9, 0.55), (0, 0, 1))}
        d, hoch = richt[name]
        c = (self.lo + self.hi) / 2
        if self.feld is not None or self.film is not None:
            c = c + np.array([0.12 * (self.hi - self.lo)[0], 0, 0])
        cam = self.ren.GetActiveCamera()
        d = np.array(d, float) / np.linalg.norm(d)
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + d * self.gr * 1.95))
        cam.SetViewUp(*hoch)
        self.ren.ResetCameraClippingRange()
        self.zeichne()

    def _druck(self, *_):
        self._start = self.iren.GetEventPosition()

    def _los(self, *_):
        p, self._start = self._start, None
        if p is None or not self.waehlen or self.modell is None:
            return
        q = self.iren.GetEventPosition()
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) > 4:
            return
        if self.sucher.Pick(q[0], q[1], 0, self.ren) and self.sucher.GetActor() is self.modell:
            self.gewaehlt.emit(np.array(self.sucher.GetPickPosition()), np.array(self.sucher.GetPickNormal()))

    def bild_speichern(self, pfad, faktor=1):
        f = vtkWindowToImageFilter()
        f.SetInput(self.rw)
        f.SetScale(faktor)
        f.SetInputBufferTypeToRGB()
        f.ReadFrontBufferOff()
        f.Update()
        w = vtkPNGWriter()
        w.SetFileName(pfad)
        w.SetInputConnection(f.GetOutputPort())
        w.Write()

    # ----------------------------------------------------------------------- Strömung
    def feld_loeschen(self):
        self.uhr_stopp()
        self.feld = self.erg = self.film = None
        self._linien = self._wirbel = None
        self._part = {}
        for a in (self.a_partikel, self.a_linien, self.a_schnitt, self.a_wirbel):
            a.VisibilityOff()

    def uhr_stopp(self):
        if hasattr(self, "uhr"):
            self.uhr.stop()

    def ergebnis_setzen(self, fz, erg):
        """Beiwerte sind da (noch ohne 3D-Simulation)."""
        self.fz, self.erg = fz, erg
        self.lagepfeile(False)

    def live(self, film):
        """Zwischenstand der laufenden Simulation."""
        neu = self.film is None
        self.film = film
        self._feld_mittel = film.bilder[0]
        if neu:
            self._ziele()
            self._saat()
            self.uhr.start()
        self._schnitt_malen(film.bilder[0])

    def feld_setzen(self, fz, erg, feld):
        """Fertige Simulation übernehmen."""
        self.fz, self.erg, self.feld = fz, erg, feld
        self.film = feld.aufz
        self._feld_mittel = feld.aufz.bilder.mean(0)
        self.zeit = 0.0
        self._ziele()
        self._saat()
        self._linien_rechnen()
        self._wirbel = {}
        n = nps.vtk_to_numpy(self.pd.GetPointData().GetNormals())
        p = nps.vtk_to_numpy(self.pd.GetPoints().GetData()).astype(float)
        self._cp, self._abl = oberflaeche.auf_oberflaeche(fz, feld, p, n.astype(float))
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
            legende = ("Druckbeiwert", theme.SKALA_DRUCK, [(0, "−1,5 Sog"), (0.6, "0"), (1, "+1 Stau")])
        elif art == "abloesung" and self.feld is not None:
            werte = farben(self._abl, theme.SKALA_ABLOESUNG, 0, 1)
            legende = ("Strömung an der Oberfläche", theme.SKALA_ABLOESUNG, [(0, "anliegend"), (1, "abgelöst")])
        elif art == "reserve" and self.erg is not None:
            werte = farben(self._reserve(), theme.SKALA_RESERVE, 0, 1)
            legende = ("Auslastung bis zum Abriss", theme.SKALA_RESERVE, [(0, "0 %"), (0.5, "50 %"), (1, "100 %")])
        if werte is None:
            m.ScalarVisibilityOff()
        else:
            _rgba(self.pd, werte)
            m.ScalarVisibilityOn()
            m.SetScalarModeToUsePointData()
        self.kanten.SetVisibility(werte is None)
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
        rng = np.random.default_rng(3)
        z, fest = [], []
        f = self.fz
        c = self.erg.c_ref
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
        self._ziel = np.array(z + fest)
        del rng

    def _saat(self):
        fi = self.film
        u = self._feld_mittel
        h = 0.6 * fi.dx
        n = int(1.5 * (self.hi[0] - self.lo[0] + 2 * self.erg.c_ref) / h)
        p, v, von, bis = oberflaeche.stromlinien(self._ziel, u, fi.urspr, fi.dx, fi.halb, h, 1, n)
        x0 = fi.urspr[0] + 1.6 * fi.dx
        anfang = p[np.arange(len(p)), von]
        gut = anfang[:, 0] < x0 + 0.35 * self.erg.c_ref
        s = anfang[gut] if gut.sum() > 20 else anfang
        # leicht streuen, damit Bänder statt einzelner Fäden entstehen
        rng = np.random.default_rng(5)
        s = np.repeat(s, 4, 0) + rng.normal(0, 0.012 * self.erg.c_ref, (4 * len(s), 3)) * [0, 1, 1]
        self._saatpunkte = np.ascontiguousarray(s, np.float64)
        alt = self._part.get("p")
        if alt is None:
            p = s[rng.integers(0, len(s), N_PARTIKEL)].astype(np.float64)
            # gleichmäßig über die Strecke verteilen
            weg = (fi.urspr[0] + fi.dx * u.shape[1]) - p[:, 0]
            z = rng.random(N_PARTIKEL)
            lin, tempo, von, bis = oberflaeche.stromlinien(p, u, fi.urspr, fi.dx, fi.halb, h, int(1.3 * weg.max() / h), 0)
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
        m = int(1.6 * (self.hi[0] - self.lo[0] + 3 * self.erg.c_ref) / h)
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
        self._linien = (pd, farben(np.concatenate(vs), theme.SKALA_TEMPO, 0.4, 1.6), np.concatenate(phase))
        self.a_linien.GetMapper().SetInputData(pd)

    # ------------------------------------------------------------------------- Animation
    def _tick(self):
        if self.film is None:
            return
        fi = self.film
        self.takt += 1
        lx = (self.hi - self.lo)[0] + 2 * self.erg.c_ref
        dt = self.tempo * lx * 0.033 if self.laeuft else 0.0          # Weg der Anströmung in diesem Bild
        self.zeit += dt
        n = len(fi.bilder)
        if n > 1:
            pos = (self.zeit / self.erg.v_reise / fi.dt) % n
            i, misch = int(pos), pos - int(pos)
            f0, f1 = fi.bilder[i], fi.bilder[(i + 1) % n]
        else:
            i, misch, f0, f1 = 0, 0.0, fi.bilder[0], fi.bilder[0]
        self.a_partikel.SetVisibility(self.zeige["partikel"])
        if self.zeige["partikel"] and (self.laeuft or self.takt < 3):
            self._partikel(dt, f0, f1, misch)
        self.a_linien.SetVisibility(self.zeige["linien"] and self._linien is not None)
        if self.zeige["linien"] and self._linien is not None:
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
        self.zeichne()

    def _partikel(self, dt, f0, f1, misch):
        q, fi = self._part, self.film
        ende = fi.urspr[0] + fi.dx * (f0.shape[1] - 2.2)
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
        a = a * (42 + 200 * np.clip(np.abs(q["v"].reshape(-1) - 1) / 0.22, 0, 1))
        _rgba(pd, np.concatenate([farben(q["v"].reshape(-1), theme.SKALA_TEMPO, 0.4, 1.6), a[:, None]], 1))
        pd.Modified()

    def _wirbel_bild(self, i):
        if i in self._wirbel:
            return self._wirbel[i]
        fi = self.film
        q = oberflaeche.q_kriterium(fi.bilder[i], fi.fest | fi.nah, fi.dx / self.erg.c_ref)
        if "grenze" not in self._wirbel:
            pos = q[q > 0]
            self._wirbel["grenze"] = float(np.clip(np.percentile(pos, 97.5), 0.12, 8.0)) if len(pos) else 1.0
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
        fb = farben(tempo.reshape(-1), theme.SKALA_TEMPO, 0.4, 1.6)
        rand = np.minimum(np.minimum(np.arange(n), np.arange(n)[::-1])[:, None], np.minimum(np.arange(m), np.arange(m)[::-1])[None])
        al = np.where(fest, 0, np.clip(rand * 60, 0, 235)).reshape(-1, 1)
        _rgba(pd, np.concatenate([fb, al], 1))
        self.a_schnitt.GetMapper().SetInputData(pd)
        self.a_schnitt.SetVisibility(self.zeige["schnitt"])

    def zeitlupe(self) -> float:
        """Verhältnis wirkliche Zeit : Anzeigezeit."""
        if self.erg is None:
            return 0.0
        lx = (self.hi - self.lo)[0] + 2 * self.erg.c_ref
        return self.erg.v_reise / (self.tempo * lx)
