"""STEP-Dateien einlesen und in Dreiecke umwandeln (Open CASCADE).

Das Einlesen läuft in einem eigenen Prozess (siehe ``lade_im_prozess``): Open CASCADE blockiert
den Python-Interpreter während des Lesens, und eine beschädigte Datei darf das Programm nicht
mitreißen.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np

ENDUNGEN = (".stp", ".step")


class LadeFehler(Exception):
    pass


@dataclass
class RohModell:
    """Dreiecke in Millimetern, Koordinaten wie in der STEP-Datei."""
    dreiecke: np.ndarray        # (n, 3, 3) float64
    koerper: np.ndarray         # (n,) int, Körpernummer; -1 = lose Fläche ohne Volumen
    volumen: np.ndarray         # (k,) mm³ je Körper
    schwerpunkte: np.ndarray    # (k, 3) mm
    name: str = ""
    # Zylinderflächen des CAD-Modells: Punkt auf der Achse (3), Richtung (3), Radius, Höhe, Umfangswinkel
    zylinder: np.ndarray = field(default_factory=lambda: np.zeros((0, 9)))

    @property
    def anzahl_koerper(self) -> int:
        return len(self.volumen)

    @property
    def grenzen(self):
        p = self.dreiecke.reshape(-1, 3)
        return p.min(0), p.max(0)


def _dreiecke_der_flaechen(form, versatz_koerper: int, aus_t: list, aus_k: list):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    exp = TopExp_Explorer(form, TopAbs_FACE)
    while exp.More():
        flaeche = TopoDS.Face(exp.Current())
        exp.Next()
        ort = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(flaeche, ort)
        if tri is None or tri.NbTriangles() == 0:
            continue
        trsf = ort.Transformation()
        gleich = ort.IsIdentity()
        n = tri.NbNodes()
        punkte = np.empty((n, 3))
        for i in range(1, n + 1):
            p = tri.Node(i)
            if not gleich:
                p = p.Transformed(trsf)
            punkte[i - 1] = (p.X(), p.Y(), p.Z())
        m = tri.NbTriangles()
        idx = np.empty((m, 3), np.int64)
        for i in range(1, m + 1):
            idx[i - 1] = tri.Triangle(i).Get()
        idx -= 1
        if flaeche.Orientation() == TopAbs_REVERSED:
            idx = idx[:, [0, 2, 1]]
        aus_t.append(punkte[idx])
        aus_k.append(np.full(m, versatz_koerper, np.int32))


def _zylinder_sammeln(form) -> np.ndarray:
    """Alle Zylinderflächen; daran erkennt man Motoren, Bohrungen und Propellerringe."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_SurfaceType
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    aus = []
    exp = TopExp_Explorer(form, TopAbs_FACE)
    while exp.More() and len(aus) < 20000:
        flaeche = TopoDS.Face(exp.Current())
        exp.Next()
        try:
            o = BRepAdaptor_Surface(flaeche, True)
            if o.GetType() != GeomAbs_SurfaceType.GeomAbs_Cylinder:
                continue
            z = o.Cylinder()
            a = z.Axis()
            p, d = a.Location(), a.Direction()
            v0, v1 = o.FirstVParameter(), o.LastVParameter()
            vm = (v0 + v1) / 2
            aus.append((p.X() + vm * d.X(), p.Y() + vm * d.Y(), p.Z() + vm * d.Z(), d.X(), d.Y(), d.Z(), z.Radius(),
                        abs(v1 - v0), abs(o.LastUParameter() - o.FirstUParameter())))
        except Exception:  # noqa: BLE001  (eine unlesbare Fläche darf das Laden nicht stoppen)
            continue
    return np.array(aus, float).reshape(-1, 9)


def lade_step(pfad: str, feinheit: float = 1.0) -> RohModell:
    """Liest die Datei direkt in diesem Prozess. ``feinheit`` < 1 ergibt ein feineres Netz."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    if not os.path.isfile(pfad):
        raise LadeFehler("Die Datei wurde nicht gefunden.")
    leser = STEPControl_Reader()
    status = leser.ReadFile(pfad)
    if status != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise LadeFehler("Die Datei ist keine lesbare STEP-Datei.")
    leser.TransferRoots()
    form = leser.OneShape()
    if form is None or form.IsNull():
        raise LadeFehler("Die STEP-Datei enthält keine Geometrie.")

    kasten = Bnd_Box()
    BRepBndLib.Add_s(form, kasten, True)
    if kasten.IsVoid():
        raise LadeFehler("Die STEP-Datei enthält keine Flächen.")
    a, b = kasten.CornerMin(), kasten.CornerMax()
    diag = float(np.linalg.norm([b.X() - a.X(), b.Y() - a.Y(), b.Z() - a.Z()]))
    BRepMesh_IncrementalMesh(form, max(diag * 1.5e-4 * feinheit, 1e-5), False, 0.17 * max(feinheit, 0.5), True)

    t_liste, k_liste, vol, schwer = [], [], [], []
    exp = TopExp_Explorer(form, TopAbs_SOLID)
    while exp.More():
        koerper = exp.Current()
        exp.Next()
        eig = GProp_GProps()
        BRepGProp.VolumeProperties_s(koerper, eig)
        s = eig.CentreOfMass()
        _dreiecke_der_flaechen(koerper, len(vol), t_liste, k_liste)
        vol.append(abs(eig.Mass()))
        schwer.append((s.X(), s.Y(), s.Z()))
    # Flächen, die zu keinem Volumenkörper gehören (reine Flächenmodelle)
    exp = TopExp_Explorer(form, TopAbs_FACE, TopAbs_SOLID)
    while exp.More():
        _dreiecke_der_flaechen(exp.Current(), -1, t_liste, k_liste)
        exp.Next()
    if not t_liste:
        raise LadeFehler("Aus der STEP-Datei ließ sich kein Netz erzeugen.")
    t = np.concatenate(t_liste)
    k = np.concatenate(k_liste)
    # entartete Dreiecke entfernen
    fl = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    ok = fl > 1e-12
    return RohModell(t[ok], k[ok], np.array(vol, float), np.array(schwer, float).reshape(-1, 3),
                     os.path.splitext(os.path.basename(pfad))[0], _zylinder_sammeln(form))


# ------------------------------------------------------------------ eigener Prozess
def arbeiter(quelle: str, ziel: str) -> int:
    """Wird als Unterprozess aufgerufen: ``--step-lesen quelle ziel``."""
    try:
        m = lade_step(quelle)
        np.savez(ziel, dreiecke=m.dreiecke, koerper=m.koerper, volumen=m.volumen, schwerpunkte=m.schwerpunkte,
                 zylinder=m.zylinder)
        return 0
    except LadeFehler as e:
        meldung = str(e)
    except Exception as e:  # noqa: BLE001
        meldung = f"Unerwarteter Fehler beim Einlesen: {e}"
    with open(ziel + ".fehler.txt", "w", encoding="utf-8") as f:
        f.write(meldung)
    return 1


def _aufruf(quelle: str, ziel: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--step-lesen", quelle, ziel]
    wurzel = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [sys.executable, os.path.join(wurzel, "run.py"), "--step-lesen", quelle, ziel]


def lade_im_prozess(pfad: str, abbruch=None) -> RohModell:
    """Liest die Datei in einem Unterprozess. ``abbruch()`` darf True liefern, um abzubrechen."""
    if not pfad.lower().endswith(ENDUNGEN):
        raise LadeFehler("Bitte eine STEP-Datei (.stp oder .step) wählen.")
    with tempfile.TemporaryDirectory(prefix="windkanal_") as ordner:
        ziel = os.path.join(ordner, "netz.npz")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        p = subprocess.Popen(_aufruf(os.path.abspath(pfad), ziel), stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
                             env={**os.environ, "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})
        while True:
            try:
                p.wait(0.15)
                break
            except subprocess.TimeoutExpired:
                if abbruch is not None and abbruch():
                    p.kill()
                    p.wait()
                    raise LadeFehler("Abgebrochen.") from None
        if os.path.isfile(ziel + ".fehler.txt"):
            with open(ziel + ".fehler.txt", encoding="utf-8") as f:
                raise LadeFehler(f.read())
        if p.returncode != 0 or not os.path.isfile(ziel):
            raise LadeFehler("Die STEP-Datei konnte nicht verarbeitet werden (Einlesen abgestürzt).")
        with np.load(ziel) as d:
            return RohModell(d["dreiecke"], d["koerper"], d["volumen"], d["schwerpunkte"],
                             os.path.splitext(os.path.basename(pfad))[0], d["zylinder"])
