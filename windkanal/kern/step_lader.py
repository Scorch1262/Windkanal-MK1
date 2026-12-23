"""STEP-Dateien einlesen und in Dreiecke umwandeln (Open CASCADE).

Das Einlesen läuft in eigenen Prozessen (siehe ``lade_im_prozess``): Open CASCADE blockiert
den Python-Interpreter während des Lesens, und eine beschädigte Datei darf das Programm nicht
mitreißen. Große Dateien teilt ``step_gross`` auf mehrere Prozesse auf.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import traceback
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
    verloren: int = 0           # Körper, die der CAD-Kern nicht lesen konnte

    @property
    def anzahl_koerper(self) -> int:
        return len(self.volumen)

    @property
    def grenzen(self):
        p = self.dreiecke.reshape(-1, 3)
        return p.min(0), p.max(0)


def _flaechen(form, ohne=None):
    """Flächen der Form, auf Wunsch ohne die Flächen, die zu einem Teil der Art ``ohne`` gehören."""
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHAPE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    exp = TopExp_Explorer(form, TopAbs_FACE, TopAbs_SHAPE if ohne is None else ohne)
    while exp.More():
        yield TopoDS.Face(exp.Current())
        exp.Next()


def _zahl(form) -> int:
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    return sum(n.NbTriangles() for f in _flaechen(form) if (n := BRep_Tool.Triangulation_s(f, TopLoc_Location())) is not None)


def _dreiecke(form) -> np.ndarray:
    """Dreiecke (n, 3, 3) einer vernetzten Form in der Reihenfolge ihrer Flächen."""
    from OCP.BRep import BRep_Tool
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    netze = [(f, o, n) for f in _flaechen(form) if (n := BRep_Tool.Triangulation_s(f, o := TopLoc_Location())) is not None and n.NbTriangles()]
    zahl = sum(n.NbTriangles() for _, _, n in netze)
    if zahl > 3000:                            # der Umweg über eine STL-Datei ist viel schneller als Punkt für Punkt aus Python
        with tempfile.TemporaryDirectory(prefix="windkanal_") as ordner:
            datei = os.path.join(ordner, "n.stl")
            w = StlAPI_Writer()
            w.ASCIIMode = False
            if w.Write(form, datei) and os.path.getsize(datei) == 84 + 50 * zahl:
                roh = np.fromfile(datei, np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
                return roh["p"].astype(np.float64)
    aus = [np.zeros((0, 3, 3))]
    for flaeche, ort, tri in netze:
        trsf, gleich = ort.Transformation(), ort.IsIdentity()
        punkte = np.empty((tri.NbNodes(), 3))
        for i in range(1, len(punkte) + 1):
            p = tri.Node(i)
            if not gleich:
                p = p.Transformed(trsf)
            punkte[i - 1] = (p.X(), p.Y(), p.Z())
        idx = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], np.int64) - 1
        if flaeche.Orientation() == TopAbs_REVERSED:
            idx = idx[:, [0, 2, 1]]
        aus.append(punkte[idx])
    return np.concatenate(aus)


def _umfang(form) -> float:
    """Diagonale des umschließenden Quaders in mm, 0 ohne Flächen."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    k = Bnd_Box()
    BRepBndLib.Add_s(form, k, True)
    return 0.0 if k.IsVoid() else float(k.CornerMin().Distance(k.CornerMax()))


# Netzstufen: Abweichung und kleinste Kantenlänge im Verhältnis zur Größe des Modells, Winkel je Dreieck [rad]
STUFEN = ((1.5e-4, 1.5e-5, 0.17), (2e-4, 4e-4, 0.20), (3e-4, 6e-4, 0.25), (5e-4, 1e-3, 0.35), (8e-4, 2e-3, 0.50), (1.5e-3, 4e-3, 0.70))


def _vernetzen(form, diag, feinheit=1.0, parallel=False, stufe=0):
    """Netz erzeugen. Kleinteile im Verhältnis zum ganzen Modell (``diag``) bekommen gröbere Rundungen: eine Schraube braucht keine 36 Ecken."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IMeshTools import IMeshTools_Parameters
    abweichung, kante, winkel = STUFEN[stufe]
    p = IMeshTools_Parameters()
    p.Deflection = p.DeflectionInterior = max(diag * abweichung * feinheit, 1e-5)
    p.MinSize = max(diag * kante * feinheit, 1e-6)
    p.Angle = min(winkel * max(feinheit, 0.5) * float(np.clip(np.sqrt(0.15 * diag / max(_umfang(form), 1e-9)), 1.0, 4.0)), 0.9)
    p.AngleInterior = 2 * p.Angle
    p.InParallel = parallel
    BRepMesh_IncrementalMesh(form, p)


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
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.STEPControl import STEPControl_Reader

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

    d = _netz_der_form(form, 0.0, feinheit)
    if not len(d["dreiecke"]):
        raise LadeFehler("Aus der STEP-Datei ließ sich kein Netz erzeugen.")
    return RohModell(name=os.path.splitext(os.path.basename(pfad))[0], **d)


def _netz_der_form(form, diag, feinheit=1.0) -> dict:
    """Vernetzt eine Form und liefert die Felder für RohModell. diag: Größe des ganzen Modells, 0 = die der Form."""
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    from .koerperwerte import koerperwerte, ohne_entartete

    diag = diag or _umfang(form)
    if not diag:
        raise LadeFehler("Die STEP-Datei enthält keine Flächen.")
    t_liste, k_liste, n = [np.zeros((0, 3, 3))], [np.zeros(0, np.int32)], 0
    exp = TopExp_Explorer(form, TopAbs_SOLID)
    while exp.More():
        koerper = exp.Current()
        exp.Next()
        _vernetzen(koerper, diag, feinheit, True)
        t = _dreiecke(koerper)
        t_liste.append(t)
        k_liste.append(np.full(len(t), n, np.int32))
        n += 1
    lose = TopoDS_Compound()                         # Flächen, die zu keinem Volumenkörper gehören (reine Flächenmodelle)
    BRep_Builder().MakeCompound(lose)
    for f in _flaechen(form, TopAbs_SOLID):
        BRep_Builder().Add(lose, f)
    if lose.NbChildren():
        _vernetzen(lose, diag, feinheit, True)
        t = _dreiecke(lose)
        t_liste.append(t)
        k_liste.append(np.full(len(t), -1, np.int32))
    t, k = ohne_entartete(np.concatenate(t_liste), np.concatenate(k_liste))
    vol, schwer = koerperwerte(t, k, n)
    return {"dreiecke": t, "koerper": k, "volumen": vol, "schwerpunkte": schwer, "zylinder": _zylinder_sammeln(form)}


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


def _aufruf(*argumente) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *argumente]
    wurzel = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [sys.executable, os.path.join(wurzel, "run.py"), *argumente]


def lade_im_prozess(pfad: str, abbruch=None, melde=None) -> RohModell:
    """Liest die Datei außerhalb des Programmprozesses, große Dateien auf mehreren Kernen.

    ``abbruch()`` darf True liefern, um abzubrechen. ``melde(Anteil, Text)`` berichtet den Fortschritt.
    """
    if not pfad.lower().endswith(ENDUNGEN):
        raise LadeFehler("Bitte eine STEP-Datei (.stp oder .step) wählen.")
    if not os.path.isfile(pfad):
        raise LadeFehler("Die Datei wurde nicht gefunden.")
    melde = melde or (lambda *_: None)
    from . import step_gross, step_merken
    name = os.path.splitext(os.path.basename(pfad))[0]
    if os.path.getsize(pfad) < step_gross.AB_GROESSE:
        return _im_ganzen(pfad, name, abbruch)
    beginn = time.time()
    schluessel = step_merken.schluessel(pfad)
    if (d := step_merken.holen(schluessel)) is not None:
        return RohModell(name=name, **d)
    verloren, d = 0, None
    with tempfile.TemporaryDirectory(prefix="windkanal_", ignore_cleanup_errors=True) as ordner:
        try:
            d = step_gross.lade(pfad, ordner, _aufruf, abbruch, melde)
        except LadeFehler:
            raise
        except Exception:  # noqa: BLE001  (dann eben auf dem bisherigen, langsameren Weg)
            traceback.print_exc()
    if d is None:
        melde(0.1, "Datei wird im Ganzen gelesen, das dauert länger")
        m = _im_ganzen(pfad, name, abbruch)
    else:
        verloren = d.pop("verloren")
        m = RohModell(name=name, verloren=verloren, **d)
    if time.time() - beginn > 4 and not verloren:
        step_merken.ablegen(schluessel, m)
    return m


def _im_ganzen(pfad, name, abbruch) -> RohModell:
    with tempfile.TemporaryDirectory(prefix="windkanal_", ignore_cleanup_errors=True) as ordner:
        ziel = os.path.join(ordner, "netz.npz")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        p = subprocess.Popen(_aufruf("--step-lesen", os.path.abspath(pfad), ziel), stdin=subprocess.DEVNULL,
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
            return RohModell(d["dreiecke"], d["koerper"], d["volumen"], d["schwerpunkte"], name, d["zylinder"])
