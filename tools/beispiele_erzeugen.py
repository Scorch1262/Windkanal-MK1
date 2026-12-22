"""Erzeugt die Beispiel-Flugzeuge als STEP-Dateien (selbst konstruiert, frei verwendbar).

Aufruf:  python tools/beispiele_erzeugen.py
"""
from __future__ import annotations

import math
import os
import re
import sys

import numpy as np

from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.GeomAPI import GeomAPI_PointsToBSpline
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Elips
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
from OCP.collections import Array1_gp_Pnt
from OCP.TopoDS import TopoDS_Compound

ZIEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "beispiele")


def naca4(code: str, n: int = 50, te: float = 0.004):
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4) + x * te / 2
    if m > 0:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
    else:
        yc = 0 * x
    return x, yc + yt, yc - yt


def profil_draht(code, sehne, x0, y0, z0, einstell=0.0, senkrecht=False, te=0.004):
    """Profilschnitt als geschlossener Draht. x nach hinten, y Spannweite, z oben."""
    x, o, u = naca4(code, te=te)
    a = math.radians(einstell)

    def punkt(xi, zi):
        dx, dz = (xi - 0.25) * sehne, zi * sehne
        xr, zr = 0.25 * sehne + dx * math.cos(a) + dz * math.sin(a), -dx * math.sin(a) + dz * math.cos(a)
        if senkrecht:
            return gp_Pnt(x0 + xr, y0 + zr, z0)
        return gp_Pnt(x0 + xr, y0, z0 + zr)

    def kurve(xs, zs):
        arr = Array1_gp_Pnt(1, len(xs))
        for i, (xi, zi) in enumerate(zip(xs, zs)):
            arr.SetValue(i + 1, punkt(xi, zi))
        return BRepBuilderAPI_MakeEdge(GeomAPI_PointsToBSpline(arr).Curve()).Edge()

    oben = kurve(x[::-1], o[::-1])
    unten = kurve(x, u)
    hinten = BRepBuilderAPI_MakeEdge(punkt(x[-1], u[-1]), punkt(x[-1], o[-1])).Edge()
    w = BRepBuilderAPI_MakeWire(oben, unten, hinten)
    return w.Wire()


def loft(draehte, glatt=False):
    ts = BRepOffsetAPI_ThruSections(True, not glatt, 1e-5)
    for d in draehte:
        ts.AddWire(d)
    ts.Build()
    return ts.Shape()


def ellipse(x, z, b, h):
    if h > b:
        ax = gp_Ax2(gp_Pnt(x, 0, z), gp_Dir(1, 0, 0), gp_Dir(0, 0, 1))
        el = gp_Elips(ax, h / 2, b / 2)
    else:
        ax = gp_Ax2(gp_Pnt(x, 0, z), gp_Dir(1, 0, 0), gp_Dir(0, 1, 0))
        el = gp_Elips(ax, b / 2, h / 2)
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(el).Edge()).Wire()


def drehen(form, achse, grad):
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), achse), math.radians(grad))
    return BRepBuilderAPI_Transform(form, t, True).Shape()


def speichern(formen, name, drehungen=()):
    verb = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(verb)
    for f in formen:
        for achse, grad in drehungen:
            f = drehen(f, achse, grad)
        b.Add(verb, f)
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.product.name", name)
    w.Transfer(verb, STEPControl_StepModelType.STEPControl_AsIs)
    os.makedirs(ZIEL, exist_ok=True)
    pfad = os.path.join(ZIEL, name + ".stp")
    if w.Write(pfad) != IFSelect_ReturnStatus.IFSelect_RetDone:
        sys.exit("Schreiben fehlgeschlagen")
    # Kopfdaten neutral halten (kein Name, kein Datum, kein Rechner)
    with open(pfad, encoding="utf-8", errors="replace") as f:
        s = f.read()
    s = re.sub(r"FILE_NAME\(.*?\);", f"FILE_NAME('{name}.stp','2026-01-01T00:00:00',('Windkanal-MK1'),(''),"
               "'Windkanal-MK1','Windkanal-MK1','');", s, flags=re.S)
    with open(pfad, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(pfad, os.path.getsize(pfad) // 1024, "kB")


def beidseitig(schnitte):
    """schnitte: Funktion(seite) -> Drahtliste von innen nach außen."""
    return loft(list(reversed(schnitte(-1)))[:-1] + schnitte(1))


def trainer():
    """Gutmütiger Schulterdecker-Trainer, 1,4 m Spannweite."""
    def fluegel(s):
        v = math.tan(math.radians(4))
        return [profil_draht("2412", 230, 300, 0, 62, 2.0),
                profil_draht("2412", 230, 300, s * 320, 62 + 320 * v, 2.0),
                profil_draht("2412", 160, 325, s * 700, 62 + 700 * v, 0.0)]

    def hlw(s):
        return [profil_draht("0009", 140, 960, 0, 18, -0.5), profil_draht("0009", 100, 985, s * 240, 18, -0.5)]

    slw = loft([profil_draht("0009", 175, 930, 0, 5, 0, True), profil_draht("0009", 95, 1000, 0, 210, 0, True)])
    rumpf = loft([ellipse(x, z, b, h) for x, z, b, h in (
        (0, 0, 30, 30), (25, 0, 62, 62), (90, 0, 90, 95), (250, 5, 104, 118), (430, 5, 104, 120), (620, 8, 78, 86),
        (850, 11, 44, 46), (1090, 14, 20, 22))], glatt=True)
    # Nase zeigt in der Datei nach +X
    speichern([beidseitig(fluegel), beidseitig(hlw), slw, rumpf], "Trainer-1400", [(gp_Dir(0, 0, 1), 180)])


def sorgenkind():
    """Absichtlich ungünstig: spitzer Flügel ohne Schränkung, kurzer Hebelarm, kleine Leitwerke, stumpfer Rumpf."""
    def fluegel(s):
        return [profil_draht("0010", 210, 230, 0, -10, 1.0, te=0.02),
                profil_draht("0010", 58, 285, s * 480, -10, 1.0, te=0.04)]

    def hlw(s):
        return [profil_draht("0008", 75, 560, 0, 0, 0.0, te=0.03), profil_draht("0008", 60, 570, s * 105, 0, 0.0, te=0.03)]

    slw = loft([profil_draht("0008", 80, 555, 0, 20, 0, True), profil_draht("0008", 55, 575, 0, 105, 0, True)])
    rumpf = loft([ellipse(x, 0, b, h) for x, b, h in ((0, 92, 92), (120, 104, 108), (400, 92, 96), (640, 62, 64))], glatt=True)
    # andere Lage in der Datei: Nase nach +Y, Oberseite nach -X
    speichern([beidseitig(fluegel), beidseitig(hlw), slw, rumpf], "Sorgenkind-960",
              [(gp_Dir(0, 0, 1), -90), (gp_Dir(0, 1, 0), -90)])


def nurfluegel():
    """Gepfeilter Nurflügler mit Schränkung und Seitenscheiben, 1,2 m."""
    def fluegel(s):
        v = math.tan(math.radians(22))
        return [profil_draht("1410", 260, 0, 0, 0, 1.5),
                profil_draht("0010", 130, 600 * v, s * 600, 12, -2.5)]

    def scheibe(s):
        return loft([profil_draht("0008", 130, 600 * math.tan(math.radians(22)) + 5, s * 600, -20, 0, True),
                     profil_draht("0008", 75, 600 * math.tan(math.radians(22)) + 60, s * 600, 120, 0, True)])
    speichern([beidseitig(fluegel), scheibe(1), scheibe(-1)], "Nurfluegler-1200")


if __name__ == "__main__":
    trainer()
    sorgenkind()
    nurfluegel()
