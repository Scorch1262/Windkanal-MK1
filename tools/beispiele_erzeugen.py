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
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.GeomAPI import GeomAPI_PointsToBSpline
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Elips, gp_Vec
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


# ------------------------------------------------------------------------- Quadrocopter
def schieben(form, x, y, z):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(x, y, z))
    return BRepBuilderAPI_Transform(form, t, True).Shape()


def quader(l, b, h, x=0.0, y=0.0, z=0.0):
    """Quader mit Mittelpunkt (x, y) und Unterkante z."""
    return BRepPrimAPI_MakeBox(gp_Pnt(x - l / 2, y - b / 2, z), gp_Pnt(x + l / 2, y + b / 2, z + h)).Shape()


def zylinder(r, h, x=0.0, y=0.0, z=0.0):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def runden(form, r):
    f = BRepFilletAPI_MakeFillet(form)
    e = TopExp_Explorer(form, TopAbs_EDGE)
    gesehen = set()
    while e.More():
        k = TopoDS.Edge(e.Current())
        e.Next()
        if hash(k) not in gesehen:
            gesehen.add(hash(k))
            f.Add(r, k)
    return f.Shape()


def propeller(radius, steigung, blaetter, x, y, z, sinn, dreh=20.0):
    """Verwundene Blätter auf einer Nabe, ein eigener Körper."""
    teil = zylinder(0.075 * radius, 6.5, 0, 0, -3.2)
    for b in range(blaetter):
        schnitte = []
        for q in (0.06, 0.3, 0.55, 0.8, 0.98):
            r = q * radius
            tiefe = radius * float(np.interp(q, (0.06, 0.3, 0.55, 0.8, 0.98), (0.16, 0.25, 0.24, 0.17, 0.07)))
            winkel = math.degrees(math.atan2(steigung, 2 * math.pi * max(r, 0.2 * radius)))
            d = profil_draht("4410", tiefe, -0.35 * tiefe, r, 0.0, sinn * 0 + winkel, te=0.01)
            schnitte.append(d)
        blatt = loft(schnitte, glatt=True)
        if sinn < 0:                       # Gegenläufer ist das Spiegelbild
            t = gp_Trsf()
            t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
            blatt = BRepBuilderAPI_Transform(blatt, t, True).Shape()
        teil = BRepAlgoAPI_Fuse(teil, drehen(blatt, gp_Dir(0, 0, 1), b * 360 / blaetter)).Shape()
    return schieben(drehen(teil, gp_Dir(0, 0, 1), dreh * sinn), x, y, z)


def quadro_230():
    """5-Zoll-Quadrocopter in X-Form mit Propellern als eigenen Körpern. Nase zeigt in der Datei nach -X."""
    a = 81.3
    teile = [quader(150, 40, 3, 0, 0, 0), quader(118, 36, 2.5, 2, 0, 28)]
    for x, y in ((-55, 14), (-55, -14), (45, 14), (45, -14)):
        teile.append(zylinder(2.6, 25, x, y, 3))
    haube = runden(quader(84, 32, 24, -14, 0, 3.4), 7)
    akku = runden(quader(76, 35, 27, 8, 0, 30.5), 4)
    kamera = zylinder(9.5, 19, 0, 0, -9.5)
    kamera = schieben(drehen(kamera, gp_Dir(1, 0, 0), 90), -66, 0, 15)
    teile += [haube, akku, kamera]
    for sx in (-1, 1):
        for sy in (-1, 1):
            arm = quader(100, 15, 5, 66, 0, 0)
            platte = zylinder(15.5, 5, a * math.sqrt(2), 0, 0)
            arm = BRepAlgoAPI_Fuse(arm, platte).Shape()
            for w in range(4):
                c, s = math.cos(math.radians(45 + 90 * w)), math.sin(math.radians(45 + 90 * w))
                arm = BRepAlgoAPI_Cut(arm, zylinder(1.6, 9, a * math.sqrt(2) + 8 * c, 8 * s, -2)).Shape()
            teile.append(drehen(arm, gp_Dir(0, 0, 1), math.degrees(math.atan2(sy, sx))))
            teile.append(zylinder(14, 17, sx * a, sy * a, 5))
            teile.append(propeller(63.5, 109, 3, sx * a, sy * a, 27, sx * sy, 15 + 30 * (sx > 0)))
    speichern(teile, "Quadro-230")


def quadro_sorgenkind():
    """Absichtlich ungünstig: breite Arme unter den Propellern, klobiger Rumpf, Akku außermittig, keine Propeller im CAD."""
    a = 105.0
    teile = [quader(170, 110, 75, 0, 0, -30), quader(60, 60, 45, -70, 0, -75)]
    akku = quader(95, 60, 40, 95, 0, 45)
    teile.append(akku)
    for sx in (-1, 1):
        for sy in (-1, 1):
            arm = quader(175, 46, 22, 70, 0, 8)
            teile.append(drehen(arm, gp_Dir(0, 0, 1), math.degrees(math.atan2(sy, sx))))
            teile.append(zylinder(15, 22, sx * a, sy * a, 30))
            teile.append(zylinder(5, 110, sx * 75, sy * 45, -110))
    # Lage in der Datei: Nase nach +Y, Oberseite nach +X
    speichern(teile, "Quadro-Sorgenkind", [(gp_Dir(0, 0, 1), -90), (gp_Dir(0, 1, 0), 90)])


def propellerscheibe(r, x, y=0.0, z=0.0, dicke=3.0):
    """Platzhalter für einen Propeller: runde Scheibe quer zur Längsachse."""
    return schieben(drehen(zylinder(r, dicke, 0, 0, -dicke / 2), gp_Dir(0, 1, 0), 90), x, y, z)


def v_haelfte(grad, seite, innen, aussen, laenge, x, z, einstell=-1.0):
    """Eine Hälfte eines V-Leitwerks, um grad zur Waagrechten geneigt (+ nach oben, - nach unten). Profil quer zur eigenen Spannweite."""
    f = loft([profil_draht("0009", innen, 0, 0, 0, einstell),
              profil_draht("0009", aussen, innen - aussen - 5 * (innen != aussen), seite * laenge, 0, einstell)])
    return schieben(drehen(f, gp_Dir(1, 0, 0), seite * grad), x, 0, z)


def _v_fluegel(s):
    v = math.tan(math.radians(4))
    return [profil_draht("2412", 230, 300, 0, 62, 2.0), profil_draht("2412", 230, 300, s * 320, 62 + 320 * v, 2.0),
            profil_draht("2412", 160, 325, s * 700, 62 + 700 * v, 0.0)]


def v_leitwerk():
    """Schulterdecker mit V-Leitwerk nach oben, der Zugpropeller ist nur eine Scheibe."""
    rumpf = loft([ellipse(x, z, b, h) for x, z, b, h in (
        (0, 0, 30, 30), (25, 0, 62, 62), (90, 0, 90, 95), (250, 5, 104, 118), (430, 5, 104, 120), (620, 8, 78, 86),
        (850, 11, 44, 46), (1090, 14, 20, 22))], glatt=True)
    speichern([beidseitig(_v_fluegel), v_haelfte(37, 1, 155, 100, 290, 940, 16), v_haelfte(37, -1, 155, 100, 290, 940, 16), rumpf,
               propellerscheibe(127, -6)], "V-Leitwerk-1400", [(gp_Dir(0, 0, 1), 180)])


def doppelrumpf():
    """Zwei Leitwerksträger mit umgekehrtem V-Leitwerk, dazwischen ein Druckpropeller, der nur eine Scheibe ist."""
    y, grad = 175.0, 42.0
    hoch, lang = y * math.tan(math.radians(grad)), y / math.cos(math.radians(grad))
    gondel = loft([ellipse(x, 0, b, h) for x, b, h in ((0, 30, 30), (40, 80, 80), (150, 100, 100), (400, 100, 100), (520, 70, 70))], glatt=True)
    traeger = [schieben(drehen(zylinder(9, 795), gp_Dir(0, 1, 0), 90), 340, s * y, 40) for s in (1, -1)]
    leitwerk = [v_haelfte(-grad, s, 150, 150, lang, 985, 40 + hoch) for s in (1, -1)]
    speichern([beidseitig(_v_fluegel), gondel, *traeger, *leitwerk, propellerscheibe(115, 530)], "Doppelrumpf-1400", [(gp_Dir(0, 0, 1), 180)])


def quadro_scheiben():
    """5-Zoll-Quadrocopter, dessen Propeller nur als runde Scheiben gezeichnet sind. Nase zeigt in der Datei nach -X."""
    a = 81.3
    kamera = schieben(drehen(zylinder(9.5, 19, 0, 0, -9.5), gp_Dir(1, 0, 0), 90), -66, 0, 15)
    teile = [quader(150, 40, 3), quader(118, 36, 2.5, 2, 0, 28), runden(quader(84, 32, 24, -14, 0, 3.4), 7),
             runden(quader(76, 35, 27, 8, 0, 30.5), 4), kamera]
    for sx in (-1, 1):
        for sy in (-1, 1):
            arm = BRepAlgoAPI_Fuse(quader(100, 15, 5, 66, 0, 0), zylinder(15.5, 5, a * math.sqrt(2), 0, 0)).Shape()
            teile += [drehen(arm, gp_Dir(0, 0, 1), math.degrees(math.atan2(sy, sx))), zylinder(14, 17, sx * a, sy * a, 5),
                      zylinder(63.5, 2, sx * a, sy * a, 25)]
    speichern(teile, "Quadro-Scheiben")


if __name__ == "__main__":
    if "--quadro" in sys.argv:
        quadro_230()
        quadro_sorgenkind()
        sys.exit()
    if "--platzhalter" in sys.argv:
        v_leitwerk()
        doppelrumpf()
        quadro_scheiben()
        sys.exit()
    v_leitwerk()
    doppelrumpf()
    quadro_scheiben()
    trainer()
    sorgenkind()
    nurfluegel()
    quadro_230()
    quadro_sorgenkind()
