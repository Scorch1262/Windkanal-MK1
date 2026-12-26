"""Große STEP-Dateien paketweise auf mehreren Prozessorkernen einlesen.

Der CAD-Kern liest eine Datei nur auf einem Kern. Deshalb wird der Text hier zerlegt:

1. Im Aufbau der Baugruppe wird jeder Körper durch eine Marke aus vier Punkten ersetzt. Der CAD-Kern liest diesen kleinen Rest und
   liefert so Lage und Einheit jedes Einbaus.
2. Die Körper wandern in Pakete, die mehrere Prozesse nebeneinander lesen und vernetzen. Sehr große Körper werden flächenweise geteilt.
3. Körper aus ebenen Facetten (umgewandelte Scans und STL-Dateien) brauchen den CAD-Kern nicht, sie werden direkt übernommen.
4. Mehrfach verbaute Teile werden nur einmal gelesen und dann an jede Stelle gesetzt.

Passt der Aufbau einer Datei nicht dazu, liefert ``lade`` None, und die Datei wird wie bisher im Ganzen gelesen.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

AB_GROESSE = 4_000_000                 # Zeichen; darunter lohnt sich das Aufteilen nicht
PAKET = 3_000_000
TEILEN_AB = 400_000                    # ab dieser Textlänge wird bei einem Körper geprüft, ob er sich zerlegen lässt
DREIECKE = 2_500_000                   # so viele darf das ganze Modell höchstens etwa haben; mehr bringt der Strömungsrechnung nichts
KOERPER = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP")
TEILE = (*KOERPER, "SHELL_BASED_SURFACE_MODEL")
TEILBAR = ("MANIFOLD_SOLID_BREP", "FACETED_BREP", "SHELL_BASED_SURFACE_MODEL")
WURZELN = ("SHAPE_DEFINITION_REPRESENTATION", "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", "SHAPE_REPRESENTATION_RELATIONSHIP",
           "NEXT_ASSEMBLY_USAGE_OCCURRENCE")
_L = 1000.0                            # Kantenlänge der Marken in Dateieinheiten


# ============================================================================= Marken
def _marke(nr: int, k: int) -> tuple[str, str]:
    """Vier Punkte, aus denen sich Nummer, Lage und Maßstab ablesen lassen. nr: erste freie Eintragsnummer (vier Stück)."""
    p = ((0, 0, 0), (_L, 0, 0), (0, k + 2, 0), (0, 0, _L))
    punkte = "".join(f"#{nr + i}=CARTESIAN_POINT('',({q[0]:.1f},{q[1]:.1f},{q[2]:.1f}));\n" for i, q in enumerate(p))
    return punkte, f"GEOMETRIC_SET('',(#{nr},#{nr + 1},#{nr + 2},#{nr + 3}))"


def _marke_lesen(form):
    """(Nummer, Matrix 3x3, Ursprung), wenn die Form eine Marke ist, sonst None. Welt = Matrix @ Datei + Ursprung"""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS, TopoDS_Iterator
    if form.ShapeType() != TopAbs_COMPOUND or form.NbChildren() != 4:
        return None
    p, it = [], TopoDS_Iterator(form)
    while it.More():
        q = it.Value()
        if q.ShapeType() != TopAbs_VERTEX:
            return None
        q = BRep_Tool.Pnt_s(TopoDS.Vertex(q))
        p.append((q.X(), q.Y(), q.Z()))
        it.Next()
    p = np.array(p)
    d = p[1:] - p[0]
    k = round(float(np.linalg.norm(d[1]) / np.linalg.norm(d[0])) * _L)
    return k - 2, np.column_stack([d[0] / _L, d[1] / k, d[2] / _L]), p[0]


def _durchgehen(form, marke, sonst):
    """Baum der Baugruppe in Reihenfolge ablaufen."""
    from OCP.TopAbs import TopAbs_COMPOUND
    from OCP.TopoDS import TopoDS_Iterator
    stapel = [form]
    while stapel:
        f = stapel.pop()
        if (m := _marke_lesen(f)) is not None:
            marke(*m)
        elif f.ShapeType() != TopAbs_COMPOUND:
            sonst(f)
        else:
            it, kinder = TopoDS_Iterator(f), []
            while it.More():
                kinder.append(it.Value())
                it.Next()
            stapel += kinder[::-1]


# ============================================================================= Arbeiter (eigener Prozess)
def _lebt(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x00100000, False, pid)             # SYNCHRONIZE
        if not h:
            return False
        lebt = k.WaitForSingleObject(ctypes.c_void_p(h), 0) == 0x102
        k.CloseHandle(ctypes.c_void_p(h))
        return lebt
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def _umbenennen(alt, neu):
    """Erst die fertige Datei bekommt ihren Namen. Virenscanner halten neue Dateien unter Windows kurz fest, deshalb mehrere Versuche."""
    for versuch in range(100):
        try:
            return os.replace(alt, neu)
        except PermissionError:
            if versuch == 99:
                raise
            time.sleep(0.02)


def _loeschen(datei):
    try:
        os.remove(datei)
    except OSError:                             # der Ordner wird am Ende ohnehin gelöscht
        pass


def _nehmen(paket: str, nummer: str) -> bool:
    """Sichert einem Arbeiter das Paket. Von mehreren gleichzeitigen Versuchen gelingt auf jedem System genau einer.

    Umbenennen taugt dafür nicht: Haben zwei Prozesse die Datei unter Windows schon geöffnet, gelingt es beiden, und dem ersten fehlt
    danach sein Paket. Der Vermerk bleibt liegen, bis der Ordner gelöscht wird, und nennt den Besitzer, falls der abstürzt.
    """
    try:
        h = os.open(paket + ".wer", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    try:
        os.write(h, nummer.encode())
    finally:
        os.close(h)
    return True


def _speichern(name, **felder):
    with open(name + ".tmp", "wb") as f:
        np.savez(f, **felder)
    _umbenennen(name + ".tmp", name)


def _form_lesen(datei):
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.STEPControl import STEPControl_Reader
    leser = STEPControl_Reader()
    if leser.ReadFile(datei) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ValueError("nicht lesbar")
    leser.TransferRoots()
    form = leser.OneShape()
    if form is None or form.IsNull():
        raise ValueError("keine Geometrie")
    return form


def _aufbau(datei, ziel):
    """Schritt 1: Lage aller Marken, dazu alles, was ohne Marke in der Datei steht."""
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder

    from .step_lader import _netz_der_form
    nr, matrix, ursprung, uebrig = [], [], [], []

    def marke(k, m, o):
        nr.append(k)
        matrix.append(m)
        ursprung.append(o)
    _durchgehen(_form_lesen(datei), marke, uebrig.append)
    felder = {}
    if uebrig:
        bau, alles = BRep_Builder(), TopoDS_Compound()
        bau.MakeCompound(alles)
        for f in uebrig:
            bau.Add(alles, f)
        felder = _netz_der_form(alles, 0.0)
    _speichern(ziel, nr=np.array(nr, np.int64), matrix=np.array(matrix).reshape(-1, 3, 3),
               ursprung=np.array(ursprung).reshape(-1, 3), **{"rest_" + k: v for k, v in felder.items()})


def _paket(datei, ziel, diag, stufe, rate):
    """Schritt 2: Körper eines Pakets vernetzen. Koordinaten in Millimetern, ohne die Lage in der Baugruppe.

    rate: Dreiecke je Textzeichen, die das Paket haben darf. Werden es mehr, wird gröber vernetzt.
    """
    from OCP.BRepTools import BRepTools

    from .step_lader import STUFEN, _dreiecke, _vernetzen, _zahl, _zylinder_sammeln
    nr, mass, formen = [], [], []

    def marke(k, m, _):
        nr.append(k)
        mass.append(float(np.linalg.norm(m[:, 0])))
        formen.append([])
    _durchgehen(_form_lesen(datei), marke, lambda f: formen[-1].append(f))
    erlaubt = max(rate * os.path.getsize(datei), 2000)
    for st in range(stufe, len(STUFEN)):
        summe = 0
        for ff in formen:
            for f in ff:
                _vernetzen(f, diag, stufe=st)
                summe += _zahl(f)
        if summe <= erlaubt or st == len(STUFEN) - 1:
            break
        for ff in formen:
            for f in ff:
                BRepTools.Clean_s(f)
    t, je, zyl, zyl_je = [], np.zeros(len(nr), np.int64), [], np.zeros(len(nr), np.int64)
    for i, ff in enumerate(formen):
        for f in ff:
            q = _dreiecke(f)
            t.append(q)
            je[i] += len(q)
            q = _zylinder_sammeln(f)
            zyl.append(q)
            zyl_je[i] += len(q)
    _speichern(ziel, nr=np.array(nr, np.int64), mass=np.array(mass), je=je, zyl_je=zyl_je,
               dreiecke=np.concatenate(t) if t else np.zeros((0, 3, 3), np.float32), zylinder=np.concatenate(zyl) if zyl else np.zeros((0, 9)))


def arbeiter(ordner: str, eltern: int, nummer: str) -> int:
    """Unterprozess: holt sich Pakete aus dem Ordner, bis keine mehr kommen."""
    os.chdir(ordner)                            # kurze Namen ohne Umlaute für den CAD-Kern
    import OCP.STEPControl  # noqa: F401  (schon laden, während die Datei noch zerlegt wird)
    mass, geprueft = None, 0.0
    while True:
        voll = os.path.exists("ende")
        da = set(os.listdir("."))
        for paket in sorted(x[:-4] for x in da if x.endswith(".stp") and x[0] in "ap" and x[:-4] + ".wer" not in da):
            if not _nehmen(paket, nummer):
                continue
            datei, aus = paket + ".stp", f"x{paket}_{nummer}"
            try:
                if paket[0] == "a":
                    _aufbau(datei, aus + ".npz")
                else:
                    if mass is None:
                        with open("mass.json") as f:
                            mass = json.load(f)
                    _paket(datei, aus + ".npz", **mass)
            except Exception as e:  # noqa: BLE001
                with open(aus + ".tmp", "w", encoding="utf-8") as f:
                    f.write(f"{type(e).__name__}: {e}")
                _umbenennen(aus + ".tmp", aus + ".fehler")
            _loeschen(datei)
            break
        else:
            if voll:
                return 0
            time.sleep(0.03)
        if time.time() - geprueft > 1:
            geprueft = time.time()
            if not _lebt(eltern):
                return 1


# ============================================================================= Hauptprogramm
def _arbeiterzahl() -> int:
    n = os.cpu_count() or 2
    n = n if n <= 4 else max(4, round(n * 0.6))
    try:
        if sys.platform == "win32":
            import ctypes

            class Speicher(ctypes.Structure):
                _fields_ = [("laenge", ctypes.c_ulong), ("last", ctypes.c_ulong)] + [(f"w{i}", ctypes.c_ulonglong) for i in range(7)]
            s = Speicher()
            s.laenge = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            gb = s.w0 / 2**30
        else:
            gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        n = min(n, max(2, int(gb / 1.8)))
    except (OSError, ValueError, AttributeError):
        n = min(n, 4)
    return min(n, 10)


class _Mannschaft:
    """Startet und überwacht die Arbeiter."""

    def __init__(self, ordner, befehl, zahl, abbruch):
        self.ordner, self.befehl, self.abbruch = ordner, befehl, abbruch
        self.gestartet, self.gesehen = 0, set()
        self.leute = [self._einer() for _ in range(zahl)]

    def _einer(self):
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.gestartet += 1
        p = subprocess.Popen(self.befehl("--step-pakete", self.ordner, str(os.getpid()), str(self.gestartet)), stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
                             env={**os.environ, "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})
        p.nummer = str(self.gestartet)
        return p

    def pfad(self, name):
        return os.path.join(self.ordner, name)

    def geben(self, name, inhalt: list[bytes]):
        with open(self.pfad(name + ".tmp"), "wb") as f:
            f.writelines(inhalt)
        _umbenennen(self.pfad(name + ".tmp"), self.pfad(name + ".stp"))

    def fertige(self):
        """Neue Ergebnisse: (Paketname, Datei oder None bei einem Fehler)."""
        aus = []

        def neu(name, datei):
            if name not in self.gesehen:
                self.gesehen.add(name)
                aus.append((name, datei))
        for x in os.listdir(self.ordner):
            if x.startswith("x") and x.endswith((".npz", ".fehler")):
                neu(x[1:].split("_")[0], self.pfad(x) if x.endswith(".npz") else None)
        for i, p in enumerate(self.leute):          # abgestürzt? Paket melden und Ersatz starten
            if p.poll() is None or not p.returncode:
                continue
            da = set(os.listdir(self.ordner))
            for x in da:
                if x.endswith(".wer") and not {f"x{x[:-4]}_{p.nummer}{e}" for e in (".npz", ".fehler")} & da:
                    with open(self.pfad(x), encoding="ascii") as f:
                        if f.read() in (p.nummer, ""):          # leer: beim Vermerken selbst abgestürzt
                            neu(x[:-4], None)
            if self.gestartet > 20 + len(self.leute):
                raise RuntimeError("Arbeiter starten nicht")
            self.leute[i] = self._einer()
        return aus

    def grund(self, name) -> str:
        """Fehlertext, den der Arbeiter zu einem Paket hinterlassen hat."""
        for x in os.listdir(self.ordner):
            if x.startswith(f"x{name}_") and x.endswith(".fehler"):
                with open(self.pfad(x), encoding="utf-8") as f:
                    return f.read()
        return "Arbeiter abgestürzt"

    def pruefen(self):
        if self.abbruch is not None and self.abbruch():
            from .step_lader import LadeFehler
            raise LadeFehler("Abgebrochen.")

    def warte(self):
        self.pruefen()
        time.sleep(0.03)

    def ende(self):
        for p in self.leute:
            if p.poll() is None:
                p.kill()
        for p in self.leute:
            p.wait()


def _bezug(s, teile):
    """Zu jedem Körper die Darstellung, in der er steht, und deren Kontext (Einheiten, Genauigkeit)."""
    from .step_text import kennung
    darstellungen = np.nonzero(np.isin(s.typ, np.array([kennung(x) for x in (
        "ADVANCED_BREP_SHAPE_REPRESENTATION", "FACETED_BREP_SHAPE_REPRESENTATION", "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
        "SHAPE_REPRESENTATION", "TESSELLATED_SHAPE_REPRESENTATION", "REPRESENTATION")], np.uint64)))[0]
    kontext, gut, gesucht = {}, {}, set(teile.tolist())
    for d in darstellungen:
        v = s.verweise(d)
        if len(v) < 2 or v[-1] < 0:
            continue
        if (c := int(v[-1])) not in gut:
            gut[c] = b"GLOBAL_UNIT_ASSIGNED_CONTEXT" in s.text(c)
        if not gut[c]:
            continue
        for e in v[:-1]:
            if int(e) in gesucht:
                kontext.setdefault(int(e), int(v[-1]))
    return kontext


def _rahmen(nr, kontext, inhalt) -> tuple[str, int]:
    """Ein Produkt mit einer Darstellung, die die genannten Einträge enthält."""
    z = ["APPLICATION_CONTEXT('')", f"PRODUCT_CONTEXT('',#{nr},'mechanical')", f"PRODUCT('p{nr}','p{nr}','',(#{nr + 1}))",
         f"PRODUCT_DEFINITION_FORMATION('','',#{nr + 2})", f"PRODUCT_DEFINITION_CONTEXT('part definition',#{nr},'design')",
         f"PRODUCT_DEFINITION('design','',#{nr + 3},#{nr + 4})", f"PRODUCT_DEFINITION_SHAPE('','',#{nr + 5})",
         f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({','.join(f'#{i}' for i in inhalt)}),#{kontext})",
         f"SHAPE_DEFINITION_REPRESENTATION(#{nr + 6},#{nr + 7})"]
    return "".join(f"#{nr + i}={q};\n" for i, q in enumerate(z)), nr + len(z)


def _pakettext(s, auftraege, kontext) -> list[bytes]:
    """auftraege: (laufende Nummer, Platz des Körpers, Flächen oder None = ganzer Körper)"""
    wurzeln, neu, nr, gruppen = [], [], s.neu, {}
    for k, e, flaechen in auftraege:
        punkte, satz = _marke(nr, k)
        neu.append(f"{punkte}#{nr + 4}={satz};\n")
        inhalt = [nr + 4]
        nr += 5
        if flaechen is None:
            wurzeln.append(np.array([e]))
            inhalt.append(int(s.nr[e]))
        else:
            wurzeln.append(flaechen)
            neu.append(f"#{nr}=OPEN_SHELL('',({','.join(f'#{i}' for i in s.nr[flaechen])}));\n#{nr + 1}=SHELL_BASED_SURFACE_MODEL('',(#{nr}));\n")
            inhalt.append(nr + 1)
            nr += 2
        gruppen.setdefault(kontext[e], []).extend(inhalt)
    for c, inhalt in gruppen.items():
        t, nr = _rahmen(nr, int(s.nr[c]), inhalt)
        neu.append(t)
    halt = s.halt[[e for _, e, f in auftraege]]
    s.halt[[e for _, e, f in auftraege]] = False
    liste = s.huelle(np.concatenate([*wurzeln, np.array(list(gruppen))]))
    s.halt[[e for _, e, f in auftraege]] = halt
    return [s.kopf, s.auszug(liste), "".join(neu).encode("latin1"), b"ENDSEC;\nEND-ISO-10303-21;\n"]


def lade(pfad: str, ordner: str, befehl, abbruch=None, melde=None, zahl=None):
    """Liefert die Felder für RohModell oder None. ``melde(Anteil, Text)`` berichtet den Fortschritt."""
    from .koerperwerte import koerperwerte, ohne_entartete
    from .step_text import StepText, kennung
    melde = melde or (lambda *_: None)
    team = _Mannschaft(ordner, befehl, zahl or _arbeiterzahl(), abbruch)
    try:
        melde(0.02, "Datei wird zerlegt")
        s = StepText.lesen(pfad)
        if s is None:
            return None
        teile = s.vom_typ(*TEILE)
        kontext = _bezug(s, teile)
        teile = np.array([e for e in teile if int(e) in kontext], np.int64)
        wurzeln = np.concatenate([s.vom_typ(*WURZELN), s.vom_typ("REPRESENTATION_RELATIONSHIP", *WURZELN, komplex=True)])
        if not len(teile) or not len(wurzeln):
            return None

        # ---- Aufbau mit Marken statt Körpern
        s.halt[teile] = True
        liste = s.huelle(wurzeln)
        platz = np.full(len(s.nr), -1, np.int64)
        platz[teile] = np.arange(len(teile))
        benutzt = platz[liste]
        neu, nr = [], s.neu
        for k in benutzt[benutzt >= 0]:
            punkte, satz = _marke(nr, int(k))
            neu.append(f"{punkte}#{s.nr[teile[k]]}={satz};\n")
            nr += 4
        if not neu:
            return None
        team.geben("a", [s.kopf, s.auszug(liste[benutzt < 0]), "".join(neu).encode("latin1"), b"ENDSEC;\nEND-ISO-10303-21;\n"])
        zeichen, kasten = s.messen(teile)
        fest = np.isin(s.typ[teile], np.array([kennung(x) for x in KOERPER], np.uint64))
        teilbar = np.isin(s.typ[teile], np.array([kennung(x) for x in TEILBAR], np.uint64))
        schalen = np.array([kennung(x) for x in ("CLOSED_SHELL", "OPEN_SHELL")], np.uint64)

        # ---- Pakete packen, Facetten gleich selbst übernehmen
        gebraucht = np.zeros(len(teile), bool)
        gebraucht[benutzt[benutzt >= 0]] = True
        direkt, auftraege = {}, []
        for k in np.nonzero(gebraucht)[0]:
            e, z = int(teile[k]), int(zeichen[k])
            if teilbar[k] and z > TEILEN_AB:
                sch = s.verweise(e)
                if len(sch) and sch.min() >= 0 and np.isin(s.typ[sch], schalen).all() and not s.komplex[sch].any():
                    flaechen = np.concatenate([s.verweise(q) for q in sch]).astype(np.int64)
                    t, uebrig = s.facetten(flaechen)
                    if len(uebrig) < 0.5 * len(flaechen):
                        direkt[int(k)] = t
                        flaechen = uebrig
                    if int(k) in direkt or z > 1.5 * PAKET:
                        if len(flaechen):
                            for q in s.paeckchen(flaechen, PAKET):
                                auftraege.append((PAKET, (int(k), e, q)))
                        continue
            auftraege.append((z, (int(k), e, None)))
            team.pruefen()
        gesamt = sum(z for z, _ in auftraege) or 1
        pakete, voll, summe = {}, [], 0
        for i, (z, a) in enumerate(auftraege):
            voll.append(a)
            summe += z
            if summe >= PAKET or i == len(auftraege) - 1:
                pakete[f"p{len(pakete):05d}"] = (summe, voll)
                voll, summe = [], 0

        # ---- Lage abwarten, daraus die Gesamtgröße und damit die Netzfeinheit bestimmen
        melde(0.08, "Aufbau der Baugruppe wird gelesen")
        while not (f := team.fertige()):
            team.warte()
        if f[0][1] is None:
            print("Der Aufbau der Baugruppe war nicht lesbar:", team.grund(f[0][0]), file=sys.stderr)
            return None
        with np.load(f[0][1]) as d:
            a = {k: d[k] for k in d.files}
        _loeschen(f[0][1])
        if not len(a["nr"]):
            return None
        ecken = kasten[a["nr"]][:, [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], [0, 1, 2]]
        welt = np.einsum("kab,knb->kna", a["matrix"], ecken) + a["ursprung"][:, None]
        welt = welt[np.isfinite(welt).all((1, 2))].reshape(-1, 3)
        if "rest_dreiecke" in a:
            welt = np.concatenate([welt, a["rest_dreiecke"].reshape(-1, 3)])
        if not len(welt) or not (umfang := float(np.linalg.norm(np.ptp(welt, axis=0)))) > 0:
            return None
        last = float(zeichen[a["nr"]].sum())                       # mehrfach verbaute Teile zählen mehrfach
        with open(team.pfad("mass.json"), "w") as f:
            json.dump({"diag": umfang, "stufe": 0 if last < 6e6 else 1 if last < 2e7 else 2,
                       "rate": DREIECKE / max(last, 1.0)}, f)

        # ---- Pakete verteilen und Ergebnisse einsammeln
        for name, (_, inhalt) in sorted(pakete.items(), key=lambda q: -q[1][0]):
            team.geben(name, _pakettext(s, inhalt, kontext))
            team.pruefen()
        netze, zylinder, verloren, erledigt, offen = {}, {}, 0, 0, len(pakete)
        koerper_ges, koerper_da = int(gebraucht.sum()), 0
        while offen:
            for name, datei in team.fertige():
                z, inhalt = pakete.pop(name)
                offen -= 1
                if datei is None:                                   # Paket halbieren, bis der fehlerhafte Körper übrig bleibt
                    if len(inhalt) == 1:
                        verloren += 1
                        continue
                    h = len(inhalt) // 2
                    for i, teil in enumerate((inhalt[:h], inhalt[h:])):
                        n = f"{name}{'ab'[i]}"
                        pakete[n] = (z / 2, teil)
                        team.geben(n, _pakettext(s, teil, kontext))
                        offen += 1
                    continue
                with np.load(datei) as d:
                    grenzen, zg = np.append(0, np.cumsum(d["je"])), np.append(0, np.cumsum(d["zyl_je"]))
                    t, zy = d["dreiecke"], d["zylinder"]
                    for i, k in enumerate(d["nr"]):
                        netze.setdefault(int(k), []).append((float(d["mass"][i]), t[grenzen[i]:grenzen[i + 1]]))
                        if zg[i + 1] > zg[i]:
                            zylinder.setdefault(int(k), []).append((float(d["mass"][i]), zy[zg[i]:zg[i + 1]]))
                _loeschen(datei)
                erledigt += z
                koerper_da += len(inhalt)
                melde(0.1 + 0.85 * min(erledigt / gesamt, 1), f"Körper {min(koerper_da, koerper_ges)} von {koerper_ges}" if koerper_ges > 1 else
                      f"Flächen werden gelesen, {100 * min(erledigt / gesamt, 1):.0f} %")
            if offen:
                team.warte()
        open(team.pfad("ende"), "w").close()

        # ---- alles an seinen Platz setzen
        melde(0.96, "Körper werden zusammengesetzt")
        t_liste, k_liste, z_liste, n = [], [], [], 0
        for k, m, o in zip(a["nr"].tolist(), a["matrix"], a["ursprung"]):
            stuecke = [(1.0, direkt[k])] if k in direkt else []
            stuecke += netze.get(k, [])
            m_ = 0
            for mass, t in stuecke:
                t_liste.append((t.reshape(-1, 3) @ (m.T / mass) + o).reshape(-1, 3, 3))
                m_ += len(t)
            for mass, z in zylinder.get(k, []):
                f = np.linalg.norm(m[:, 0]) / mass
                z_liste.append(np.column_stack([z[:, :3] @ (m.T / mass) + o, z[:, 3:6] @ (m.T / np.linalg.norm(m[:, 0])), z[:, 6] * f, z[:, 7] * f,
                                                z[:, 8]]))
            if m_:
                k_liste.append(np.full(m_, n if fest[k] else -1, np.int32))
                n += bool(fest[k])
        if not t_liste and "rest_dreiecke" not in a:
            return None
        if "rest_dreiecke" in a:
            t_liste.append(a["rest_dreiecke"])
            k_liste.append(np.where(a["rest_koerper"] >= 0, a["rest_koerper"] + n, -1).astype(np.int32))
            n += len(a["rest_volumen"])
            z_liste.append(a["rest_zylinder"])
        t, k = ohne_entartete(np.concatenate(t_liste), np.concatenate(k_liste))
        vol, schwer = koerperwerte(t, k, n)
        return {"dreiecke": t, "koerper": k, "volumen": vol, "schwerpunkte": schwer, "verloren": verloren,
                "zylinder": np.concatenate(z_liste) if z_liste else np.zeros((0, 9))}
    finally:
        team.ende()
