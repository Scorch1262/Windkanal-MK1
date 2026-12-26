"""Hauptfenster."""
from __future__ import annotations

import os
import tempfile
import time
import traceback

import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QProgressDialog, QPushButton, QScrollArea,
                               QSlider, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget,
                               QSplitter)

from .. import APP_NAME, __version__
from ..kern import aero, antrieb, anzeigenetz, bericht, bewertung, drohne, geometrie, leitwerk, oberflaeche, propeller, simulation, step_lader
from ..kern.antrieb import BEISPIEL, ZELLEN, ZOLL, motor_lesen
from ..kern.bewertung import STARTART, laenge, masse, rollstrecke, schub, tempo, z
from ..kern.bewertung_drohne import drehrichtung_text
from ..kern.erkennen import DROHNE, FLUGZEUG, erkenne
from . import theme, video
from .ansicht3d import Ansicht3D
from .bausteine import Ablage, Farblegende, Kachel, Karte, Umbruchleiste, Umschalter, Werteliste, Zeile, reihe, text
from .diagramm import fuelle_diagramme, neue_diagramme

OHNE_3D = "Ohne 3D-Simulation"
EIGEN = "eigener Anstellwinkel"
# je Flugobjekt: Kacheln (Schlüssel, Bezeichnung), Flugzustände der 3D-Simulation, Einfärbungen der Oberfläche
KACHELN = {
    FLUGZEUG: (("vmax", "Höchstgeschwindigkeit"), ("vreise", "Reisegeschwindigkeit"), ("last", "Nutzlast empfohlen"),
               ("lastmax", "Nutzlast höchstens"), ("vmin", "Mindestgeschwindigkeit"), ("steigen", "Steigen"),
               ("abheben", "Abheben ab"), ("start", "Start"), ("sp", "Schwerpunkt ab Nase"), ("gz", "Gleitzahl")),
    DROHNE: (("vmax", "Höchstgeschwindigkeit"), ("vreise", "Reisegeschwindigkeit"), ("last", "Nutzlast empfohlen"),
             ("lastmax", "Nutzlast höchstens"), ("reserve", "Schub zu Gewicht"), ("steigen", "Steigen"),
             ("start", "Start bis Schnellflug"), ("beschl", "0 auf 50 km/h"), ("schweben", "Schub im Schweben"), ("wind", "Wind höchstens")),
}
ZUSTAENDE = {FLUGZEUG: (simulation.REISE, simulation.VMAX, EIGEN), DROHNE: (simulation.VMAX, simulation.START, simulation.REISE, simulation.SCHWEBEN)}
ZUSTAND_NAMEN = {simulation.START: "Ganzer Start: Abheben bis Schnellflug"}
MOTOR, SCHUB = "motor", "schub"
FARBEN = {FLUGZEUG: (("Druck", "druck"), ("Ablösung", "abloesung"), ("Abriss-Auslastung", "reserve"), ("Modell einfarbig", "modell")),
          DROHNE: (("Druck", "druck"), ("Ablösung", "abloesung"), ("Modell einfarbig", "modell"))}


def fehlertext(e: BaseException) -> str:
    """Meldung für einen Fehler, mit dem niemand gerechnet hat. Die Stelle im Programm hilft beim Beheben."""
    if isinstance(e, (step_lader.LadeFehler, aero.RechenFehler)):
        return str(e)
    stellen = [s for s in traceback.extract_tb(e.__traceback__) if "windkanal" in s.filename.replace("\\", "/").lower()]
    ort = f"\n\nStelle: {os.path.basename(stellen[-1].filename)}, Zeile {stellen[-1].lineno} ({stellen[-1].name}), Version {__version__}" if stellen else ""
    return f"Das Programm ist auf einen unerwarteten Fehler gestoßen:\n{type(e).__name__}: {e}{ort}"


class Arbeit(QThread):
    """Führt eine Aufgabe im Hintergrund aus: aufgabe(self) -> Ergebnis."""
    fortschritt = Signal(float, str)
    zwischen = Signal(str, object)
    fertig = Signal(object)
    fehler = Signal(str)

    def __init__(self, aufgabe, parent=None):
        super().__init__(parent)
        self.aufgabe = aufgabe
        self.stopp = False

    def melde(self, a, t):
        self.fortschritt.emit(float(a), t)

    def abbruch(self) -> bool:
        return self.stopp

    def run(self):
        try:
            self.fertig.emit(self.aufgabe(self))
        except simulation.Abbruch:
            self.fehler.emit("")
        except (step_lader.LadeFehler, aero.RechenFehler) as e:
            self.fehler.emit(str(e))
        except MemoryError:
            self.fehler.emit("Der Arbeitsspeicher reicht nicht. Bitte eine gröbere Genauigkeit wählen.")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.fehler.emit(fehlertext(e))


class Hauptfenster(QMainWindow):
    def __init__(self, symbol: str = "", beispiele: str = ""):
        super().__init__()
        self.beispiele = beispiele
        self.setWindowTitle(APP_NAME)
        if symbol and os.path.isfile(symbol):
            self.setWindowIcon(QIcon(symbol))
        self.setAcceptDrops(True)
        self.einst = QSettings(APP_NAME, APP_NAME)
        self.roh = self.fz = self.erg = self.bew = self.sim = None
        self.abl = None
        self.pfad = ""
        self.arbeit = None
        self.typ = FLUGZEUG
        self.motoren_hand = []               # angeklickte Motoren, flugzeugfest ohne Verschiebung [m]
        self.prop_marken = None              # als Propeller markierte Körper, None = das Programm sucht sie selbst
        self.prop_koerper = []               # Körper, die gerade als Propeller gelten
        self.rotoren, self.versch = [], np.zeros(3)
        self.leit_marken = []                # angeklickte Leitwerke
        self.leit_netz = self.leit_auto = None   # Modell ohne Propeller und die darin automatisch gefundenen Flächen
        self._still = False
        self._gemeldet = set()
        haupt = QWidget()
        haupt.setObjectName("Hauptflaeche")
        self.setCentralWidget(haupt)
        v = QVBoxLayout(haupt)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._kopf())
        teiler = QSplitter(Qt.Orientation.Horizontal)
        teiler.addWidget(self._links())
        teiler.addWidget(self._mitte())
        teiler.addWidget(self._rechts())
        teiler.setStretchFactor(1, 1)
        teiler.setSizes([350, 835, 365])
        teiler.setCollapsible(1, False)
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(10, 10, 10, 10)
        h.addWidget(teiler)
        v.addWidget(w, 1)
        self.statusBar().addWidget(text("Bereit", "Untertitel", False), 1)
        self.status = self.statusBar().findChild(QLabel)
        frei = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1560, frei.width() - 20), min(920, frei.height() - 40))
        g = self.einst.value("fenster")
        if g is not None:
            self.restoreGeometry(g)
        self._typ_setzen(FLUGZEUG)
        self._zustand()

    # ------------------------------------------------------------------------ Aufbau
    def _kopf(self):
        k = QFrame()
        k.setObjectName("Kopf")
        h = QHBoxLayout(k)
        h.setContentsMargins(16, 9, 16, 9)
        h.setSpacing(10)
        h.addWidget(text("●", "Punkt", False))
        h.addWidget(text(APP_NAME, "Titel", False))
        h.addWidget(text(f"v{__version__}  ·  Strömungsanalyse für Flugzeuge und Quadrocopter", "Untertitel", False))
        h.addStretch(1)
        self.chip_modell = text("kein Modell", "Chip", False)
        self.chip_status = text("bereit", "Chip", False)
        h.addWidget(self.chip_modell)
        h.addWidget(self.chip_status)
        return k

    def _rollbar(self, breite):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        s.setMinimumWidth(breite)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)
        s.setWidget(w)
        return s, lay

    @staticmethod
    def _zahl(a, b, wert, stellen=0, einheit="", leer=""):
        q = QDoubleSpinBox()
        q.setRange(a, b)
        q.setDecimals(stellen)
        q.setValue(wert)
        if einheit:
            q.setSuffix(" " + einheit)
        if leer:
            q.setSpecialValueText(leer)
        q.setKeyboardTracking(False)
        return q

    def _links(self):
        s, lay = self._rollbar(346)
        # 1 Modell
        k = Karte("1 · Modell")
        self.ablage = k.dazu(Ablage())
        self.ablage.geklickt.connect(self.datei_waehlen)
        self.k_bsp = QPushButton("Beispielmodell laden ▾")
        m = QMenu(self.k_bsp)
        for n, t in (("Trainer-1400", "Trainer, 1,4 m (gutmütig)"), ("Sorgenkind-960", "Sorgenkind, 0,96 m (voller Fehler)"),
                     ("Nurfluegler-1200", "Nurflügler, 1,2 m"), ("V-Leitwerk-1400", "V-Leitwerk, 1,4 m (Propeller als Scheibe)"),
                     ("Doppelrumpf-1400", "Doppelrumpf mit V-Leitwerk nach unten, 1,4 m"),
                     ("Quadro-230", "Quadrocopter, 5 Zoll (schnell)"), ("Quadro-Scheiben", "Quadrocopter, Propeller als Scheiben"),
                     ("Quadro-Sorgenkind", "Quadrocopter-Sorgenkind (voller Fehler)")):
            pf = os.path.join(self.beispiele, n + ".stp")
            if os.path.isfile(pf):
                m.addAction(t, lambda x=pf: self.lade(x, merken=False))
        self.k_bsp.setMenu(m)
        k.dazu(self.k_bsp)
        self.typ_wahl = k.dazu(Umschalter((
            (FLUGZEUG, "Flugzeug", "Tragflächenflugzeug, auch Nurflügler und Ente"),
            (DROHNE, "Quadrocopter", "Drohne mit vier Propellern"))))
        self.typ_wahl.setze(FLUGZEUG)
        self.typ_wahl.geaendert.connect(self._typ_gewaehlt)
        self.info = k.dazu(Werteliste([("b", "Spannweite"), ("l", "Länge"), ("h", "Höhe"), ("n", "Körper")]))
        self.massstab = self._zahl(0.001, 1000, 1.0, 3)
        self.massstab.setToolTip("Faktor auf die Maße der Datei, z. B. 0,1 für ein 1:10-Modell eines großen Flugzeugs")
        self.massstab.valueChanged.connect(self._lage_neu)
        k.dazu(reihe(text("Maßstabsfaktor", umbruch=False), None, self.massstab))
        lay.addWidget(k)
        # 2 Lage
        k = Karte("2 · Vorne und unten festlegen")
        k.dazu(text("Die Vorderseite muss zum Pfeil VORNE zeigen, die Unterseite zum Pfeil UNTEN."))
        g = QGridLayout()
        g.setSpacing(6)
        self.k_vorne = QPushButton("Vorne anklicken")
        self.k_unten = QPushButton("Unten anklicken")
        for i, (q, t) in enumerate(((self.k_vorne, "Danach im 3D-Bild auf die Nase des Modells klicken"),
                                    (self.k_unten, "Danach im 3D-Bild auf die Unterseite klicken"))):
            q.setCheckable(True)
            q.setToolTip(t)
            g.addWidget(q, 0, i)
        self.k_vorne.toggled.connect(lambda an: self._waehlen("vorne", an))
        self.k_unten.toggled.connect(lambda an: self._waehlen("unten", an))
        self.vorne, self.unten = QComboBox(), QComboBox()
        for q in (self.vorne, self.unten):
            q.addItems(list(geometrie.ACHSEN))
        self.vorne.currentTextChanged.connect(lambda _: self._achse_geaendert("vorne"))
        self.unten.currentTextChanged.connect(lambda _: self._achse_geaendert("unten"))
        g.addLayout(reihe(text("Vorne", umbruch=False), (self.vorne, 1)), 1, 0)
        g.addLayout(reihe(text("Unten", umbruch=False), (self.unten, 1)), 1, 1)
        k.dazu(g)
        self.vorschlag = k.dazu(text("", "Hinweis"))
        self.vorschlag.hide()
        lay.addWidget(k)
        # Propeller, beim Quadrocopter auch Motoren
        k = Karte("Propeller")
        self.t_motoren = k.dazu(text(""))
        self.k_prop = QPushButton("Propeller oder Scheibe anklicken")
        self.k_prop.setCheckable(True)
        self.k_prop.setToolTip("Danach im 3D-Bild auf den Propeller klicken. Eine einfache Scheibe als Platzhalter genügt.\n"
                               "Markierte Teile erzeugen keinen Widerstand und gelten als Antrieb. Ein Klick auf einen\n"
                               "markierten Propeller hebt die Markierung wieder auf.")
        self.k_prop.toggled.connect(lambda an: self._waehlen("propeller", an))
        k.dazu(self.k_prop)
        self.drehen = QComboBox()
        self.drehen.setToolTip("Zwei Propeller drehen im Uhrzeigersinn, zwei dagegen (von oben gesehen).\n"
                               "Üblich ist vorne rechts gegen den Uhrzeigersinn. „automatisch“ richtet sich nach den Blättern im CAD.")
        for t, w in (("automatisch", None), ("Motor vorne rechts: gegen Uhrzeiger", 1), ("Motor vorne rechts: im Uhrzeiger", -1)):
            self.drehen.addItem(t, w)
        self.drehen.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.drehen.currentIndexChanged.connect(self._lage_neu)
        self.drehen_w = QWidget()
        self.drehen_w.setLayout(reihe(text("Drehrichtung", umbruch=False), (self.drehen, 1)))
        k.dazu(self.drehen_w)
        self.k_motoren = QPushButton("Motoren anklicken")
        self.k_motoren.setCheckable(True)
        self.k_motoren.setToolTip("Danach im 3D-Bild nacheinander auf alle vier Motoren klicken")
        self.k_motoren.toggled.connect(lambda an: self._waehlen("motoren", an))
        k.dazu(self.k_motoren)
        lay.addWidget(k)
        # Leitwerk, nur beim Flugzeug
        k = self.karte_leit = Karte("Leitwerk")
        self.t_leit = k.dazu(text(""))
        self.leit_art = QComboBox()
        for a in leitwerk.NAMEN:
            self.leit_art.addItem(leitwerk.NAMEN[a], a)
        self.leit_art.setToolTip("Was die angeklickte Fläche ist. „automatisch“ richtet sich nach ihrer Neigung.\n"
                                 "„kein Leitwerk“ nimmt ein Teil heraus, das fälschlich erkannt wurde.")
        k.dazu(reihe(text("Art", umbruch=False), (self.leit_art, 1)))
        self.k_leit = QPushButton("Leitwerk anklicken")
        self.k_leit.setCheckable(True)
        self.k_leit.setToolTip("Danach im 3D-Bild mitten auf das Leitwerk klicken. Eine Hälfte genügt, die andere kommt von selbst dazu.\n"
                               "Ein Klick auf ein markiertes Leitwerk hebt die Markierung wieder auf.")
        self.k_leit.toggled.connect(lambda an: self._waehlen("leitwerk", an))
        k.dazu(self.k_leit)
        self.k_leit_weg = QPushButton("Markierungen löschen")
        self.k_leit_weg.clicked.connect(self._leitwerk_loeschen)
        self.k_leit_weg.hide()
        k.dazu(self.k_leit_weg)
        lay.addWidget(k)
        # 3 Gewicht und Antrieb
        k = Karte("3 · Gewicht und Antrieb")
        self.gewicht = self._zahl(0, 1_000_000, 0, 0, leer="eingeben")
        self.gewicht.setToolTip("Flugfertig mit Akku und Motor, ohne Nutzlast")
        self.gewicht.valueChanged.connect(self._eingabe)
        self.einheit = QComboBox()
        self.einheit.addItems(["g", "kg"])
        self.einheit.currentTextChanged.connect(self._einheit)
        self.schub = self._zahl(0, 100_000, 0, 3, "kg", "unbekannt")
        self.schub.setToolTip("Standschub des Antriebs in Kilogramm, wie ihn der Motorhersteller angibt")
        self.schub.valueChanged.connect(self._eingabe)
        self.schub_art = QComboBox()
        self.schub_art.addItems(["gesamt", "je Motor"])
        self.schub_art.currentTextChanged.connect(self._eingabe)
        self.motor = QLineEdit()
        self.motor.setPlaceholderText(BEISPIEL)
        self.motor.setClearButtonEnabled(True)
        self.motor.setToolTip("Baugröße und kV-Wert, wie sie auf dem Motor stehen. Den Schub berechnet das Programm\n"
                              "aus Motor, Akku und Propeller. Eine Zellenzahl darf dabeistehen, z. B. 2205 2300kV 4S.")
        self.motor.textChanged.connect(self._eingabe)
        self.akku = QComboBox()
        self.akku.setToolTip("Zellenzahl des LiPo-Akkus. „Akku?“ nimmt die größte übliche Zellenzahl an, die Motor und Propeller vertragen.")
        self.akku.addItem("Akku?", 0)
        for n in ZELLEN:
            self.akku.addItem(f"{n}S", n)
        self.akku.currentIndexChanged.connect(self._eingabe)
        for q in (self.einheit, self.schub_art, self.akku):
            q.setFixedWidth(92)
        self.antrieb_art = Umschalter(((MOTOR, "Motorbezeichnung", "Schub aus Motor, Akku und Propeller berechnen lassen"),
                                       (SCHUB, "Schub in kg", "Den Standschub selbst eingeben")))
        self.antrieb_art.setze(MOTOR)
        self.antrieb_art.geaendert.connect(self._antrieb_gewaehlt)
        g = QGridLayout()
        g.setSpacing(8)
        g.setColumnStretch(1, 1)
        g.addWidget(self.antrieb_art, 1, 0, 1, 3)
        self.antrieb_zeilen = {MOTOR: [], SCHUB: []}
        for i, art, n, q, w in ((0, None, "Gewicht", self.gewicht, self.einheit), (2, MOTOR, "Motor", self.motor, self.akku),
                                (3, SCHUB, "Schub", self.schub, self.schub_art)):
            t = text(n, umbruch=False)
            for j, x in enumerate((t, q, w)):
                g.addWidget(x, i, j)
            if art:
                self.antrieb_zeilen[art] += [t, q, w]
        k.dazu(g)
        self.t_schub = k.dazu(text(""))
        lay.addWidget(k)
        # Weitere Angaben
        k = Karte("Weitere Angaben (freiwillig)", klappbar=True, offen=False)
        self.prop_d = self._zahl(0, 400, 0, 1, "Zoll", "unbekannt")
        self.prop_p = self._zahl(0, 400, 0, 1, "Zoll", "unbekannt")
        self.prop_d.setToolTip("Durchmesser, die erste Zahl der Propellerbezeichnung, z. B. 10 bei 10 × 6")
        self.prop_p.setToolTip("Steigung, die zweite Zahl der Propellerbezeichnung, z. B. 6 bei 10 × 6")
        self.blaetter = self._zahl(0, 8, 0, 0, "", "unbekannt")
        self.blaetter.setToolTip("Zahl der Blätter je Propeller")
        self.fahrwerk = QComboBox()
        self.fahrwerk.setToolTip("Ohne Fahrwerk kann das Modell nicht rollen und muss geworfen oder katapultiert werden.\n"
                                 "„aus dem CAD“ sucht im Modell nach Rädern.")
        for t, w in (("aus dem CAD", None), ("vorhanden", True), ("nicht vorhanden", False)):
            self.fahrwerk.addItem(t, w)
        self.motorzahl = self._zahl(1, 12, 1, 0)
        self.neig_max = self._zahl(0, 85, 0, 0, "°", "unbegrenzt")
        self.neig_max.setToolTip("Größte Neigung, die der Flugregler zulässt. Viele Kameradrohnen begrenzen auf 25 bis 35°.")
        self.v_vor = self._zahl(0, 2000, 0, 0, "km/h", "selbst bestimmen")
        self.sp_vor = self._zahl(0, 100000, 0, 0, "mm", "empfohlen")
        self.sp_vor.setToolTip("Schwerpunkt, gemessen von der Nasenspitze nach hinten")
        self.sp_q = self._zahl(-100001, 100000, -100001, 0, "mm", "aus dem CAD")
        self.sp_q.setToolTip("Schwerpunkt vor (negativ) oder hinter (positiv) der Mitte der vier Motoren, 0 = genau mittig")
        self.hoehe = self._zahl(0, 9000, 0, 0, "m")
        self.temp = self._zahl(-40, 50, 15, 0, "°C")
        self.zeilen = {}
        for n, t, q in (("prop_d", "Propeller Durchmesser", self.prop_d), ("prop_p", "Propeller Steigung", self.prop_p),
                        ("blaetter", "Propeller Blattzahl", self.blaetter), ("fahrwerk", "Fahrwerk", self.fahrwerk),
                        ("motorzahl", "Anzahl Motoren", self.motorzahl), ("neig_max", "Größte Neigung", self.neig_max),
                        ("v_vor", "Reisegeschwindigkeit", self.v_vor), ("sp_vor", "Schwerpunkt ab Nase", self.sp_vor),
                        ("sp_q", "Schwerpunkt hinter Mitte", self.sp_q), ("hoehe", "Höhe über Meer", self.hoehe),
                        ("temp", "Temperatur", self.temp)):
            q.setFixedWidth(142)
            w = QWidget()
            w.setLayout(reihe(text(t, umbruch=False), None, q))
            k.dazu(w)
            self.zeilen[n] = w
            (q.currentIndexChanged if n == "fahrwerk" else q.valueChanged).connect(self._lage_neu if n == "prop_d" else self._eingabe)
        lay.addWidget(k)
        # 4 Analyse
        k = Karte("4 · Strömungsanalyse")
        self.genau = QComboBox()
        for n, c in simulation.QUALITAET.items():
            self.genau.addItem(f"{n} ({z(c / 1e6, 0)} Mio. Zellen)", n)
        self.genau.addItem(OHNE_3D, OHNE_3D)
        self.genau.setToolTip("Mehr Zellen zeigen feinere Wirbel, brauchen aber mehr Zeit und Arbeitsspeicher\n"
                              "(rund 0,2 GB je Million Zellen)")
        i = self.genau.findData(self.einst.value("genau", "Normal"))
        self.genau.setCurrentIndex(max(i, 0))
        k.dazu(reihe(text("Genauigkeit", umbruch=False), (self.genau, 1)))
        self.zustand = QComboBox()
        self.zustand.setToolTip("Flugzustand, den die 3D-Simulation zeigt. Die Kennwerte gelten immer für alle Zustände.")
        self.zustand.currentIndexChanged.connect(self._zustand_gewaehlt)
        k.dazu(reihe(text("Flugzustand", umbruch=False), (self.zustand, 1)))
        self.winkel = self._zahl(-10, 25, 12, 1, "°")
        self.winkel.setToolTip("Hohe Werte zeigen den Strömungsabriss")
        self.winkel_w = QWidget()
        self.winkel_w.setLayout(reihe(text("Anstellwinkel", umbruch=False), (self.winkel, 1)))
        k.dazu(self.winkel_w)
        self.k_start = QPushButton("ANALYSE STARTEN")
        self.k_start.setObjectName("Primaer")
        self.k_start.clicked.connect(self.analyse)
        k.dazu(self.k_start)
        self.balken = k.dazu(QProgressBar())
        self.balken.setRange(0, 1000)
        self.lauf = k.dazu(text(""))
        self.k_stopp = QPushButton("Abbrechen")
        self.k_stopp.setObjectName("Gefahr")
        self.k_stopp.clicked.connect(self._abbrechen)
        k.dazu(self.k_stopp)
        for q in (self.balken, self.lauf, self.k_stopp):
            q.hide()
        lay.addWidget(k)
        lay.addStretch(1)
        return s

    def _mitte(self):
        self.reiter = QTabWidget()
        self.reiter.setDocumentMode(True)
        self.reiter.tabBar().setDrawBase(False)
        self.reiter.tabBar().setExpanding(False)
        # 3D
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        self.art = QComboBox()
        self.art.setFixedWidth(142)
        self.art.currentIndexChanged.connect(self._art_geaendert)
        self.schalter = {}
        self.art.setToolTip("Einfärbung der Oberfläche")
        leiste = [self.art]
        for n, t, tip in (("oberfluss", "Oberfläche", "Luftstrom direkt auf der Oberfläche des Modells"),
                          ("kraefte", "Kräfte", "Auftrieb, Gewicht, Schub und Widerstand als Pfeile (Länge nicht maßstäblich)"),
                          ("partikel", "Partikel", "Rauchteilchen, die mit der Strömung treiben"),
                          ("linien", "Linien", "Stromlinien: Wege der Luft um das Modell"),
                          ("wirbel", "Wirbel", "Wirbelkerne, z. B. Randwirbel an den Flügelspitzen"),
                          ("schnitt", "Schnitt", "Geschwindigkeit in einer verschiebbaren Ebene")):
            q = QToolButton()
            q.setText(t)
            q.setToolTip(tip)
            q.setCheckable(True)
            q.setChecked(n in ("partikel", "oberfluss"))
            q.toggled.connect(lambda an, k=n: self._schalter(k, an))
            self.schalter[n] = q
            leiste.append(q)
        blick = QToolButton()
        blick.setText("Blick ▾")
        m = QMenu(blick)
        for n, d in (("Schräg von vorn", "iso"), ("Schräg von hinten", "heck"), ("Vorne", "vorn"), ("Hinten", "hinten"),
                     ("Links", "links"), ("Rechts", "rechts"), ("Oben", "oben"), ("Unten", "unten")):
            m.addAction(n, lambda x=d: self.ansicht.blick(x))
        blick.setMenu(m)
        blick.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        leiste.append(blick)
        bild = QToolButton()
        bild.setText("Bild …")
        bild.setToolTip("3D-Ansicht als PNG speichern")
        bild.clicked.connect(self._bild)
        self.k_video = QToolButton()
        self.k_video.setText("Video …")
        self.k_video.setToolTip("Animation als MP4 oder MOV speichern")
        self.k_video.clicked.connect(self._video)
        ecke = QWidget()
        ecke.setLayout(reihe(bild, self.k_video, abstand=5))
        self.reiter.setCornerWidget(ecke, Qt.Corner.TopRightCorner)
        leiste_w = QWidget()
        leiste_w.setLayout(Umbruchleiste(*leiste))
        v.addWidget(leiste_w)
        # Schnittebene
        self.schnitt_w = QWidget()
        h = QHBoxLayout(self.schnitt_w)
        h.setContentsMargins(0, 0, 0, 0)
        self.schnitt_art = QComboBox()
        for n, d in (("längs", "laengs"), ("quer", "quer"), ("waagrecht", "hoch")):
            self.schnitt_art.addItem(n, d)
        self.schnitt_art.currentIndexChanged.connect(self._schnitt)
        self.schnitt_sl = QSlider(Qt.Orientation.Horizontal)
        self.schnitt_sl.setRange(0, 1000)
        self.schnitt_sl.setValue(310)
        self.schnitt_sl.valueChanged.connect(self._schnitt)
        self.schnitt_t = text("", umbruch=False)
        self.schnitt_t.setMinimumWidth(150)
        h.addWidget(text("Schnittebene", umbruch=False))
        h.addWidget(self.schnitt_art)
        h.addWidget(self.schnitt_sl, 1)
        h.addWidget(self.schnitt_t)
        self.schnitt_w.hide()
        v.addWidget(self.schnitt_w)
        self.ansicht = Ansicht3D()
        self.ansicht.gewaehlt.connect(self._gewaehlt)
        v.addWidget(self.ansicht, 1)
        # Abspielleiste
        self.k_spiel = QToolButton()
        self.k_spiel.setText("❚❚")
        self.k_spiel.setFixedWidth(42)
        self.k_spiel.clicked.connect(self._spiel)
        self.sl_tempo = QSlider(Qt.Orientation.Horizontal)
        self.sl_tempo.setRange(3, 120)
        self.sl_tempo.setValue(35)
        self.sl_tempo.setFixedWidth(90)
        self.sl_tempo.valueChanged.connect(self._tempo)
        self.t_tempo = text("", umbruch=False)
        self.t_tempo.setMinimumWidth(95)
        self.leg_tempo, self.leg_ober = Farblegende(), Farblegende()
        links = QVBoxLayout()
        links.addLayout(reihe(self.k_spiel, text("Tempo", umbruch=False), self.sl_tempo, self.t_tempo, abstand=8))
        unten = reihe(abstand=16)
        unten.addLayout(links)
        unten.addWidget(self.leg_ober, 1)
        unten.addWidget(self.leg_tempo, 1)
        v.addLayout(unten)
        self.reiter.addTab(w, "3D-Strömung")
        # Diagramme
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 8, 0, 0)
        g.setSpacing(10)
        self.dia_gitter = g
        self.dia = {}
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setWidget(w)
        self.reiter.addTab(s, "Diagramme")
        # Kennwerte
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        self.tab = QTableWidget(0, 3)
        self.tab.setHorizontalHeaderLabels(["Gruppe", "Kennwert", "Wert"])
        self.tab.verticalHeader().hide()
        self.tab.setAlternatingRowColors(True)
        self.tab.setShowGrid(False)
        self.tab.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tab.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        kopf = self.tab.horizontalHeader()
        kopf.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for i in (0, 1):
            kopf.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        kopf.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        v.addWidget(self.tab, 1)
        self.t_grenzen = text(bericht.GRENZEN)
        v.addWidget(self.t_grenzen)
        self.reiter.addTab(w, "Kennwerte")
        return self.reiter

    def _rechts(self):
        s, lay = self._rollbar(334)
        k = Karte("Ergebnis")
        self.urteil = k.dazu(text("Noch keine Analyse", "Urteil"))
        self.kurz = k.dazu(text("Modell laden, vorne und unten festlegen, Gewicht und Motor eingeben und die Analyse starten."))
        g = QGridLayout()
        g.setSpacing(7)
        self.kach = {}
        self.kach_alle = [Kachel("") for _ in range(10)]
        for i, q in enumerate(self.kach_alle):
            g.addWidget(q, i // 2, i % 2)
        k.dazu(g)
        self.k_pdf, self.k_csv = QPushButton("Bericht (PDF)"), QPushButton("Werte (CSV)")
        self.k_pdf.clicked.connect(self._pdf)
        self.k_csv.clicked.connect(self._csv)
        k.dazu(reihe((self.k_pdf, 1), (self.k_csv, 1)))
        lay.addWidget(k)
        self.karte_schwach = Karte("Aerodynamische Schwachstellen")
        self.karte_pruef = Karte("Prüfpunkte")
        for k in (self.karte_schwach, self.karte_pruef):
            k.lay.setSpacing(2)
            lay.addWidget(k)
        lay.addStretch(1)
        self._listen_leeren()
        return s

    # ----------------------------------------------------------------------- Zustand
    def _zustand(self):
        laeuft = self.arbeit is not None
        da = self.roh is not None
        for q in (self.k_vorne, self.k_unten, self.vorne, self.unten, self.massstab, self.k_motoren, self.k_prop, self.drehen,
                  self.leit_art, self.k_leit, self.k_leit_weg, self.ablage, self.k_bsp, self.typ_wahl):
            q.setEnabled(not laeuft and (da or q in (self.ablage, self.k_bsp, self.typ_wahl)))
        self.k_start.setEnabled(da and not laeuft and self.gewicht.value() > 0)
        self.k_start.setToolTip("" if da and self.gewicht.value() > 0 else
                                "Erst eine STEP-Datei laden" if not da else "Erst das Gewicht eingeben")
        for q in (self.balken, self.lauf, self.k_stopp):
            q.setVisible(laeuft)
        for q in (self.k_pdf, self.k_csv):
            q.setEnabled(self.bew is not None and not laeuft)
        self.k_video.setEnabled(self.sim is not None and not laeuft)

    def _chip(self, q, t, stil):
        q.setText(t)
        q.setObjectName(stil)
        q.style().unpolish(q)
        q.style().polish(q)

    def _einheit(self, e):
        w = self.gewicht.value()
        self.gewicht.blockSignals(True)
        self.gewicht.setDecimals(3 if e == "kg" else 0)
        self.gewicht.setValue(w / 1000 if e == "kg" else w * 1000)
        self.gewicht.blockSignals(False)
        self._eingabe()

    # ------------------------------------------------------------------- Flugobjekt-Typ
    def _typ_gewaehlt(self, typ):
        if typ == self.typ:
            return
        self._typ_setzen(typ)
        self.vorschlag.hide()
        self.prop_marken = None
        self.motoren_hand, self.leit_marken = [], []
        self._lage_neu()
        self._ergebnis_weg()

    def _typ_setzen(self, typ):
        """Stellt Eingaben, Kacheln, Diagramme und Auswahllisten auf Flugzeug oder Quadrocopter um."""
        self.typ = typ
        dr = typ == DROHNE
        self.typ_wahl.setze(typ)
        self.kach = {}
        for q, (k, t) in zip(self.kach_alle, KACHELN[typ]):
            q.titel.setText(t)
            q.setze("–")
            self.kach[k] = q
        self.info.namen["b"].setText("Breite" if dr else "Spannweite")
        self.k_motoren.setVisible(dr)
        self.karte_leit.setVisible(not dr)
        self.drehen_w.setVisible(dr)
        for n, w in self.zeilen.items():
            w.setVisible(n not in (("motorzahl", "sp_vor", "fahrwerk") if dr else ("neig_max", "sp_q")))
        for q, werte in ((self.zustand, [(ZUSTAND_NAMEN.get(x, x), x) for x in ZUSTAENDE[typ]]), (self.art, FARBEN[typ])):
            q.blockSignals(True)
            q.clear()
            for t, d in werte:
                q.addItem(t[0].upper() + t[1:], d)
            q.blockSignals(False)
        self._zustand_gewaehlt()
        while self.dia_gitter.count():
            w = self.dia_gitter.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        self.dia = neue_diagramme(typ)
        for i, d in enumerate(self.dia.values()):
            k = Karte()
            k.dazu(d)
            self.dia_gitter.addWidget(k, i // 2, i % 2)
        self.t_grenzen.setText(bericht.GRENZEN_DROHNE if dr else bericht.GRENZEN)
        self._antrieb_gewaehlt()

    def _antrieb_gewaehlt(self, *_):
        art = self.antrieb_art.wert()
        for a, teile in self.antrieb_zeilen.items():
            for q in teile:
                q.setVisible(a == art and (q is not self.schub_art or self.typ == DROHNE))
        self._eingabe()

    def _zustand_gewaehlt(self, *_):
        self.winkel_w.setVisible(self.zustand.currentData() == EIGEN)

    def _schub_n(self):
        """Eingegebener Standschub aller Motoren zusammen [N] oder None."""
        if self.antrieb_art.wert() == MOTOR:
            return None
        n = self.schub.value() * aero.G
        return (n * 4 if self.typ == DROHNE and self.schub_art.currentText() == "je Motor" else n) or None

    def _motor(self):
        """Eingegebener Motor oder None. Löst ValueError aus, wenn die Bezeichnung nicht zu lesen ist."""
        if self.antrieb_art.wert() != MOTOR or not self.motor.text().strip():
            return None
        return motor_lesen(self.motor.text(), self.akku.currentData())

    def _motor_hinweis(self):
        """Rechnet den Schub des eingegebenen Motors sofort vor."""
        try:
            m = self._motor()
        except ValueError as e:
            return str(e), True
        if m is None:
            return "Schub unbekannt? Motorbezeichnung genügt. Ohne Angabe nimmt das Programm einen üblichen Schub an.", False
        v = self.vorgaben()
        dr = self.typ == DROHNE
        if self.roh is None or dr and not self.rotoren:
            return f"Gelesen: Stator {z(m.stator_d, 0)} × {z(m.stator_h, 1 if m.stator_h % 1 else 0)} mm, {z(m.kv, 0)} U/min je Volt.", False
        if dr:
            d, st, sa, bl, ba = drohne.propellerdaten(self.rotoren, v)
            m = antrieb.zellen_waehlen(m, d, st, bl, v.dichte)
            g, n, ang = antrieb.vollgas(m, v.dichte, d, st, bl), 4, "angenommen" in (sa, ba) or not v.durchmesser and "CAD" not in sa
        else:
            e = aero.antrieb_vorschau(v, float(self.ansicht.hi[1] - self.ansicht.lo[1]), self.rotoren)
            m, g, (d, st), bl, n, ang = e.motor, e.vollgas, e.propeller, e.blaetter, max(v.antriebe, 1), e.propeller_angenommen
        ges = n * g.schub
        t = f"<b style='color:{theme.TEXT}'>{schub(ges)} Schub</b>" + (f" ({n} × {schub(g.schub)})" if n > 1 else "")
        t += f", {z(g.strom, 0)} A{' je Motor' if n > 1 else ''} an {m.zellen}S" + (" (angenommen)" if m.zellen_angenommen else "")
        t += f". Propeller {z(d / ZOLL, 1)} × {z(st / ZOLL, 1)} Zoll, {bl} Blätter" + (" (angenommen)" if ang else "") + "."
        if v.masse > 0:
            t += f" Schub zu Gewicht {z(ges / aero.G / v.masse, 1)} : 1."
        if g.auslastung > 1.3:
            return t + " Der Motor ist damit überlastet.", True
        return t, False

    def _schub_hinweis(self):
        if self.antrieb_art.wert() == MOTOR:
            t, warnung = self._motor_hinweis()
            self.t_schub.setText(t)
            self.t_schub.setStyleSheet(f"color: {theme.AMBER};" if warnung else "")
            return
        self.t_schub.setStyleSheet("")
        m = self.gewicht.value() * (0.001 if self.einheit.currentText() == "g" else 1)
        n = self._schub_n()
        an = drohne.SCHUB_ANNAHME if self.typ == DROHNE else aero.SCHUB_ANNAHME
        if n and m:
            t = f"Schub zu Gewicht: {z(n / aero.G / m, 1)} : 1"
            t += f" ({schub(n)} zusammen)" if self.typ == DROHNE and self.schub_art.currentText() == "je Motor" else ""
        elif n:
            t = "Gewicht flugfertig mit Akku, ohne Nutzlast."
        else:
            t = f"Ohne Schubangabe rechnet das Programm mit dem {'Doppelten' if an == 2 else 'halben'} {'des Gewichts' if an == 2 else 'Gewicht'} als Schub."
        self.t_schub.setText(t)

    def _eingabe(self, *_):
        self._schub_hinweis()
        if self.bew is not None and self.arbeit is None:
            self._chip(self.chip_status, "Eingaben geändert", "ChipArbeit")
            self.status.setText("Die Eingaben passen nicht mehr zum Ergebnis. Analyse neu starten.")
        self._zustand()

    def _starte(self, aufgabe, fertig, text_):
        self.arbeit = Arbeit(aufgabe, self)
        self.arbeit.fortschritt.connect(self._fortschritt)
        self.arbeit.zwischen.connect(self._zwischen)
        self.arbeit.fertig.connect(fertig)
        self.arbeit.fehler.connect(self._fehler)
        self.arbeit.finished.connect(self._ende)
        self._fortschritt(0.0, text_)
        self._chip(self.chip_status, "rechnet", "ChipArbeit")
        self._zustand()
        self.arbeit.start()

    def _ende(self):
        self.arbeit = None
        if self.chip_status.text() == "rechnet":
            self._chip(self.chip_status, "Ergebnis" if self.bew else "bereit", "ChipAktiv" if self.bew else "Chip")
        self._zustand()

    def _fortschritt(self, a, t):
        self.balken.setValue(int(a * 1000))
        self.lauf.setText(t)
        self.status.setText(t)

    def unerwartet(self, e):
        """Fehler außerhalb der Hintergrundarbeit, z. B. nach einem Klick. Jede Stelle meldet sich nur einmal."""
        t = fehlertext(e)
        if t not in self._gemeldet:
            self._gemeldet.add(t)
            QMessageBox.warning(self, APP_NAME, t)

    def _fehler(self, t):
        self.status.setText(t.split("\n")[0] or "Abgebrochen")
        self._chip(self.chip_status, "Fehler" if t else "abgebrochen", "ChipFehler" if t else "Chip")
        if self.sim is None:
            self.ansicht.feld_loeschen()
            self.ansicht.zeichne()
        if t:
            QMessageBox.warning(self, APP_NAME, t)

    def _abbrechen(self):
        if self.arbeit:
            self.arbeit.stopp = True
            self.lauf.setText("Wird abgebrochen …")

    # ------------------------------------------------------------------------- Laden
    def datei_waehlen(self):
        p, _ = QFileDialog.getOpenFileName(self, "STEP-Datei öffnen", self.einst.value("ordner", ""),
                                           "STEP-Dateien (*.stp *.step *.STP *.STEP)")
        if p:
            self.lade(p)

    def lade(self, pfad, merken=True):
        if self.arbeit:
            return
        self.pfad = pfad
        if merken:
            self.einst.setValue("ordner", os.path.dirname(pfad))

        massstab = self.massstab.value()

        def aufgabe(a):
            a.melde(0.02, "STEP-Datei wird gelesen")
            m = step_lader.lade_im_prozess(pfad, a.abbruch, lambda x, t: a.melde(0.02 + 0.83 * x, t))
            a.melde(0.85, "Typ und Lage werden erkannt")
            m, lage, typ = erkenne(m)
            a.melde(0.95, "Anzeige wird vorbereitet")
            return m, lage, typ, self._lage_rechnen(m, typ, *lage, massstab)
        self._starte(aufgabe, self._geladen, "STEP-Datei wird gelesen")

    def _geladen(self, r):
        self.roh, (vorne, unten), typ, vorbereitet = r
        self.motoren_hand, self.prop_marken, self.leit_marken = [], None, []
        self.leit_art.setCurrentIndex(0)
        if typ != self.typ:                       # Gewicht und Schub des vorigen Modells passen sicher nicht mehr
            self.gewicht.setValue(0)
            self.schub.setValue(0)
            self.motor.clear()
        self._typ_setzen(typ)
        self._ergebnis_weg()
        self._still = True
        self.prop_d.setValue(0)
        self.prop_p.setValue(0)
        self.blaetter.setValue(0)
        self.motorzahl.setValue(1)
        self.drehen.setCurrentIndex(0)
        self.vorne.setCurrentText(vorne)
        self.unten.setCurrentText(unten)
        self._still = False
        self.vorschlag.setText("Als Quadrocopter erkannt. Welche Seite vorne ist, bitte prüfen." if typ == DROHNE else
                               "Als Flugzeug erkannt. Bitte die Lage im Bild prüfen.")
        self.vorschlag.show()
        n = os.path.basename(self.pfad)
        self._chip(self.chip_modell, n, "ChipAktiv")
        self.ablage.titel.setText(n)
        self.ablage.unter.setText("andere Datei: hierher ziehen oder klicken")
        self.status.setText(f"{n} geladen" + (f". {self.roh.verloren} beschädigte Körper fehlen" if self.roh.verloren else ""))
        self.reiter.setCurrentIndex(0)
        self._lage_zeigen(vorbereitet)

    def _lage_neu(self, *_):
        """Modell nach geänderter Lage oder geändertem Maßstab neu zeigen."""
        if self.roh is None or self._still:
            return
        hand = np.array(self.motoren_hand)[:, :2] if len(self.motoren_hand) == 4 else None
        self._lage_zeigen(self._lage_rechnen(self.roh, self.typ, self.vorne.currentText(), self.unten.currentText(), self.massstab.value(), hand,
                                             self.prop_d.value(), self.prop_marken, self.drehen.currentData()))

    @staticmethod
    def _lage_rechnen(roh, typ, vorne, unten, massstab, hand=None, prop_zoll=0.0, marken=None, vorn_rechts=None):
        """Modell drehen, Propeller suchen, Anzeige aufbereiten. Läuft beim Laden im Hintergrund und fasst deshalb das Fenster nicht an.

        marken: Nummern der Körper, die Propeller sind; None = das Programm sucht sie selbst.
        """
        R = geometrie.drehmatrix(geometrie.ACHSEN[vorne], geometrie.ACHSEN[unten])
        t = roh.dreiecke @ R.T * 0.001 * massstab
        if typ == FLUGZEUG:
            marken = propeller.am_flugzeug_suchen(roh, geometrie.ACHSEN[vorne]) if marken is None else propeller.passend(roh, marken, geometrie.ACHSEN[vorne])
        rest = ~np.isin(roh.koerper, marken) if marken and typ == FLUGZEUG else np.ones(len(t), bool)
        lo, hi = t[rest].reshape(-1, 3).min(0), t[rest].reshape(-1, 3).max(0)
        versch, rot, prop, quelle = np.array([-lo[0], -(lo[1] + hi[1]) / 2, 0]), [], None, ""
        if typ == FLUGZEUG and marken:
            rot = propeller.rotoren_am_flugzeug(roh, marken, R, 0.001 * massstab, versch, prop_zoll * ZOLL / 2)
            prop = np.full(len(t), -1, np.int32)
            for i, r in enumerate(rot):
                prop[np.isin(roh.koerper, r.koerper)] = i
        if typ == DROHNE:
            rot, quelle = drohne.rotoren_suchen(t, roh.koerper, roh, R, 0.001 * massstab, hand, marken=marken, vorn_rechts=vorn_rechts)
            prop = np.full(len(t), -1, np.int32)
            if len(rot) == 4:
                c = np.mean([r.mitte for r in rot], 0)
                versch = np.array([-c[0], -c[1], 0.0])
                for i, r in enumerate(rot):
                    r.mitte = r.mitte + versch
                    if prop_zoll:
                        r.radius = prop_zoll * ZOLL / 2
                    for k in r.koerper:
                        prop[roh.koerper == k] = i
        t = t + versch
        netz = anzeigenetz.aufbereiten(t if prop is None else t[prop < 0])
        if typ == DROHNE and marken is None:
            marken = [k for r in rot for k in r.koerper] if len(rot) == 4 else []
        leit = None
        if typ == FLUGZEUG:
            ohne = t if prop is None else t[prop < 0]
            leit = ohne, geometrie.flaechen_suchen(ohne)
        return dict(R=R, t=t, d=hi - lo, versch=versch, rot=rot, prop=prop, quelle=quelle, netz=netz, marken=marken, leit=leit)

    def _lage_zeigen(self, q):
        self.R, self.versch, d = q["R"], q["versch"], q["d"]
        self.prop_koerper = list(q["marken"] or [])                  # was gerade als Propeller gilt, gefunden oder markiert
        self._ergebnis_weg()
        if self.typ == DROHNE:
            self._motoren_melden(q["rot"], q["quelle"])
            self.rotoren = q["rot"] if len(q["rot"]) == 4 else []
        else:
            self.rotoren = q["rot"]
            self._propeller_melden()
        self.ansicht.modell_setzen(q["t"], rotoren=self.rotoren, propeller=q["prop"], netz=q["netz"])
        self.leit_netz, self.leit_auto = q["leit"] or (None, None)
        if q["leit"]:
            self._leitwerk_melden(*self._leitwerk_pruefen())
        self._motoren_marken()
        for k, w in (("b", laenge(d[1])), ("l", laenge(d[0])), ("h", laenge(d[2])), ("n", str(max(self.roh.anzahl_koerper, 1)))):
            self.info.setze(k, w)
        self._schub_hinweis()

    def _propeller_melden(self):
        """Flugzeug: welche Teile als Propeller gelten."""
        r = self.rotoren
        self.t_motoren.setStyleSheet("")
        if not r:
            self.t_motoren.setText("Kein Propeller gefunden. Ist einer gezeichnet, auch nur als Scheibe, hier markieren: "
                                   "Er erzeugt dann keinen Widerstand und gilt als Antrieb.")
            return
        if self.motorzahl.value() != len(r):
            self.motorzahl.setValue(len(r))
        art = "als Scheibe gezeichnet" if r[0].scheibe else "im CAD gezeichnet"
        self.t_motoren.setText(f"{len(r)} Propeller, {z(2 * r[0].radius / ZOLL, 1)} Zoll, {art}. Erzeugt keinen Widerstand und gilt als Antrieb." if len(r) == 1 else
                               f"{len(r)} Propeller, je {z(2 * r[0].radius / ZOLL, 1)} Zoll, {art}. Sie erzeugen keinen Widerstand und gelten als Antrieb.")

    # ---------------------------------------------------------------------- Leitwerk
    def _flugort(self, ort):
        return self.R @ ort * 0.001 * self.massstab.value() + self.versch

    def _leitwerk_pruefen(self):
        """Marken auf das Modell anwenden. Was in dieser Lage nicht passt, ruht, bis die Lage wieder stimmt."""
        if not self.leit_marken:
            return self.leit_auto, ""
        fl, fehler = leitwerk.anwenden(self.leit_netz, self.leit_auto, [(self._flugort(q.ort), q.art) for q in self.leit_marken], self._modelllaenge())
        n = sum(map(bool, fehler))
        return fl, "" if not n else "Eine Markierung passt in dieser Lage nicht. " if n == 1 else f"{n} Markierungen passen in dieser Lage nicht. "

    def _modelllaenge(self):
        return float(np.ptp(self.leit_netz[:, :, 0]))

    def _leitwerk_melden(self, fl, davor=""):
        """Text neben dem Knopf und Hervorhebung im Modell."""
        self.t_leit.setText(davor + leitwerk.beschreibung(fl))
        self.t_leit.setStyleSheet("")
        self.k_leit_weg.setVisible(bool(self.leit_marken))
        self.ansicht.leitwerk_setzen([f for f in fl if f.rolle in leitwerk.ROLLEN])

    def _leitwerk_loeschen(self):
        self.leit_marken = []
        self._ergebnis_weg()
        self._leitwerk_melden(self.leit_auto)
        self.status.setText("Markierungen gelöscht. Es gilt, was das Programm selbst erkannt hat.")

    def _leitwerk_geklickt(self, p):
        """Angeklickte Fläche als Leitwerk übernehmen, oder die Markierung aufheben."""
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            art = self.leit_art.currentData()
            bleibt, neu, fl, meldung, gut = leitwerk.klick(self.leit_netz, self.leit_auto, [(self._flugort(q.ort), q.art) for q in self.leit_marken],
                                                           p, art, self._modelllaenge())
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.status.setText(meldung)
        if not gut:
            self.t_leit.setText(meldung)
            self.t_leit.setStyleSheet(f"color: {theme.AMBER};")
            return
        self.k_leit.setChecked(False)
        if neu or len(bleibt) < len(self.leit_marken):
            self.leit_marken = [self.leit_marken[i] for i in bleibt]
            if neu:
                self.leit_marken.append(leitwerk.Marke(self.R.T @ (p - self.versch) / (0.001 * self.massstab.value()), art))
            self._ergebnis_weg()
        self._leitwerk_melden(fl)

    def _motoren_melden(self, rot, quelle):
        """Schreibt neben den Knopf, woran die Motoren erkannt wurden."""
        self.t_motoren.setStyleSheet("")
        if self.prop_marken and len(self.prop_marken) < 4:
            self.t_motoren.setText(f"{len(self.prop_marken)} von 4 Propellern markiert. Bitte die übrigen anklicken.")
            return
        if len(rot) != 4:
            self.t_motoren.setText(f"{quelle} gefunden. Berechnet werden nur Quadrocopter mit vier Motoren." if quelle else
                                   "Keine vier Motoren gefunden. Bitte „Unten“ prüfen oder die Motoren anklicken.")
            return
        d = 2 * rot[0].radius / ZOLL
        self.t_motoren.setText(f"4 Motoren, erkannt an: {quelle}. Propeller {z(d, 1)} Zoll"
                               + (" aus dem CAD." if quelle.startswith("Propeller") and not self.prop_d.value() else "." if self.prop_d.value() else
                                  " angenommen. Durchmesser unter „Weitere Angaben“ eintragen.")
                               + f" Es drehen {drehrichtung_text(rot)}."
                               + (" Im CAD sind nicht alle Propeller passend gewunden, sie werden gespiegelt." if any(r.spiegeln for r in rot) else ""))

    def _motoren_marken(self):
        """Zeigt die schon angeklickten Motoren, solange noch welche fehlen."""
        if 0 < len(self.motoren_hand) < 4:
            self.ansicht.punkte_zeigen([(np.array(p) + self.versch, str(i + 1), theme.AMBER, (0, 16)) for i, p in enumerate(self.motoren_hand)], 0.0)
            self.ansicht.zeichne()

    def _achse_geaendert(self, wer):
        if self._still or self.roh is None:
            return
        a, b = self.vorne.currentText(), self.unten.currentText()
        if a[1] == b[1]:                      # gleiche Achse: die andere Angabe ausweichen lassen
            q = self.unten if wer == "vorne" else self.vorne
            frei = [x for x in geometrie.ACHSEN if x[1] != a[1]]
            self._still = True
            q.setCurrentText("-Z" if "-Z" in frei else frei[1])
            self._still = False
        self.vorschlag.hide()
        self.motoren_hand = []
        self._lage_neu()

    def _waehlen(self, wer, an):
        knopf = {"vorne": self.k_vorne, "unten": self.k_unten, "motoren": self.k_motoren, "propeller": self.k_prop, "leitwerk": self.k_leit}
        if an:
            for k, q in knopf.items():
                if k != wer:
                    q.setChecked(False)
            self.status.setText({"vorne": "Im 3D-Bild auf die Vorderseite klicken", "unten": "Im 3D-Bild auf die Unterseite klicken",
                                 "motoren": "Im 3D-Bild auf den ersten Motor klicken (1 von 4)",
                                 "propeller": "Im 3D-Bild auf den Propeller oder die Scheibe klicken",
                                 "leitwerk": "Im 3D-Bild mitten auf eine Leitwerkshälfte klicken"}[wer])
        if wer == "propeller":
            self.ansicht.rotoren_klickbar(an)
        if wer == "motoren":
            if an:
                self.motoren_hand = []
                self.ansicht.rotoren_setzen([])
                self.ansicht.blick("oben")
            elif len(self.motoren_hand) < 4 and self.roh is not None:
                self.motoren_hand = []
                self._lage_neu()
        self.ansicht.waehlen = any(q.isChecked() for q in knopf.values())

    def _gewaehlt(self, p, n):
        """Angeklickte Stelle in eine Achsrichtung der Datei übersetzen."""
        a = self.ansicht
        if self.arbeit:
            return
        if self.k_prop.isChecked():
            self._propeller_geklickt(np.asarray(p, float))
            return
        if self.k_leit.isChecked():
            self._leitwerk_geklickt(np.asarray(p, float))
            return
        if self.k_motoren.isChecked():
            self.motoren_hand.append(np.asarray(p, float) - self.versch)
            n = len(self.motoren_hand)
            if n < 4:
                self._motoren_marken()
                self.status.setText(f"Motor {n} gesetzt. Jetzt Motor {n + 1} von 4 anklicken")
                return
            self.k_motoren.setChecked(False)
            self._lage_neu()
            self.status.setText("Alle vier Motoren gesetzt")
            return
        if self.k_vorne.isChecked():
            r = (p - (a.lo + a.hi) / 2) / (a.hi - a.lo)          # welchem Ende liegt der Punkt am nächsten?
            wer, q = self.k_vorne, self.vorne
        else:
            cam = np.array(a.ren.GetActiveCamera().GetPosition()) - p
            r = n if n @ cam > 0 else -n
            wer, q = self.k_unten, self.unten
        e = np.zeros(3)
        i = int(np.argmax(np.abs(r)))
        e[i] = np.sign(r[i])
        wer.setChecked(False)
        q.setCurrentText(geometrie.achse_zu_name(self.R.T @ e))
        self.status.setText(f"{'Vorne' if q is self.vorne else 'Unten'} = {q.currentText()}")

    def _propeller_geklickt(self, p):
        """Angeklicktes Teil als Propeller markieren, oder die Markierung aufheben."""
        dr = self.typ == DROHNE
        getroffen = [r for r in self.rotoren if r.koerper and abs((p - r.mitte) @ r.achse) < 0.25 * r.radius and
                     np.linalg.norm(p - r.mitte - ((p - r.mitte) @ r.achse) * r.achse) < 1.12 * r.radius]
        if getroffen:
            weg = {k for r in (self.rotoren if dr else getroffen) for k in r.koerper}
            self.prop_marken = [k for k in self.prop_koerper if k not in weg]
            self.k_prop.setChecked(False)
            self._lage_neu()
            self.status.setText("Markierung aufgehoben. Das Teil zählt wieder zum Modell.")
            return
        datei = self.R.T @ (p - self.versch) / (0.001 * self.massstab.value())
        m, neu, fehler = propeller.anklicken(self.roh, datei, self.R.T @ np.array([0, 0, 1.0] if dr else [-1.0, 0, 0]))
        if fehler:
            self.status.setText(fehler)
            self.t_motoren.setText(fehler)
            self.t_motoren.setStyleSheet(f"color: {theme.AMBER};")
            return
        self.roh = m
        alt = [k for k in self.prop_koerper if not dr or len(self.prop_koerper) < 4]
        self.prop_marken = sorted({*alt, *neu})
        n = len(self.prop_marken)
        if not dr or n >= 4:
            self.k_prop.setChecked(False)
        self._lage_neu()
        self.status.setText(f"{n} von 4 Propellern markiert" if dr and n < 4 else
                            f"{'Alle vier' if dr else n} Propeller markiert. {'Er erzeugt' if n == 1 else 'Sie erzeugen'} keinen Widerstand.")

    def dragEnterEvent(self, ev):
        u = ev.mimeData().urls()
        if u and u[0].toLocalFile().lower().endswith(step_lader.ENDUNGEN):
            ev.acceptProposedAction()
            self.ablage.aktiv(True)

    def dragLeaveEvent(self, _):
        self.ablage.aktiv(False)

    def dropEvent(self, ev):
        self.ablage.aktiv(False)
        self.lade(ev.mimeData().urls()[0].toLocalFile())

    # ----------------------------------------------------------------------- Analyse
    def vorgaben(self) -> aero.Vorgaben:
        m = self.gewicht.value() * (0.001 if self.einheit.currentText() == "g" else 1)
        dr = self.typ == DROHNE
        sp = (self.sp_q.value() / 1000 if self.sp_q.value() > self.sp_q.minimum() else None) if dr else self.sp_vor.value() / 1000 or None
        return aero.Vorgaben(m, self.v_vor.value() / 3.6 or None, sp, self._schub_n(), self.prop_d.value() * ZOLL or None,
                             self.prop_p.value() * ZOLL or None, 4 if dr else int(self.motorzahl.value()),
                             self.neig_max.value() or None if dr else None, self.hoehe.value(), self.temp.value(), self._motor(),
                             int(self.blaetter.value()) or None, None if dr else self.fahrwerk.currentData())

    def analyse(self):
        if self.arbeit or self.roh is None:
            return
        for q in (self.k_vorne, self.k_unten, self.k_prop, self.k_leit):      # angefangenes Anklicken beenden
            q.setChecked(False)
        g = self.genau.currentData()
        self.einst.setValue("genau", g)
        zellen = simulation.QUALITAET.get(g)
        try:
            vor = self.vorgaben()
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
            self.motor.setFocus()
            return
        zustand = self.zustand.currentData()
        eigen = zustand == EIGEN
        roh, vorne, unten, ma, alt = self.roh, self.vorne.currentText(), self.unten.currentText(), self.massstab.value(), self.fz
        dr, hand = self.typ == DROHNE, np.array(self.motoren_hand) if len(self.motoren_hand) == 4 else None
        marken, sinn = self.prop_marken if dr else self.prop_koerper, self.drehen.currentData()
        leit = list(self.leit_marken)
        netz = self.ansicht.netzpunkte()
        self._ergebnis_weg(geometrie_behalten=True)
        if eigen:
            zustand = self.winkel.value()

        def aufgabe(a):
            teil = 0.12 if zellen else 1.0
            fort = lambda x, t: a.melde(0.5 * teil * x, t)                       # noqa: E731
            fz = alt or (drohne.analysiere(roh, vorne, unten, ma, fort, hand, vor.durchmesser, marken, sinn) if dr else
                         geometrie.analysiere(roh, vorne, unten, ma, fort, marken, vor.durchmesser, leit))
            e = (drohne if dr else aero).rechne(fz, vor, lambda x, t: a.melde(teil * (0.5 + 0.5 * x), t))
            a.zwischen.emit("beiwerte", (fz, e, bewertung.bewerte(e)))
            if not zellen:
                return fz, e, bewertung.bewerte(e), None, None
            s = simulation.simuliere(e, zustand, zellen, None, lambda x, t: a.melde(0.12 + 0.88 * x, t), a.abbruch,
                                     lambda sim: a.zwischen.emit("live", sim.momentan()), punkte=netz)
            abl = oberflaeche.ablose_auswertung(fz, s)
            return fz, e, bewertung.bewerte(e, s, None if eigen or s.start is not None else abl), s, abl
        self._starte(aufgabe, self._analysiert, "Geometrie wird ausgewertet")

    def _zwischen(self, art, d):
        if self.arbeit is None or self.arbeit.stopp:
            return
        if art == "beiwerte":
            self.fz, self.erg, self.bew = d
            self.ansicht.ergebnis_setzen(self.fz, self.erg)
            self._ergebnis_zeigen()
            self.ansicht.blick("iso")
        else:
            if self.ansicht.film is None:
                self._schnitt()
                if d.start is None:
                    self._flugzustand_zeigen(d.alpha, d.ruhe * d.v, "Strömung baut sich auf")
            self.ansicht.live(d)
            self._legenden()

    def _analysiert(self, r):
        self.fz, self.erg, self.bew, self.sim, self.abl = r
        self._ergebnis_zeigen()
        if self.sim is not None:
            self.ansicht.oberfl_art = self.art.currentData()
            if self.sim.start is None:
                self._flugzustand_zeigen(self.sim.alpha, self.sim.v_flug, "")
            self.ansicht.feld_setzen(self.fz, self.erg, self.sim)
            self._schnitt()
        self._art_geaendert()
        self._tempo()
        self._chip(self.chip_status, "Ergebnis", "ChipAktiv")
        self.status.setText("Analyse fertig")

    def _flugzustand_zeigen(self, alpha, v, zusatz):
        """Text im 3D-Bild: welcher Flugzustand gerade zu sehen ist."""
        dr = self.typ == DROHNE
        name = self.zustand.currentText() if not dr or v > 0 else simulation.SCHWEBEN
        t = name if v <= 0 else f"{name}, {tempo(v)}"
        t += "" if v <= 0 else f", {z(-alpha, 0)}° nach vorn geneigt" if dr else f", Anstellwinkel {z(alpha, 1)}°"
        self.ansicht.titel_setzen(t + (f"\n{zusatz}" if zusatz else ""))

    def _ergebnis_weg(self, geometrie_behalten=False):
        if not geometrie_behalten:
            self.fz = None
        self.erg = self.bew = self.sim = self.abl = None
        self.ansicht.feld_loeschen()
        self.ansicht._marken_weg()
        if self.ansicht.modell is not None:
            self.ansicht.lagepfeile(True)
            self.ansicht.oberflaeche("modell")
        self.urteil.setText("Noch keine Analyse")
        self.urteil.setStyleSheet("")
        self.kurz.setText("Vorne und unten prüfen, Gewicht und Motor eingeben und die Analyse starten.")
        for k in self.kach.values():
            k.setze("–")
        self._listen_leeren()
        for d in self.dia.values():
            d.leeren()
        self.tab.setRowCount(0)
        self._legenden()
        self._zustand()

    def _listen_leeren(self):
        for k in (self.karte_schwach, self.karte_pruef):
            while k.lay.count():
                w = k.lay.takeAt(0).widget()
                if w:
                    w.hide()
                    w.deleteLater()
            k.dazu(text("Erscheint nach der Analyse."))

    def _ergebnis_zeigen(self):
        e, b = self.erg, self.bew
        self.urteil.setText(b.urteil)
        self.urteil.setStyleSheet(f"color: {theme.STATUS[b.status]};")
        self.kurz.setText(b.kurz)
        zu_schwer = b.nutzlast_max < 0
        self.kach["last"].setze(masse(max(b.nutzlast_empf, 0)), f"Gesamt bis {masse(e.masse_empf)}",
                                theme.ROT if zu_schwer else theme.TEAL if b.nutzlast_empf > 0 else theme.AMBER)
        self.kach["lastmax"].setze(masse(max(b.nutzlast_max, 0)), f"{masse(-b.nutzlast_max)} zu schwer" if zu_schwer else
                                   f"Gesamt bis {masse(e.masse_max)}", theme.ROT if zu_schwer else None)
        an = " (Schub angenommen)" if e.schub_angenommen else ""
        a = e.start
        self.kach["vmax"].setze(tempo(e.v_max) if e.v_max else "–",
                                f"{z(e.v_max_bereich[0] * 3.6, 0)} bis {tempo(e.v_max_bereich[1])}{an}" if e.v_max else "Schub reicht nicht",
                                theme.TEAL if e.v_max else theme.ROT)
        self.kach["steigen"].setze(f"{z(max(e.steigen, 0), 1)} m/s", f"mit {schub(e.schub_max)} Schub")
        if e.typ == DROHNE:
            self.kach["vreise"].setze(tempo(e.v_reise), f"bei {z(e.neigung_reise, 0)}° Neigung")
            self.kach["reserve"].setze(f"{z(e.schub_netto / (e.v.masse * aero.G), 1)} : 1", "empfohlen ab 2 : 1",
                                       None if e.schub_netto > 1.8 * e.v.masse * aero.G else theme.AMBER)
            self.kach["schweben"].setze(f"{z(e.last_schweben * 100, 0)} %", f"etwa {z(e.leistung_schweben, 0)} W")
            self.kach["wind"].setze(tempo(0.55 * e.v_max), "mit Steuerreserve" if e.v_max else "")
            self.kach["start"].setze(f"{z(a.t_ende, 1)} s" if a else "–", f"auf {z(a.weg, 0)} m Strecke" if a else
                                     "Schub reicht nicht", None if a else theme.ROT)
            self.kach["beschl"].setze(f"{z(a.t_50, 1)} s" if a and a.t_50 else "–",
                                      f"0 auf 100 in {z(a.t_100, 1)} s" if a and a.t_100 else "nach dem Abheben" if a and a.t_50 else "wird nicht erreicht")
        else:
            self.kach["vreise"].setze(tempo(e.v_reise), f"Schubbedarf {schub(e.schub_reise)}")
            self.kach["vmin"].setze(tempo(e.v_min), f"Abriss bei {z(e.alpha_warn, 1)}°")
            self.kach["sp"].setze(laenge(e.x_sp_empf), f"{laenge(e.x_sp_vorn).removesuffix(' mm')} bis {laenge(e.x_sp_hinten)} erlaubt")
            self.kach["gz"].setze(z(e.gleitzahl, 1), f"bei {tempo(e.v_gleit)}")
            r = a.rollen["kurzer Rasen"]
            self.kach["abheben"].setze(tempo(a.v_ab), f"nach {rollstrecke(r)} auf Rasen" if r.strecke else
                                       f"nach {rollstrecke(a.rollen['Asphalt'])} auf Asphalt" if a.rollen["Asphalt"].strecke else "Schub reicht nicht")
            self.kach["start"].setze({"Startbahn": "Startbahn", "Handstart": "Handstart", "Katapult": "Katapult", "unmöglich": "–"}[a.art], {
                "Startbahn": "auch aus der Hand" if a.hand else "aus eigener Kraft", "Handstart": f"werfen mit {tempo(a.v_wurf or 0)}",
                "Katapult": f"mit {tempo(a.v_katapult or 0)}", "unmöglich": STARTART["unmöglich"]}[a.art],
                {"Startbahn": theme.TEAL, "Handstart": theme.TEAL, "Katapult": theme.AMBER, "unmöglich": theme.ROT}[a.art])
        for k in (self.karte_schwach, self.karte_pruef):
            while k.lay.count():
                w = k.lay.takeAt(0).widget()
                if w:
                    w.hide()
                    w.deleteLater()
        for s in b.schwachstellen:
            fa = (theme.BLAU, theme.BLAU, theme.AMBER, theme.ROT)[s.schwere]
            q = Zeile(str(b.schwachstellen.index(s) + 1), fa, s.titel, ("", "gering", "deutlich", "kritisch")[s.schwere],
                      f"{s.text}<br><span style='color:{theme.TEXT}'>Abhilfe:</span> {s.abhilfe}", s.ort is not None)
            if s.ort is not None:
                q.geklickt.connect(lambda s=s, fa=fa: self._stelle(s, fa))
            self.karte_schwach.dazu(q)
        if not b.schwachstellen:
            self.karte_schwach.dazu(text("Keine auffälligen Schwachstellen gefunden."))
        for p in b.punkte:
            self.karte_pruef.dazu(Zeile(theme.STATUS_ZEICHEN[p.status], theme.STATUS[p.status], p.titel, p.wert, p.text))
        fuelle_diagramme(self.dia, e)
        w = bericht.kennwerte(e, b, self.sim)
        self.tab.setRowCount(len(w))
        letzte = ""
        for i, (g, n, t) in enumerate(w):
            for j, x in enumerate((g if g != letzte else "", n, t)):
                q = QTableWidgetItem(x)
                if j < 2:
                    q.setForeground(QColor(theme.TEXT_GEDAEMPFT if j == 0 else theme.TEXT))
                self.tab.setItem(i, j, q)
            letzte = g
        zs = float(self.fz.schwerpunkt_cad[2])
        if e.typ == DROHNE:
            self.ansicht.punkte_zeigen([((e.sp[0], e.sp[1], zs), "Schwerpunkt", theme.TEAL, (0, 18))])
        else:
            self.ansicht.punkte_zeigen([((e.x_sp, 0, zs), "Schwerpunkt", theme.TEAL, (-46, 0)),
                                        ((e.x_np, 0, zs), "Neutralpunkt", theme.AMBER, (50, 18))])
        self._legenden()

    def _stelle(self, s, farbe):
        self.reiter.setCurrentIndex(0)
        self.ansicht.stelle_zeigen(s.ort, s.titel, farbe)
        if s.aus_simulation:
            self.art.setCurrentIndex(self.art.findData("abloesung"))

    # -------------------------------------------------------------------- 3D-Bedienung
    def _art_geaendert(self, *_):
        art = self.art.currentData()
        self.leg = self.ansicht.oberflaeche(art)
        if art != "modell" and self.leg is None and self.sim is not None:
            self.status.setText("Diese Einfärbung steht nach der Analyse bereit.")
        self._legenden()

    def _legenden(self):
        leg = getattr(self, "leg", None) if self.erg is not None else None
        self.leg_ober.setze(*(leg or ("", None, None)))
        an = self.ansicht.film is not None and any(self.schalter[k].isChecked() for k in ("partikel", "linien", "schnitt"))
        self.leg_tempo.setze(*(self.ansicht.tempo_legende() if an else ("", None, None)))
        self._tempo()

    def _schalter(self, k, an):
        self.ansicht.zeige[k] = an
        if k == "schnitt":
            self.schnitt_w.setVisible(an)
            self._schnitt()
        self._legenden()
        if self.ansicht.film is not None:
            self.ansicht._tick()

    def _schnitt(self, *_):
        a = self.ansicht
        if a.modell is None:
            return
        a.schnitt_achse = self.schnitt_art.currentData()
        u, o = a.schnitt_grenzen()
        a.schnitt_lage = u + (o - u) * self.schnitt_sl.value() / 1000
        n = {"laengs": "links der Mitte" if a.schnitt_lage < 0 else "rechts der Mitte", "quer": "hinter der Mitte" if self.typ == DROHNE else "hinter der Nase",
             "hoch": "über Modell-Null"}[a.schnitt_achse]
        self.schnitt_t.setText(f"{laenge(abs(a.schnitt_lage) if a.schnitt_achse == 'laengs' else a.schnitt_lage)} {n}")
        if a.film is not None:
            a._tick()

    def _spiel(self):
        a = self.ansicht
        a.laeuft = not a.laeuft
        self.k_spiel.setText("❚❚" if a.laeuft else "▶")

    def _tempo(self, *_):
        self.ansicht.tempo = self.sl_tempo.value() / 100
        zl = self.ansicht.zeitlupe() if self.ansicht.film is not None else 0
        if self.ansicht.film is not None and self.ansicht.film.start is not None:
            self.t_tempo.setText(f"Zeitlupe 1 : {z(zl, 1)}" if zl > 1.05 else "Echtzeit" if zl > 0.95 else f"Zeitraffer {z(1 / zl, 1)} : 1")
        else:
            self.t_tempo.setText(f"Zeitlupe 1 : {z(zl, 0)}" if zl >= 1.5 else "Echtzeit" if zl else "")

    # -------------------------------------------------------------------------- Ausgabe
    def _ziel(self, titel, endung, filt):
        n = os.path.splitext(os.path.basename(self.pfad))[0] or "Modell"
        p, _ = QFileDialog.getSaveFileName(self, titel, os.path.join(self.einst.value("ordner", ""), f"{n}{endung}"), filt)
        return p

    def _bild(self):
        if self.ansicht.modell is None:
            return
        p = self._ziel("Bild speichern", "_Stroemung.png", "PNG-Bild (*.png)")
        if p:
            self.ansicht.bild_speichern(p, 2)
            self.status.setText(f"Bild gespeichert: {os.path.basename(p)}")

    def _video(self):
        if self.sim is None or self.arbeit:
            return
        d = video.VideoFenster(self, self.sim.start, self.einst)
        if d.exec() != video.VideoFenster.DialogCode.Accepted:
            return
        endung = d.art.currentData()
        filt = {".mp4": "MP4-Video (*.mp4)", ".mov": "MOV-Video (*.mov)"}
        p = self._ziel("Video speichern", ("_Start" if self.sim.start is not None else "_Stroemung") + endung,
                       ";;".join([filt[endung]] + [f for e, f in filt.items() if e != endung]))
        if not p:
            return
        if not p.lower().endswith((".mp4", ".mov")):
            p += endung
        self.video_schreiben(p, **d.werte())

    def video_schreiben(self, pfad, **werte) -> bool:
        """Nimmt das Video mit Fortschrittsanzeige auf."""
        an = QProgressDialog("Video wird vorbereitet", "Abbrechen", 0, 1000, self)
        an.setWindowTitle("Video aufnehmen")
        an.setWindowModality(Qt.WindowModality.WindowModal)
        an.setMinimumDuration(0)
        an.setMinimumWidth(380)
        an.setAutoClose(False)
        an.setAutoReset(False)
        theme.dunkle_titelleiste(an)
        an.show()
        QGuiApplication.processEvents()
        t0 = time.time()

        def melde(i, n):
            if i % 3 == 0 or i == n:
                rest = (time.time() - t0) / i * (n - i)
                an.setLabelText(f"Bild {i} von {n}" + (f", noch etwa {z(rest, 0)} s" if i > 20 else ""))
                an.setValue(int(1000 * i / n))
            QGuiApplication.processEvents()
        leg = [q.eintrag for q in (self.leg_ober, self.leg_tempo)]
        try:
            ok = video.aufnehmen(self.ansicht, pfad, legenden=leg, melde=melde, abbruch=an.wasCanceled, **werte)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            an.close()
            QMessageBox.warning(self, APP_NAME, "Das Video konnte nicht gespeichert werden. " + (
                "Am gewählten Ort lässt sich keine Datei anlegen." if isinstance(e, OSError) else str(e)))
            return False
        an.close()
        self.ansicht.zeichne()
        self.status.setText(f"Video gespeichert: {os.path.basename(pfad)}" if ok else "Videoaufnahme abgebrochen")
        return ok

    def _csv(self):
        p = self._ziel("Werte speichern", "_Kennwerte.csv", "CSV-Datei (*.csv)")
        if p:
            self._schreiben(lambda: bericht.als_csv(p, self.erg, self.bew, self.sim), p)

    def _pdf(self):
        p = self._ziel("Bericht speichern", "_Stroemungsanalyse.pdf", "PDF-Datei (*.pdf)")
        if p:
            self._schreiben(lambda: self.pdf_schreiben(p), p)

    def _schreiben(self, tu, p):
        try:
            tu()
            self.status.setText(f"Gespeichert: {os.path.basename(p)}")
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Die Datei konnte nicht gespeichert werden: {e.strerror or e}")

    def pdf_schreiben(self, pfad):
        with open(pfad, "wb"):              # früh prüfen, ob das Ziel beschreibbar ist
            pass
        doc = QTextDocument()
        namen = []
        with tempfile.TemporaryDirectory() as o:
            q = os.path.join(o, "a.png")
            self.ansicht.bild_speichern(q, 1)
            b = QImage(q)
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("ansicht"), b)
        namen.append("ansicht")
        alt = {k: getattr(theme, k) for k in ("TEXT", "TEXT_GEDAEMPFT", "LINIE", "KARTE", "FELD")}
        theme.TEXT, theme.TEXT_GEDAEMPFT, theme.LINIE, theme.KARTE, theme.FELD = "#1A1E24", "#55606C", "#DDE2E7", "#FFFFFF", "#FFFFFF"
        try:
            for k, d in self.dia.items():
                b = QImage(QSize(1200, 760), QImage.Format.Format_RGB32)
                b.fill(QColor("#FFFFFF"))
                p = QPainter(b)
                p.scale(2, 2)
                d.zeichne(p, QRectF(4, 4, 592, 372), maus=False)
                p.end()
                doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(k), b)
                namen.append(k)
        finally:
            for k, w in alt.items():
                setattr(theme, k, w)
        w = QPdfWriter(pfad)
        w.setTitle(f"Strömungsanalyse {self.fz.name}")
        w.setCreator(f"{APP_NAME} v{__version__}")
        w.setResolution(96)
        w.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait, QMarginsF(16, 14, 16, 14),
                                    QPageLayout.Unit.Millimeter))
        doc.setHtml(bericht.als_html(self.erg, self.bew, self.sim, namen, theme.PT))
        doc.setPageSize(w.pageLayout().paintRectPixels(w.resolution()).size().toSizeF())
        doc.print_(w)

    def closeEvent(self, ev):
        self.einst.setValue("fenster", self.saveGeometry())
        self.ansicht.uhr_stopp()
        if self.arbeit:
            self.arbeit.stopp = True
            self.arbeit.wait(8000)
        self.ansicht.vtk.Finalize()
        super().closeEvent(ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        theme.dunkle_titelleiste(self)
        QTimer.singleShot(0, self.ansicht.zeichne)
