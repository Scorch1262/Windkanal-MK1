"""Hauptfenster."""
from __future__ import annotations

import os
import tempfile
import traceback

import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                               QSlider, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget,
                               QSplitter)

from .. import APP_NAME, __version__
from ..kern import aero, bericht, bewertung, geometrie, oberflaeche, simulation, step_lader
from ..kern.bewertung import laenge, masse, tempo, z
from . import theme
from .ansicht3d import Ansicht3D
from .bausteine import Ablage, Farblegende, Kachel, Karte, Werteliste, Zeile, reihe, text
from .diagramm import fuelle_diagramme, neue_diagramme

OHNE_3D = "Ohne 3D-Simulation"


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
        except (step_lader.LadeFehler, aero.RechenFehler, ValueError) as e:
            self.fehler.emit(str(e))
        except MemoryError:
            self.fehler.emit("Der Arbeitsspeicher reicht nicht. Bitte eine gröbere Genauigkeit wählen.")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.fehler.emit(f"Unerwarteter Fehler: {type(e).__name__}: {e}")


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
        self._still = False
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
        teiler.setSizes([340, 845, 365])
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
        h.addWidget(text(f"v{__version__}  ·  Strömungsanalyse für Flugzeugmodelle", "Untertitel", False))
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
        s, lay = self._rollbar(336)
        # 1 Modell
        k = Karte("1 · Modell")
        self.ablage = k.dazu(Ablage())
        self.ablage.geklickt.connect(self.datei_waehlen)
        self.k_bsp = QPushButton("Beispielmodell laden ▾")
        m = QMenu(self.k_bsp)
        for n, t in (("Trainer-1400", "Trainer, 1,4 m (gutmütig)"), ("Sorgenkind-960", "Sorgenkind, 0,96 m (voller Fehler)"),
                     ("Nurfluegler-1200", "Nurflügler, 1,2 m")):
            pf = os.path.join(self.beispiele, n + ".stp")
            if os.path.isfile(pf):
                m.addAction(t, lambda x=pf: self.lade(x, merken=False))
        self.k_bsp.setMenu(m)
        k.dazu(self.k_bsp)
        self.info = k.dazu(Werteliste([("b", "Spannweite"), ("l", "Länge"), ("h", "Höhe"), ("n", "Körper")]))
        self.massstab = self._zahl(0.001, 1000, 1.0, 3)
        self.massstab.setToolTip("Faktor auf die Maße der Datei, z. B. 0,1 für ein 1:10-Modell eines großen Flugzeugs")
        self.massstab.valueChanged.connect(self._lage_neu)
        k.dazu(reihe(text("Maßstabsfaktor", umbruch=False), None, self.massstab))
        lay.addWidget(k)
        # 2 Lage
        k = Karte("2 · Vorne und unten festlegen")
        k.dazu(text("Die Nase muss zum Pfeil VORNE zeigen, die Unterseite zum Pfeil UNTEN."))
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
        # 3 Gewicht
        k = Karte("3 · Gewicht")
        self.gewicht = self._zahl(0, 1_000_000, 0, 0, leer="Gewicht eingeben")
        self.gewicht.valueChanged.connect(self._eingabe)
        self.einheit = QComboBox()
        self.einheit.addItems(["g", "kg"])
        self.einheit.setFixedWidth(64)
        self.einheit.currentTextChanged.connect(self._einheit)
        k.dazu(reihe((self.gewicht, 1), self.einheit))
        k.dazu(text("Flugfertig mit Akku und Motor, ohne Nutzlast."))
        lay.addWidget(k)
        # Weitere Angaben
        k = Karte("Weitere Angaben (freiwillig)", klappbar=True, offen=False)
        self.v_vor = self._zahl(0, 2000, 0, 0, "km/h", "selbst bestimmen")
        self.sp_vor = self._zahl(0, 100000, 0, 0, "mm", "empfohlen")
        self.sp_vor.setToolTip("Schwerpunkt, gemessen von der Nasenspitze nach hinten")
        self.schub = self._zahl(0, 1_000_000, 0, 1, "N", "unbekannt")
        self.schub.setToolTip("Standschub des Antriebs. 1 kg Schub = 9,8 N")
        self.hoehe = self._zahl(0, 9000, 0, 0, "m")
        self.temp = self._zahl(-40, 50, 15, 0, "°C")
        for n, q in (("Geschwindigkeit", self.v_vor), ("Schwerpunkt ab Nase", self.sp_vor), ("Standschub", self.schub),
                     ("Höhe über Meer", self.hoehe), ("Temperatur", self.temp)):
            q.setFixedWidth(150)
            q.valueChanged.connect(self._eingabe)
            k.dazu(reihe(text(n, umbruch=False), None, q))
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
        self.winkel = self._zahl(-11, 25, -11, 1, "°", "wie im Reiseflug")
        self.winkel.setToolTip("Anstellwinkel der 3D-Simulation. Hohe Werte zeigen den Strömungsabriss.")
        k.dazu(reihe(text("Anstellwinkel", umbruch=False), (self.winkel, 1)))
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
        for n, d in (("Modell einfarbig", "modell"), ("Druck", "druck"), ("Ablösung", "abloesung"), ("Abriss-Auslastung", "reserve")):
            self.art.addItem(n, d)
        self.art.setMinimumWidth(125)
        self.art.currentIndexChanged.connect(self._art_geaendert)
        self.schalter = {}
        self.art.setToolTip("Einfärbung der Oberfläche")
        leiste = [self.art]
        for n, t, tip in (("partikel", "Partikel", "Rauchteilchen, die mit der Strömung treiben"),
                          ("linien", "Stromlinien", "Wege der Luft um das Modell"),
                          ("wirbel", "Wirbel", "Wirbelkerne, z. B. Randwirbel an den Flügelspitzen"),
                          ("schnitt", "Schnitt", "Geschwindigkeit in einer verschiebbaren Ebene")):
            q = QToolButton()
            q.setText(t)
            q.setToolTip(tip)
            q.setCheckable(True)
            q.setChecked(n == "partikel")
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
        bild = QToolButton()
        bild.setText("Bild …")
        bild.setToolTip("3D-Ansicht als PNG speichern")
        bild.clicked.connect(self._bild)
        leiste += [None, blick, bild]
        v.addLayout(reihe(*leiste, abstand=6))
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
        self.sl_tempo.setFixedWidth(110)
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
        self.dia = neue_diagramme()
        for i, d in enumerate(self.dia.values()):
            k = Karte()
            k.dazu(d)
            g.addWidget(k, i // 2, i % 2)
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
        v.addWidget(text(bericht.GRENZEN))
        self.reiter.addTab(w, "Kennwerte")
        return self.reiter

    def _rechts(self):
        s, lay = self._rollbar(322)
        k = Karte("Ergebnis")
        self.urteil = k.dazu(text("Noch keine Analyse", "Urteil"))
        self.kurz = k.dazu(text("Modell laden, vorne und unten festlegen, Gewicht eingeben und die Analyse starten."))
        g = QGridLayout()
        g.setSpacing(7)
        self.kach = {}
        for i, (n, t) in enumerate((("last", "Nutzlast empfohlen"), ("lastmax", "Nutzlast höchstens"), ("vmin", "Mindestgeschwindigkeit"),
                                    ("vreise", "Reisegeschwindigkeit"), ("sp", "Schwerpunkt ab Nase"), ("gz", "Gleitzahl"))):
            self.kach[n] = Kachel(t)
            g.addWidget(self.kach[n], i // 2, i % 2)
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
        for q in (self.k_vorne, self.k_unten, self.vorne, self.unten, self.massstab, self.ablage, self.k_bsp):
            q.setEnabled(not laeuft and (da or q in (self.ablage, self.k_bsp)))
        self.k_start.setEnabled(da and not laeuft and self.gewicht.value() > 0)
        self.k_start.setToolTip("" if da and self.gewicht.value() > 0 else
                                "Erst eine STEP-Datei laden" if not da else "Erst das Gewicht eingeben")
        for q in (self.balken, self.lauf, self.k_stopp):
            q.setVisible(laeuft)
        for q in (self.k_pdf, self.k_csv):
            q.setEnabled(self.bew is not None and not laeuft)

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

    def _eingabe(self, *_):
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

    def _fehler(self, t):
        self.status.setText(t or "Abgebrochen")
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

        def aufgabe(a):
            a.melde(0.2, "STEP-Datei wird gelesen")
            m = step_lader.lade_im_prozess(pfad, a.abbruch)
            a.melde(0.85, "Lage wird erkannt")
            return m, geometrie.lage_vorschlagen(m)
        self._starte(aufgabe, self._geladen, "STEP-Datei wird gelesen")

    def _geladen(self, r):
        self.roh, (vorne, unten) = r
        self._ergebnis_weg()
        self._still = True
        self.vorne.setCurrentText(vorne)
        self.unten.setCurrentText(unten)
        self._still = False
        self.vorschlag.setText("Lage automatisch erkannt. Bitte im Bild prüfen.")
        self.vorschlag.show()
        n = os.path.basename(self.pfad)
        self._chip(self.chip_modell, n, "ChipAktiv")
        self.ablage.titel.setText(n)
        self.ablage.unter.setText("andere Datei: hierher ziehen oder klicken")
        self.status.setText(f"{n} geladen")
        self.reiter.setCurrentIndex(0)
        self._lage_neu()

    def _lage_neu(self, *_):
        """Modell nach geänderter Lage oder geändertem Maßstab neu zeigen."""
        if self.roh is None or self._still:
            return
        R = geometrie.drehmatrix(geometrie.ACHSEN[self.vorne.currentText()], geometrie.ACHSEN[self.unten.currentText()])
        t = self.roh.dreiecke @ R.T * 0.001 * self.massstab.value()
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        self.R = R
        self._ergebnis_weg()
        self.ansicht.modell_setzen(t + np.array([-lo[0], -(lo[1] + hi[1]) / 2, 0]))
        d = hi - lo
        for k, w in (("b", laenge(d[1])), ("l", laenge(d[0])), ("h", laenge(d[2])), ("n", str(max(self.roh.anzahl_koerper, 1)))):
            self.info.setze(k, w)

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
        self._lage_neu()

    def _waehlen(self, wer, an):
        if an:
            (self.k_unten if wer == "vorne" else self.k_vorne).setChecked(False)
            self.status.setText("Im 3D-Bild auf die Nase klicken" if wer == "vorne" else "Im 3D-Bild auf die Unterseite klicken")
        self.ansicht.waehlen = self.k_vorne.isChecked() or self.k_unten.isChecked()

    def _gewaehlt(self, p, n):
        """Angeklickte Stelle in eine Achsrichtung der Datei übersetzen."""
        a = self.ansicht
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
        return aero.Vorgaben(m, self.v_vor.value() / 3.6 or None, self.sp_vor.value() / 1000 or None,
                             self.schub.value() or None, self.hoehe.value(), self.temp.value())

    def analyse(self):
        if self.arbeit or self.roh is None:
            return
        g = self.genau.currentData()
        self.einst.setValue("genau", g)
        zellen = simulation.QUALITAET.get(g)
        vor = self.vorgaben()
        winkel = None if self.winkel.value() <= -11 else self.winkel.value()
        roh, vorne, unten, ma, alt = self.roh, self.vorne.currentText(), self.unten.currentText(), self.massstab.value(), self.fz
        self._ergebnis_weg(geometrie_behalten=True)

        def aufgabe(a):
            teil = 0.12 if zellen else 1.0
            fz = alt or geometrie.analysiere(roh, vorne, unten, ma, lambda x, t: a.melde(0.5 * teil * x, t))
            e = aero.rechne(fz, vor, lambda x, t: a.melde(teil * (0.5 + 0.5 * x), t))
            a.zwischen.emit("beiwerte", (fz, e, bewertung.bewerte(e)))
            if not zellen:
                return fz, e, bewertung.bewerte(e), None, None
            al = e.alpha_reise if winkel is None else winkel
            s = simulation.simuliere(e, al, zellen, None, lambda x, t: a.melde(0.12 + 0.88 * x, t), a.abbruch,
                                     lambda sim: a.zwischen.emit("live", sim.momentan()))
            abl = oberflaeche.ablose_auswertung(fz, s)
            return fz, e, bewertung.bewerte(e, s, abl if winkel is None else None), s, abl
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
            self.ansicht.live(d)
            self._legenden()

    def _analysiert(self, r):
        self.fz, self.erg, self.bew, self.sim, self.abl = r
        self._ergebnis_zeigen()
        if self.sim is not None:
            if self.art.currentData() == "modell":
                self.art.blockSignals(True)
                self.art.setCurrentIndex(1)
                self.art.blockSignals(False)
            self.ansicht.oberfl_art = self.art.currentData()
            self.ansicht.feld_setzen(self.fz, self.erg, self.sim)
            self._schnitt()
        self._art_geaendert()
        self._tempo()
        self._chip(self.chip_status, "Ergebnis", "ChipAktiv")
        self.status.setText("Analyse fertig")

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
        self.kurz.setText("Vorne und unten prüfen, Gewicht eingeben und die Analyse starten.")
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
        self.kach["vmin"].setze(tempo(e.v_min), f"Abriss bei {z(e.alpha_warn, 1)}°")
        self.kach["vreise"].setze(tempo(e.v_reise), f"Schubbedarf {z(e.schub_reise, 2)} N")
        self.kach["sp"].setze(laenge(e.x_sp_empf), f"erlaubt {laenge(e.x_sp_vorn)} bis {laenge(e.x_sp_hinten)}")
        self.kach["gz"].setze(z(e.gleitzahl, 1), f"bei {tempo(e.v_gleit)}")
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
        self.ansicht.punkte_zeigen(e.x_sp, e.x_np, float(self.fz.schwerpunkt_cad[2]))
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
        if art != "modell" and self.leg is None and self.ansicht.modell is not None:
            self.status.setText("Diese Einfärbung steht nach der Analyse bereit.")
        self._legenden()

    def _legenden(self):
        leg = getattr(self, "leg", None) if self.erg is not None else None
        self.leg_ober.setze(*(leg or ("", None, None)))
        an = self.ansicht.film is not None and any(self.schalter[k].isChecked() for k in ("partikel", "linien", "schnitt"))
        v = self.erg.v_reise if self.erg else 0
        self.leg_tempo.setze("Luftgeschwindigkeit" if an else "", theme.SKALA_TEMPO,
                             [(0, z(0.4 * v * 3.6, 0)), (0.5, z(v * 3.6, 0)), (1, tempo(1.6 * v))])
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
        n = {"laengs": "links der Mitte" if a.schnitt_lage < 0 else "rechts der Mitte", "quer": "hinter der Nase",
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
        doc.setHtml(bericht.als_html(self.erg, self.bew, self.sim, namen))
        w = QPdfWriter(pfad)
        w.setTitle(f"Strömungsanalyse {self.fz.name}")
        w.setCreator(f"{APP_NAME} v{__version__}")
        w.setResolution(96)
        w.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait, QMarginsF(16, 14, 16, 14),
                                    QPageLayout.Unit.Millimeter))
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
