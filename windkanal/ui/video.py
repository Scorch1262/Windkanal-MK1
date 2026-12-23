"""Videoaufnahme der Animation als MP4 oder MOV (H.264, mit jedem üblichen Abspielprogramm lesbar)."""
from __future__ import annotations

import fractions
import os

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QVBoxLayout

from ..kern.bewertung import z
from . import theme
from .ansicht3d import NACHLAUF
from .bausteine import legende_malen, text

BILDER_JE_S = 30
GROESSEN = (("Full HD (1920 × 1080)", (1920, 1080)), ("HD (1280 × 720)", (1280, 720)), ("WQHD (2560 × 1440)", (2560, 1440)),
            ("Hochformat (1080 × 1920)", (1080, 1920)))
LAENGEN = (5, 10, 15, 20, 30, 60)
STARTTEMPO = (("halbe Geschwindigkeit", 0.5), ("Echtzeit", 1.0), ("viertel Geschwindigkeit", 0.25), ("Zehntel-Geschwindigkeit", 0.1))


class Schreiber:
    """Schreibt RGB-Bilder in eine Videodatei. Die Endung bestimmt den Behälter (.mp4 oder .mov)."""

    def __init__(self, pfad, breite, hoehe, rate=BILDER_JE_S):
        import av
        self.av = av
        self.datei = av.open(pfad, "w", options={"movflags": "faststart"})
        s = self.spur = self.datei.add_stream("libx264", rate=fractions.Fraction(rate))
        s.width, s.height, s.pix_fmt = breite, hoehe, "yuv420p"
        s.options = {"crf": "18", "preset": "medium"}
        c = s.codec_context                                    # Farbraum BT.709 eintragen, sonst wirken die Farben im Player anders
        c.color_primaries = c.color_trc = c.colorspace = 1
        c.color_range = 1

    def bild(self, a: np.ndarray, art="bgra"):
        f = self.av.VideoFrame.from_ndarray(a, format=art)
        f = f.reformat(format="yuv420p", src_colorspace="ITU709", dst_colorspace="ITU709", src_color_range="JPEG", dst_color_range="MPEG")
        f.color_primaries = f.color_trc = 1
        for p in self.spur.encode(f):
            self.datei.mux(p)

    def fertig(self):
        for p in self.spur.encode():
            self.datei.mux(p)
        self.datei.close()


def beschriften(a: np.ndarray, titel, legenden, mass, groesse=None) -> np.ndarray:
    """Malt Titel und Farblegenden auf ein RGB-Bild. Liefert BGRA, auf Wunsch in der Größe (Breite, Höhe)."""
    h, b = a.shape[:2]
    a = np.ascontiguousarray(a)
    q = QImage(a.data, b, h, 3 * b, QImage.Format.Format_RGB888).convertToFormat(QImage.Format.Format_RGB32)
    if groesse and (b, h) != tuple(groesse):                # manche Systeme liefern feiner aufgelöste Bilder als bestellt
        b, h = groesse
        q = q.scaled(b, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    legenden = [x for x in legenden if x]
    if titel or legenden:
        p = QPainter(q)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(theme.SCHRIFT)
        zeilen = titel.split("\n") if titel else []
        rand, y = 22 * mass, 18 * mass
        for i, t in enumerate(zeilen):
            f.setPixelSize(max(int((18 if i == 0 else 15) * mass), 6))
            f.setBold(i == 0)
            p.setFont(f)
            hoch = p.fontMetrics().height()
            for dx, dy, fa in ((1.2, 1.2, "#0B0E12"), (0, 0, theme.TEXT)):        # Schatten für hellen Hintergrund
                p.setPen(QColor(fa))
                p.drawText(QRectF(rand + dx * mass, y + dy * mass, b - 2 * rand, hoch), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, t)
            y += hoch * 1.15
        if legenden:
            f.setBold(False)
            f.setPixelSize(max(int(11.5 * mass), 6))
            p.setFont(f)
            breit = min(300 * mass, (b - 2 * rand - 16 * mass * (len(legenden) - 1)) / len(legenden))
            hoch = 40 * mass
            ges = breit * len(legenden) + 16 * mass * (len(legenden) - 1)
            x, u = b - rand - ges, h - rand - hoch
            p.setPen(Qt.PenStyle.NoPen)
            c = QColor(theme.FELD)
            c.setAlphaF(0.72)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x - 10 * mass, u - 8 * mass, ges + 20 * mass, hoch + 14 * mass), 8 * mass, 8 * mass)
            for leg in legenden:
                legende_malen(p, QRectF(x, u, breit, hoch), leg, mass)
                x += breit + 16 * mass
        p.end()
    # kopieren, weil Qt den Speicher des Bildes beim Verlassen der Funktion freigibt
    return np.frombuffer(q.constBits(), np.uint8).reshape(h, q.bytesPerLine() // 4, 4)[:, :b].copy()


def aufnehmen(ansicht, pfad, groesse, sekunden, starttempo=0.5, drehen=False, beschriftung=True, legenden=(), melde=None, abbruch=None) -> bool:
    """Nimmt die Animation der Ansicht auf. Gerechnet wird Bild für Bild, das Video läuft daher immer flüssig.

    Beim Zustand „Start“ zählt die Flugbahn statt ``sekunden``. Liefert False, wenn abgebrochen wurde (die Datei wird gelöscht).
    """
    lief = ansicht.uhr.isActive()
    ansicht.uhr.stop()
    a = schreiber = None
    fertig = False
    teil = os.path.splitext(pfad)
    neben = f"{teil[0]}.teil{teil[1]}"                          # erst nach dem letzten Bild unter dem richtigen Namen ablegen
    try:
        a = ansicht.kopie(*groesse)
        st = a.film.start
        if st is not None:
            a.tempo = 0.7 * starttempo
            sekunden = st.t[-1] / starttempo + NACHLAUF
        n = max(int(round(sekunden * BILDER_JE_S)), 2)
        a.laeuft = True
        a.flugzeit = a.bild_alt = 0.0
        if st is None:
            for _ in range(14):                                 # die Schweife der Partikel sollen im ersten Bild schon da sein
                a.weiter(1 / BILDER_JE_S)
        a.zeichne()
        schreiber = Schreiber(neben, *groesse)
        for i in range(n):
            a.weiter(1 / BILDER_JE_S)
            if drehen:
                a.drehen(360 / max(n, 12 * BILDER_JE_S))
            schreiber.bild(beschriften(a.pixel(), a.titeltext if beschriftung else "", legenden if beschriftung else (), a.mass, groesse))
            if melde:
                melde(i + 1, n)
            if abbruch and abbruch():
                return False
        schreiber.fertig()
        schreiber = None
        os.replace(neben, pfad)
        fertig = True
        return True
    finally:
        if schreiber is not None:
            try:
                schreiber.datei.close()
            except Exception:  # noqa: BLE001
                pass
        if not fertig and os.path.exists(neben):
            os.remove(neben)
        if a is not None:
            a.schliessen()
        if lief:
            ansicht.uhr.start()


class VideoFenster(QDialog):
    """Fragt Länge, Größe und Kamerafahrt der Aufnahme ab."""

    def __init__(self, eltern, start, einst):
        super().__init__(eltern)
        self.setWindowTitle("Video aufnehmen")
        self.start = start
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(12)
        v.addWidget(text("Aufgenommen wird die Animation so, wie sie jetzt eingestellt ist: Blickwinkel, Einfärbung und eingeschaltete Darstellungen."))
        g = QGridLayout()
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(9)
        self.laenge, self.groesse, self.art = QComboBox(), QComboBox(), QComboBox()
        if start is not None:
            for n, w in STARTTEMPO:
                self.laenge.addItem(f"{n} ({z(start.t[-1] / w + NACHLAUF, 0)} s)", w)
        else:
            for s in LAENGEN:
                self.laenge.addItem(f"{s} Sekunden", s)
            self.laenge.setCurrentIndex(1)
        for n, w in GROESSEN:
            self.groesse.addItem(n, w)
        self.art.addItem("MP4 (für fast alles geeignet)", ".mp4")
        self.art.addItem("MOV (für Apple-Programme)", ".mov")
        self.dreh = QCheckBox("Kamera langsam um das Modell fahren")
        self.beschr = QCheckBox("Flugzustand und Farbskalen einblenden")
        self.beschr.setChecked(True)
        for i, (n, q) in enumerate((("Tempo des Starts" if start is not None else "Länge", self.laenge), ("Größe", self.groesse), ("Format", self.art))):
            g.addWidget(text(n, umbruch=False), i, 0)
            g.addWidget(q, i, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        v.addWidget(self.dreh)
        v.addWidget(self.beschr)
        self.einst = einst
        for q, k in ((self.groesse, "video_groesse"), (self.art, "video_art")):
            i = q.findText(str(einst.value(k, "")))
            q.setCurrentIndex(max(i, 0))
        b = QDialogButtonBox()
        ok = b.addButton("Speichern unter …", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setObjectName("Primaer")
        b.addButton("Abbrechen", QDialogButtonBox.ButtonRole.RejectRole)
        b.accepted.connect(self._weiter)
        b.rejected.connect(self.reject)
        v.addWidget(b)
        self.setMinimumWidth(440)
        theme.dunkle_titelleiste(self)

    def _weiter(self):
        self.einst.setValue("video_groesse", self.groesse.currentText())
        self.einst.setValue("video_art", self.art.currentText())
        self.accept()

    def werte(self) -> dict:
        w = self.laenge.currentData()
        return dict(groesse=self.groesse.currentData(), sekunden=10 if self.start is not None else w, starttempo=w if self.start is not None else 0.5,
                    drehen=self.dreh.isChecked(), beschriftung=self.beschr.isChecked())
