"""Kleine Bausteine im Dashboard-Design: Karten, Kacheln, Zeilen, Farblegende."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout,
                               QWidget)

from . import theme


def text(inhalt="", stil="Gedaempft", umbruch=True) -> QLabel:
    q = QLabel(inhalt)
    q.setObjectName(stil)
    q.setWordWrap(umbruch)
    return q


class Karte(QFrame):
    """Karte mit Titel; auf Wunsch einklappbar."""

    def __init__(self, titel="", klappbar=False, offen=True):
        super().__init__()
        self.setObjectName("Karte")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(7)
        self._titel = titel.upper()
        self.innen = QWidget()
        self.lay = QVBoxLayout(self.innen)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(7)
        if klappbar:
            self.knopf = QToolButton()
            self.knopf.setObjectName("KartenKnopf")
            self.knopf.setCheckable(True)
            self.knopf.setChecked(offen)
            self.knopf.setCursor(Qt.CursorShape.PointingHandCursor)
            self.knopf.toggled.connect(self._klappen)
            lay.addWidget(self.knopf)
            self._klappen(offen)
        elif titel:
            lay.addWidget(text(self._titel, "KartenTitel", False))
        lay.addWidget(self.innen)

    def _klappen(self, an):
        self.knopf.setText(("▾  " if an else "▸  ") + self._titel)
        self.innen.setVisible(an)

    def dazu(self, w):
        if isinstance(w, QWidget):
            self.lay.addWidget(w)
        else:
            self.lay.addLayout(w)
        return w


def reihe(*teile, abstand=8):
    h = QHBoxLayout()
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(abstand)
    for t in teile:
        if t is None:
            h.addStretch(1)
        elif isinstance(t, tuple):
            h.addWidget(t[0], t[1])
        else:
            h.addWidget(t)
    return h


class Werteliste(QWidget):
    """Zweispaltige Liste Bezeichnung -> Wert."""

    def __init__(self, zeilen):
        super().__init__()
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        self.werte = {}
        for r, (k, t) in enumerate(zeilen):
            w = QLabel("–")
            w.setObjectName("Wert")
            w.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            g.addWidget(text(t, umbruch=False), r, 0)
            g.addWidget(w, r, 1)
            self.werte[k] = w
        g.setColumnStretch(1, 1)

    def setze(self, k, t):
        self.werte[k].setText(t)


class Kachel(QFrame):
    """Kennzahl mit Bezeichnung und Zusatz."""

    def __init__(self, titel):
        super().__init__()
        self.setObjectName("Kachel")
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 7, 10, 7)
        v.setSpacing(1)
        self.wert = text("–", "KachelWert", False)
        self.zusatz = text("", "KachelTitel")
        v.addWidget(text(titel, "KachelTitel", False))
        v.addWidget(self.wert)
        v.addWidget(self.zusatz)

    def setze(self, wert, zusatz="", farbe=None):
        self.wert.setText(wert)
        self.wert.setStyleSheet(f"color: {farbe};" if farbe else "")
        self.zusatz.setText(zusatz)
        self.zusatz.setVisible(bool(zusatz))


class Zeile(QFrame):
    """Statuszeile mit Zeichen, Titel, Wert und Erklärung; optional anklickbar."""

    geklickt = Signal()

    def __init__(self, zeichen, farbe, titel, wert, erklaerung, klickbar=False):
        super().__init__()
        self.setObjectName("Zeile")
        self.setProperty("klickbar", klickbar)
        self.klickbar = klickbar
        if klickbar:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip("Anklicken, um die Stelle in der 3D-Ansicht zu zeigen")
        g = QGridLayout(self)
        g.setContentsMargins(4, 5, 4, 5)
        g.setHorizontalSpacing(9)
        g.setVerticalSpacing(2)
        m = QLabel(zeichen)
        m.setFixedSize(20, 20)
        m.setAlignment(Qt.AlignmentFlag.AlignCenter)
        m.setStyleSheet(f"background: {farbe}; color: {theme.DUNKEL_SCHRIFT}; border-radius: 10px; font-weight: 700; "
                        "font-size: 9pt;")
        g.addWidget(m, 0, 0, Qt.AlignmentFlag.AlignTop)
        t = text(titel, "ZeilenTitel")
        g.addWidget(t, 0, 1)
        if wert:
            w = text(wert, "Gedaempft", False)
            g.addWidget(w, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        e = text(erklaerung)
        e.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        g.addWidget(e, 1, 1, 1, 2)
        g.setColumnStretch(1, 1)

    def mouseReleaseEvent(self, ev):
        if self.klickbar and self.rect().contains(ev.position().toPoint()):
            self.geklickt.emit()


class Ablage(QFrame):
    """Feld zum Hineinziehen der STEP-Datei."""

    geklickt = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("Ablage")
        self.setProperty("aktiv", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 14, 12, 14)
        v.setSpacing(3)
        self.titel = text("STEP-Datei hierher ziehen", "Wert")
        self.titel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.unter = text("oder klicken zum Öffnen (.stp, .step)")
        self.unter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.titel)
        v.addWidget(self.unter)

    def aktiv(self, an):
        self.setProperty("aktiv", an)
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, ev):
        self.geklickt.emit()


class Farblegende(QWidget):
    """Farbbalken mit Beschriftung für die 3D-Ansicht."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(38)
        self.setMinimumWidth(150)
        self.eintrag = None

    def setze(self, titel, skala, marken):
        """marken: Liste (Lage 0..1, Text)."""
        self.eintrag = (titel, skala, marken) if titel else None
        self.update()

    def paintEvent(self, _):
        if not self.eintrag:
            return
        titel, skala, marken = self.eintrag
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = p.font()
        f.setPointSizeF(8)
        p.setFont(f)
        b = 10
        titel_b = p.fontMetrics().horizontalAdvance(titel)
        p.setPen(QColor(theme.TEXT_GEDAEMPFT))
        p.drawText(QRectF((self.width() - titel_b) / 2, 0, titel_b + 4, 13), Qt.AlignmentFlag.AlignVCenter, titel)
        r = QRectF(b, 15, self.width() - 2 * b, 7)
        g = QLinearGradient(r.left(), 0, r.right(), 0)
        for s, c in skala:
            g.setColorAt(s, QColor(c))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(g)
        p.drawRoundedRect(r, 3, 3)
        p.setPen(QColor(theme.TEXT_GEDAEMPFT))
        for s, t in marken:
            x = r.left() + s * r.width()
            w = p.fontMetrics().horizontalAdvance(t)
            p.drawText(QRectF(min(max(x - w / 2, 0), self.width() - w - 1), 23, w + 2, 15), 0, t)
