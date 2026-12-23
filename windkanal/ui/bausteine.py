"""Kleine Bausteine im Dashboard-Design: Karten, Kacheln, Zeilen, Farblegende."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import (QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget)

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


class Umbruchleiste(QLayout):
    """Reihe von Knöpfen, die bei schmalem Fenster in die nächste Zeile umbricht."""

    def __init__(self, *teile, abstand=5):
        super().__init__()
        self.abstand, self.eintraege = abstand, []
        self.setContentsMargins(0, 0, 0, 0)
        for t in teile:
            self.addWidget(t)

    def addItem(self, e):
        self.eintraege.append(e)

    def count(self):
        return len(self.eintraege)

    def itemAt(self, i):
        return self.eintraege[i] if 0 <= i < len(self.eintraege) else None

    def takeAt(self, i):
        return self.eintraege.pop(i) if 0 <= i < len(self.eintraege) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, breite):
        return self._legen(QRect(0, 0, breite, 0), False)

    def setGeometry(self, r):
        super().setGeometry(r)
        self._legen(r, True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        g = QSize()
        for e in self.eintraege:
            g = g.expandedTo(e.minimumSize())
        return g

    def _legen(self, r, setzen):
        x, y, hoch = r.x(), r.y(), 0
        for e in self.eintraege:
            g = e.sizeHint()
            if x + g.width() > r.right() + 1 and hoch:
                x, y, hoch = r.x(), y + hoch + self.abstand, 0
            if setzen:
                e.setGeometry(QRect(QPoint(x, y), g))
            x += g.width() + self.abstand
            hoch = max(hoch, g.height())
        return y + hoch - r.y()


class Werteliste(QWidget):
    """Zweispaltige Liste Bezeichnung -> Wert."""

    def __init__(self, zeilen):
        super().__init__()
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        self.werte, self.namen = {}, {}
        for r, (k, t) in enumerate(zeilen):
            w = QLabel("–")
            w.setObjectName("Wert")
            w.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.namen[k] = text(t, umbruch=False)
            g.addWidget(self.namen[k], r, 0)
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
        self.titel = text(titel, "KachelTitel", False)
        v.addWidget(self.titel)
        v.addWidget(self.wert)
        v.addWidget(self.zusatz)

    def setze(self, wert, zusatz="", farbe=None):
        self.wert.setText(wert)
        self.wert.setStyleSheet(f"color: {farbe};" if farbe else "")
        self.zusatz.setText(zusatz)
        self.zusatz.setVisible(bool(zusatz))


class Umschalter(QWidget):
    """Zwei oder mehr Knöpfe, von denen genau einer aktiv ist."""

    geaendert = Signal(str)

    def __init__(self, eintraege):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        self.gruppe = QButtonGroup(self)
        self.knoepfe = {}
        for k, t, tip in eintraege:
            q = QPushButton(t)
            q.setCheckable(True)
            q.setToolTip(tip)
            q.clicked.connect(lambda _=False, k=k: self.geaendert.emit(k))
            self.gruppe.addButton(q)
            h.addWidget(q, 1)
            self.knoepfe[k] = q

    def setze(self, k):
        self.knoepfe[k].setChecked(True)

    def wert(self) -> str:
        return next((k for k, q in self.knoepfe.items() if q.isChecked()), "")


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
                        f"font-size: {9 * theme.PT:g}pt;")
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


def legende_malen(p: QPainter, r: QRectF, eintrag, mass=1.0):
    """Farbbalken mit Titel und Beschriftung in das Rechteck r. eintrag: (Titel, Skala, [(Lage 0..1, Text)])."""
    titel, skala, marken = eintrag
    fm = p.fontMetrics()
    titel_b = fm.horizontalAdvance(titel)
    p.setPen(QColor(theme.TEXT_GEDAEMPFT))
    p.drawText(QRectF(r.center().x() - titel_b / 2, r.top(), titel_b + 4, 13 * mass), Qt.AlignmentFlag.AlignVCenter, titel)
    b = 10 * mass
    q = QRectF(r.left() + b, r.top() + 15 * mass, r.width() - 2 * b, 7 * mass)
    g = QLinearGradient(q.left(), 0, q.right(), 0)
    for s, c in skala:
        g.setColorAt(s, QColor(c))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(q, 3 * mass, 3 * mass)
    p.setPen(QColor(theme.TEXT_GEDAEMPFT))
    belegt = []
    for s, t in sorted(marken, key=lambda m: min(m[0], 1 - m[0])):              # Enden zuerst, die Mitte nur bei Platz
        w = fm.horizontalAdvance(t)
        x = min(max(q.left() + s * q.width() - w / 2, r.left()), r.right() - w - 1)
        if any(x < e + 5 * mass and x + w > a - 5 * mass for a, e in belegt):
            continue
        belegt.append((x, x + w))
        p.drawText(QRectF(x, r.top() + 23 * mass, w + 2, 15 * mass), 0, t)


class Farblegende(QWidget):
    """Farbbalken mit Beschriftung für die 3D-Ansicht."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(38)
        self.setMinimumWidth(120)
        self.eintrag = None

    def setze(self, titel, skala, marken):
        """marken: Liste (Lage 0..1, Text)."""
        self.eintrag = (titel, skala, marken) if titel else None
        self.update()

    def paintEvent(self, _):
        if not self.eintrag:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = p.font()
        f.setPointSizeF(8 * theme.PT)
        p.setFont(f)
        legende_malen(p, QRectF(self.rect()), self.eintrag)
