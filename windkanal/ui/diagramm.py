"""Diagramme im Dashboard-Design (Qt-Malfläche, mit Fadenkreuz und Werteanzeige)."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..kern.bewertung import z
from . import theme


def teilung(a, b, n=5):
    """Runde Achsenteilung."""
    if b - a <= 0:
        b = a + 1
    roh = (b - a) / n
    p = 10 ** math.floor(math.log10(roh))
    s = next(k * p for k in (1, 2, 2.5, 5, 10) if k * p >= roh * 0.999)
    w = np.arange(math.ceil(a / s - 1e-9), math.floor(b / s + 1e-9) + 1) * s
    st = max(0, -math.floor(math.log10(s) + 1e-9) + (1 if abs(s / 10 ** math.floor(math.log10(s) + 1e-9) - 2.5) < 1e-6 else 0))
    return w, st


class Diagramm(QWidget):
    """Linien- oder Balkendiagramm. Eine y-Achse, höchstens zwei Reihen."""

    def __init__(self, titel, xname="", yname="", xeinheit="", yeinheit=""):
        super().__init__()
        self.titel, self.xname, self.yname = titel, xname, yname
        self.xe, self.ye = xeinheit, yeinheit
        self.reihen, self.punkte, self.linien, self.balken = [], [], [], None
        self.xlim = self.ylim = None
        self.maus = None
        self.stellen = (1, 2)
        self.leer = ""
        self.setMouseTracking(True)
        self.setMinimumSize(300, 230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def leeren(self):
        self.reihen, self.punkte, self.linien, self.balken, self.leer = [], [], [], None, ""
        self.update()

    def linie(self, x, y, name, farbe=theme.REIHE_1):
        self.reihen.append((np.asarray(x, float), np.asarray(y, float), name, farbe))

    def punkt(self, x, y, name, lage=""):
        """lage: "oben" oder "unten" setzt die Beschriftung mittig über oder unter den Punkt, sonst daneben."""
        self.punkte.append((float(x), float(y), name, lage))

    def senkrechte(self, x, name):
        self.linien.append((float(x), name))

    # --------------------------------------------------------------------- Zeichnen
    def paintEvent(self, _):
        p = QPainter(self)
        self.zeichne(p, QRectF(self.rect()))

    def zeichne(self, p: QPainter, r: QRectF, maus=True):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(theme.SCHRIFT)
        f.setPointSizeF(9.5 * theme.PT)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(r.left() + 2, r.top(), r.width(), 20), Qt.AlignmentFlag.AlignVCenter, self.titel)
        f.setBold(False)
        f.setPointSizeF(8 * theme.PT)
        p.setFont(f)
        if self.balken is not None:
            self._balken_zeichnen(p, r)
            return
        if not self.reihen:
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.leer or "Noch keine Analyse")
            return
        fm = p.fontMetrics()
        oben = r.top() + 24
        if len(self.reihen) > 1:                       # Legende nur bei zwei Reihen
            x = r.left() + 2
            for _, _, name, farbe in self.reihen:
                p.setPen(QPen(QColor(farbe), 2))
                p.drawLine(QPointF(x, oben + 8), QPointF(x + 14, oben + 8))
                p.setPen(QColor(theme.TEXT_GEDAEMPFT))
                p.drawText(QPointF(x + 19, oben + 12), name)
                x += 19 + fm.horizontalAdvance(name) + 16
            oben += 24
        x0, x1 = self.xlim or (min(a.min() for a, *_ in self.reihen), max(a.max() for a, *_ in self.reihen))
        y0, y1 = self.ylim or (min(np.nanmin(b) for _, b, *_ in self.reihen), max(np.nanmax(b) for _, b, *_ in self.reihen))
        if not self.ylim:
            d = (y1 - y0) or 1
            y0, y1 = (0 if 0 <= y0 < 0.4 * y1 else y0 - 0.05 * d), y1 + 0.17 * d
        ty, sty = teilung(y0, y1, 5)
        breit = max(fm.horizontalAdvance(z(t, sty)) for t in ty) + 8
        a = QRectF(r.left() + breit, oben + 14, r.width() - breit - 10, r.bottom() - oben - 14 - 34)
        X = lambda v: a.left() + (v - x0) / (x1 - x0) * a.width()          # noqa: E731
        Y = lambda v: a.bottom() - (v - y0) / (y1 - y0) * a.height()       # noqa: E731
        p.setPen(QColor(theme.TEXT_GEDAEMPFT))
        p.drawText(QPointF(r.left() + 2, oben + 8), self.yname + (f" [{self.ye}]" if self.ye else ""))
        for t in ty:
            p.setPen(QPen(QColor(theme.LINIE), 1))
            p.drawLine(QPointF(a.left(), Y(t)), QPointF(a.right(), Y(t)))
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(QRectF(r.left(), Y(t) - 8, breit - 6, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, z(t, sty))
        tx, stx = teilung(x0, x1, max(3, int(a.width() / 48)))
        for t in tx:
            p.drawText(QRectF(X(t) - 30, a.bottom() + 4, 60, 14), Qt.AlignmentFlag.AlignHCenter, z(t, stx))
        p.drawText(QRectF(a.left(), a.bottom() + 18, a.width(), 15), Qt.AlignmentFlag.AlignHCenter,
                   self.xname + (f" [{self.xe}]" if self.xe else ""))
        # Bezugslinien
        belegt = []
        for v, name in sorted(self.linien):
            if not x0 <= v <= x1:
                continue
            p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(X(v), a.top()), QPointF(X(v), a.bottom()))
            w = fm.horizontalAdvance(name)
            lx = X(v) + 5 if X(v) + w + 6 < a.right() else X(v) - w - 5
            ly = a.top() + 11
            while any(abs(ly - q) < 12 and lx < e and lx + w > s for q, s, e in belegt):
                ly += 13
            belegt.append((ly, lx, lx + w))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QPointF(lx, ly), name)
        p.save()
        p.setClipRect(a.adjusted(-2, -2, 2, 2))
        for xs, ys, _, farbe in self.reihen:
            w = QPainterPath()
            neu = True
            for u, v in zip(xs, ys):
                if not np.isfinite(v):
                    neu = True
                    continue
                q = QPointF(X(u), Y(v))
                w.moveTo(q) if neu else w.lineTo(q)
                neu = False
            p.setPen(QPen(QColor(farbe), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(w)
        p.restore()
        for u, v, name, lage in self.punkte:
            q = QPointF(X(u), Y(v))
            p.setPen(QPen(QColor(theme.KARTE), 2))
            p.setBrush(QColor(theme.TEXT))
            p.drawEllipse(q, 5, 5)
            p.setPen(QColor(theme.TEXT))
            w = fm.horizontalAdvance(name)
            lx = q.x() + 9 if q.x() + w + 10 < a.right() else q.x() - w - 9
            ly = q.y() + 4 if lx > q.x() else max(q.y() - 9, a.top() + 9)
            if lage:
                lx = min(max(q.x() - w / 2, a.left() + 2), a.right() - w)
                ly = q.y() - 14 if lage == "oben" else q.y() + 27
            p.drawText(QPointF(lx, ly), name)
        if maus and self.maus is not None and a.left() <= self.maus.x() <= a.right():
            self._fadenkreuz(p, a, X, Y, x0, x1)

    def _fadenkreuz(self, p, a, X, Y, x0, x1):
        v = x0 + (self.maus.x() - a.left()) / a.width() * (x1 - x0)
        p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1))
        p.drawLine(QPointF(self.maus.x(), a.top()), QPointF(self.maus.x(), a.bottom()))
        zeilen = [f"{self.xname}: {z(v, self.stellen[0])} {self.xe}".strip()]
        for xs, ys, name, farbe in self.reihen:
            o = np.argsort(xs)
            if xs[o[0]] <= v <= xs[o[-1]]:
                w = float(np.interp(v, xs[o], ys[o]))
                zeilen.append(f"{name}: {z(w, self.stellen[1])} {self.ye}".strip())
                p.setPen(QPen(QColor(theme.KARTE), 2))
                p.setBrush(QColor(farbe))
                p.drawEllipse(QPointF(X(v), Y(w)), 4.5, 4.5)
        fm = p.fontMetrics()
        b = max(fm.horizontalAdvance(t) for t in zeilen) + 16
        h = 15 * len(zeilen) + 8
        x = self.maus.x() + 12 if self.maus.x() + b + 14 < a.right() else self.maus.x() - b - 12
        k = QRectF(x, max(a.top(), min(self.maus.y() - h / 2, a.bottom() - h)), b, h)
        p.setPen(QPen(QColor(theme.LINIE), 1))
        p.setBrush(QColor(theme.FELD))
        p.drawRoundedRect(k, 5, 5)
        p.setPen(QColor(theme.TEXT))
        for i, t in enumerate(zeilen):
            p.drawText(QPointF(k.left() + 8, k.top() + 15 + 15 * i), t)

    def _balken_zeichnen(self, p, r):
        """balken: Liste (Name, Wert 0..1, Text)."""
        if not self.balken:
            return
        fm = p.fontMetrics()
        b = max(fm.horizontalAdvance(n) for n, *_ in self.balken) + 12
        rechts = max(fm.horizontalAdvance(t) for *_, t in self.balken) + 12
        hoch = min(38.0, (r.height() - 40) / len(self.balken))
        gr = max(w for _, w, _ in self.balken) or 1
        y = r.top() + 34
        breite = r.width() - b - rechts - 6
        for n, w, t in self.balken:
            d = min(18.0, hoch - 8)
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(QRectF(r.left() + 2, y, b, d), Qt.AlignmentFlag.AlignVCenter, n)
            q = QRectF(r.left() + b, y, max(2.0, breite * max(w, 0) / gr), d)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.REIHE_1))
            p.drawRoundedRect(q, min(4, q.width() / 2), 4)
            p.drawRect(QRectF(q.left(), q.top(), min(4, q.width() / 2), d))      # an der Grundlinie eckig
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(q.right() + 7, y, rechts, d), Qt.AlignmentFlag.AlignVCenter, t)
            y += hoch

    def mouseMoveEvent(self, ev):
        self.maus = ev.position()
        self.update()

    def leaveEvent(self, _):
        self.maus = None
        self.update()


def fuelle_diagramme(d: dict, e):
    """Überträgt ein Rechenergebnis in die Diagramme."""
    from ..kern import aero
    for q in d.values():
        q.leeren()
    if e.typ == "drohne":
        _drohne_fuellen(d, e)
        for q in d.values():
            q.update()
        return
    i1 = e.i_max + 1
    ende = min(len(e.ca), i1 + 4)
    q = d["ca"]
    q.linie(e.alpha[:ende], e.ca[:ende], "Auftriebsbeiwert")
    q.punkt(e.alpha_reise, np.interp(e.alpha_reise, e.alpha[:i1], e.ca[:i1]), "Reiseflug")
    q.punkt(e.alpha[i1 - 1], e.ca[i1 - 1], "Maximum")
    q = d["polare"]
    q.linie(e.cw[:i1], e.ca[:i1], "Auftriebsbeiwert")
    k = int(np.argmax(np.where(e.ca[:i1] > 0.05, e.ca[:i1] / e.cw[:i1], 0)))
    q.xlim = (0, float(e.cw[:i1].max()) * 1.05)
    q.punkt(e.cw[k], e.ca[k], f"beste Gleitzahl {z(e.gleitzahl, 1)}")
    q = d["vert"]
    seite = 1 if e.halb("fluegel", 1) else -1
    idx = sorted(e.halb("fluegel", seite), key=lambda n: abs(e.streifen[n].viertel[1]))
    y = np.array([abs(e.streifen[n].viertel[1]) for n in idx]) / (e.b_ref / 2) * 100
    al = e.alpha[:i1]
    cl = [float(np.interp(e.alpha_reise, al, e.cl[:i1, n])) for n in idx]
    gr = [e.streifen[n].polare.cl_max * math.cos(e.streifen[n].pfeilung) ** 2 for n in idx]
    q.xlim = (0, 100)
    q.ylim = (min(0, min(cl) * 1.1), max(gr) * 1.12)
    q.linie(y, cl, "im Reiseflug")
    q.linie(y, gr, "Grenze vor dem Abriss", theme.REIHE_2)
    q = d["schub"]
    fk = _schubeinheit(q, e.schub_max)
    ende = max(1.25 * e.v_max, 2.2 * e.v_min, 1.4 * e.v_reise)
    v = np.linspace(e.v_min, ende, 240)
    s = aero.widerstand(e, v)
    q.linie(v * 3.6, s * fk, "nötiger Schub")
    q.linie(v * 3.6, aero._schub(e, v) * fk, "verfügbar (angenommen)" if e.schub_angenommen else "verfügbarer Schub", theme.REIHE_2)
    q.ylim = (0, max(float(s.max()), float(aero._schub(e, e.v_min))) * fk * 1.12)
    q.senkrechte(e.v_reise * 3.6, "Reise")
    if e.v_max:
        q.punkt(e.v_max * 3.6, float(aero.widerstand(e, np.array([e.v_max]))[0]) * fk, f"höchstens {z(e.v_max * 3.6, 0)} km/h", "oben")
    q = d["last"]
    kg = e.v.masse >= 5
    fk = 1 if kg else 1000
    q.xe = "kg" if kg else "g"
    m = np.linspace(0.4 * min(e.v.masse, e.masse_empf), 1.25 * max(e.masse_max, e.v.masse), 120)
    q.linie(m * fk, aero.geschwindigkeit_fuer_masse(e, m) * 3.6, "Mindestgeschwindigkeit")
    q.senkrechte(e.v.masse * fk, "jetzt")
    q.senkrechte(e.masse_empf * fk, "empfohlen bis")
    q.senkrechte(e.masse_max * fk, "höchstens")
    q.ylim = (0, float(aero.geschwindigkeit_fuer_masse(e, m[-1])) * 3.6 * 1.1)
    q.stellen = (0 if not kg else 1, 0)
    a = e.start
    q = d["rollen"]
    da = [(n, r) for n, r in a.rollen.items() if r.strecke]
    for (n, r), fa in zip(da, (theme.REIHE_1, theme.REIHE_2)):
        q.linie(r.weg, r.tempo * 3.6, n, fa)
        q.punkt(r.strecke, a.v_ab * 3.6, f"{z(r.strecke, 1 if r.strecke < 10 else 0)} m", "unten" if n == "Asphalt" and len(da) > 1 else "")
    q.leer = "Der Schub reicht nicht zum Abheben"
    if da:
        q.xlim, q.ylim = (0, max(r.strecke for _, r in da) * 1.12), (0, a.v_ab * 3.6 * 1.25)
    w = [("Mindestgeschwindigkeit", e.v_min), ("Abheben von der Bahn", a.v_ab)]
    w += [("Wurf, nötig", a.v_wurf)] if a.v_wurf else []
    w += [("Wurf, von Hand möglich", a.v_hand)] + ([("Katapult", a.v_katapult)] if a.v_katapult else [])
    gr = max(x for _, x in w)
    d["wurf"].balken = [(n, x / gr, f"{z(x * 3.6, 0)} km/h") for n, x in w]
    ges = max(e.cw_reise, 1e-9)
    ind = float(np.interp(e.alpha_reise, al, e.cwi[:i1]))
    pro = float(np.interp(e.alpha_reise, al, e.cwp[:i1]))
    teile = [("Randwirbel (induziert)", ind), ("Flügel und Leitwerke", pro)]
    teile += [("Rumpf" if n == 0 else f"Anbauteil {n}", k.cw_flaeche / e.s_ref) for n, k in enumerate(e.koerper[:4])]
    teile.append(("Zuschlag Spalte, Rauigkeit", e.cw_zuschlag))
    teile.sort(key=lambda t: -t[1])
    d["anteile"].balken = [(n, w / ges, f"{z(w / ges * 100, 0)} %") for n, w in teile]
    for q in d.values():
        q.update()


def _schubeinheit(q, schub):
    """Achse in kg oder g; liefert den Faktor von Newton."""
    kg = schub / 9.80665 >= 1
    q.ye = "kg" if kg else "g"
    q.stellen = (0, 2 if kg else 0)
    return (1 if kg else 1000) / 9.80665


def _drohne_fuellen(d, e):
    from ..kern import aero, drohne
    from ..kern.bewertung_drohne import motorname
    v = e.v_reihe * 3.6
    if e.start is not None:
        s = e.start
        w = slice(None, None, max(1, len(s.t) // 400))
        ende = float(s.t[-1])
        for k, y, name in (("st_tempo", s.vx * 3.6, "Geschwindigkeit"), ("st_hoehe", s.h, "Höhe"), ("st_neigung", s.neigung, "Neigung")):
            q = d[k]
            q.linie(s.t[w], y[w], name)
            q.xlim, q.ylim = (0, ende), (0, max(float(y.max()) * 1.18, 0.1))
        q = d["st_tempo"]
        q.ylim = (0, float(s.vx.max()) * 3.6 * 1.45)                      # Platz für die Beschriftungen
        for t, n in ((s.t_ab, "hebt ab"), (s.t_uebergang, "Übergang")):
            q.senkrechte(t, n)
        q.punkt(s.t_ende, np.interp(s.t_ende, s.t, s.vx) * 3.6, "95 % der Spitze")
        q = d["st_schub"]
        fk = _schubeinheit(q, e.schub_max)
        q.stellen = (1, q.stellen[1])
        verf = np.where(s.anteil > 1e-6, s.schub * s.bodeneffekt / np.maximum(s.anteil, 1e-6), np.nan)
        q.linie(s.t[w], (s.schub * s.bodeneffekt)[w] * fk, "Schub")
        q.linie(s.t[w], verf[w] * fk, "verfügbarer Schub", theme.REIHE_2)
        q.xlim, q.ylim = (0, ende), (0, float(np.nanmax(verf)) * fk * 1.1)
    q = d["schub"]
    fk = _schubeinheit(q, e.schub_max)
    if len(v) > 1:
        q.linie(v, e.schub * fk, "nötiger Schub")
        q.linie(v, e.schub_verf * fk, "verfügbar (angenommen)" if e.schub_angenommen else "verfügbarer Schub", theme.REIHE_2)
        q.ylim = (0, float(max(e.schub.max(), e.schub_verf.max())) * fk * 1.1)
        q.xlim = (0, float(v[-1]) * 1.04)
        q.punkt(e.v_max * 3.6, np.interp(e.v_max, e.v_reihe, e.schub) * fk, f"höchstens {z(e.v_max * 3.6, 0)} km/h", "unten")
        q = d["neigung"]
        q.linie(v, e.neigung, "Neigung")
        q.xlim, q.ylim = (0, float(v[-1]) * 1.04), (0, max(float(e.neigung.max()) * 1.15, 5))
        q.punkt(e.v_reise * 3.6, e.neigung_reise, "Reiseflug")
        q.punkt(e.v_max * 3.6, e.neigung_max, "Höchstgeschwindigkeit")
        q = d["leistung"]
        m = e.v_reihe <= 1.0001 * e.v_max
        q.linie(v[m], e.leistung[m], "Wellenleistung")
        q.xlim = (0, float(v[-1]) * 1.04)
        q.ylim = (0, float(e.leistung[m].max()) * 1.15)
        q.punkt(e.v_reise * 3.6, np.interp(e.v_reise, e.v_reihe, e.leistung), "sparsamste Reise" if not e.v.geschwindigkeit else "Reiseflug")
        q = d["gewicht"]
        kg = e.v.masse >= 5
        fk = 1 if kg else 1000
        q.xe = "kg" if kg else "g"
        ma = np.linspace(0.5 * min(e.v.masse, e.masse_empf), min(1.15 * max(e.masse_max, e.v.masse), 0.97 * e.schub_netto / aero.G), 24)
        t = drohne.hoechstgeschwindigkeit_fuer_masse(e, ma) * 3.6
        q.linie(ma * fk, t, "Höchstgeschwindigkeit")
        q.ylim = (0, float(t.max()) * 1.2 or 1)
        for w, n in ((e.v.masse, "jetzt"), (e.masse_empf, "empfohlen bis"), (e.masse_max, "höchstens")):
            q.senkrechte(w * fk, n)
        q.stellen = (1 if kg else 0, 0)
        a = np.array([np.interp(e.v_max, e.v_reihe, e.anteile[:, i]) for i in range(3)])
        g = max(a.sum(), 1e-9)
        teile = sorted(zip(("Rahmen von vorn", "Rahmen von oben (Neigung)", "Propeller"), a), key=lambda x: -x[1])
        d["anteile"].balken = [(n, w / g, f"{z(w / g * 100, 0)} %") for n, w in teile]
    r = sorted(zip(e.f.rotoren, e.motorlast), key=lambda x: (x[0].mitte[0], x[0].mitte[1]))
    d["motoren"].balken = [("Motor " + motorname(x), w, f"{z(w * 100, 0)} %") for x, w in r]


def neue_diagramme(typ="flugzeug") -> dict:
    if typ == "drohne":
        return {
            "schub": Diagramm("Schub und Höchstgeschwindigkeit", "Geschwindigkeit", "Schub", "km/h", "kg"),
            "neigung": _mit_stellen(Diagramm("Neigung im Horizontalflug", "Geschwindigkeit", "Neigung nach vorn", "km/h", "°"), (0, 0)),
            "leistung": _mit_stellen(Diagramm("Leistung im Horizontalflug", "Geschwindigkeit", "Wellenleistung", "km/h", "W"), (0, 0)),
            "gewicht": Diagramm("Gewicht und Höchstgeschwindigkeit", "Gesamtgewicht", "Höchstgeschwindigkeit", "g", "km/h"),
            "st_tempo": _mit_stellen(Diagramm("Start: Geschwindigkeit", "Zeit", "Geschwindigkeit vorwärts", "s", "km/h"), (1, 0)),
            "st_hoehe": _mit_stellen(Diagramm("Start: Höhe", "Zeit", "Höhe über dem Boden", "s", "m"), (1, 1)),
            "st_neigung": _mit_stellen(Diagramm("Start: Neigung", "Zeit", "Neigung nach vorn", "s", "°"), (1, 0)),
            "st_schub": Diagramm("Start: Schub", "Zeit", "Schub", "s", "kg"),
            "anteile": Diagramm("Widerstandsanteile bei Höchstgeschwindigkeit"),
            "motoren": Diagramm("Lastverteilung im Schweben"),
        }
    return {
        "ca": Diagramm("Auftrieb über Anstellwinkel", "Anstellwinkel", "Auftriebsbeiwert", "°"),
        "polare": _mit_stellen(Diagramm("Widerstandspolare", "Widerstandsbeiwert", "Auftriebsbeiwert"), (3, 2)),
        "vert": _mit_stellen(Diagramm("Auftrieb entlang des Flügels", "Lage auf der Halbspannweite", "örtlicher Auftriebsbeiwert", "%"), (0, 2)),
        "schub": Diagramm("Schub und Höchstgeschwindigkeit", "Geschwindigkeit", "Schub", "km/h", "kg"),
        "last": Diagramm("Gewicht und Mindestgeschwindigkeit", "Gesamtgewicht", "Mindestgeschwindigkeit", "g", "km/h"),
        "rollen": _mit_stellen(Diagramm("Startrollen", "Rollstrecke", "Geschwindigkeit", "m", "km/h"), (1, 0)),
        "wurf": Diagramm("Start: nötige und mögliche Geschwindigkeit"),
        "anteile": Diagramm("Widerstandsanteile im Reiseflug"),
    }


def _mit_stellen(d, s):
    d.stellen = s
    return d
