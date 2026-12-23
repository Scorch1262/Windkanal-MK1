"""Erzeugt assets/icon.png, icon.ico, icon.icns (macOS) und start.png (Startbild). Aufruf: python tools/make_icon.py"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np  # noqa: E402
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen  # noqa: E402

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)
ZIEL = os.path.join(WURZEL, "assets")


def profil(n=80, dicke=0.17, woelb=0.06):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    d = 5 * dicke * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    w = np.where(x < 0.4, woelb / 0.16 * (0.8 * x - x**2), woelb / 0.36 * (0.2 + 0.8 * x - x**2))
    return x, w + d, w - d


def zeichne(p, g):
    """Profil mit Stromlinien in ein Quadrat der Kantenlänge g."""
    v = QLinearGradient(0, 0, 0, g)
    v.setColorAt(0, QColor("#1E252E"))
    v.setColorAt(1, QColor("#0F1216"))
    p.setPen(QPen(QColor("#2B333D"), g * 0.012))
    p.setBrush(v)
    p.drawRoundedRect(QRectF(g * 0.02, g * 0.02, g * 0.96, g * 0.96), g * 0.2, g * 0.2)
    rahmen = QPainterPath()
    rahmen.addRoundedRect(QRectF(g * 0.05, g * 0.05, g * 0.9, g * 0.9), g * 0.17, g * 0.17)
    p.setClipPath(rahmen)
    x, o, u = profil()
    w = np.radians(-9)

    def ort(a, b):
        a, b = (a - 0.45) * 0.64, b * 0.64
        return QPointF(g * (0.5 + a * np.cos(w) + b * np.sin(w)), g * (0.55 - (-a * np.sin(w) * -1 + b * np.cos(w))))
    t = np.linspace(-0.35, 1.3, 120)
    for h, farbe in ((0.40, "#FFB84D"), (0.27, "#FFB84D"), (0.155, "#FFB84D"), (-0.12, "#35D0BA"), (-0.24, "#35D0BA")):
        k = QPainterPath()
        for i, a in enumerate(t):
            beule = np.exp(-(((a - 0.33) / 0.42) ** 2)) * (0.13 if h > 0 else -0.03) * np.exp(-abs(h) * 1.4)
            q = ort(a, h + beule - 0.10 * max(0, a - 0.55))
            k.moveTo(q) if i == 0 else k.lineTo(q)
        c = QColor(farbe)
        p.setPen(QPen(c, g * 0.026, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(k)
    k = QPainterPath()
    for i, (a, b) in enumerate(list(zip(x[::-1], o[::-1])) + list(zip(x[1:], u[1:]))):
        k.moveTo(ort(a, b)) if i == 0 else k.lineTo(ort(a, b))
    k.closeSubpath()
    p.setPen(QPen(QColor("#0F1216"), g * 0.02))
    p.setBrush(QColor("#E6E9EE"))
    p.drawPath(k)
    p.setClipping(False)


def mac_symbol():
    """assets/icon.icns: auf dem Mac haben Symbole rundum etwas Rand, sonst wirkt es im Dock zu groß."""
    from PIL import Image
    bilder = []
    for g in (1024, 512, 256, 128, 64, 32, 16):
        b = QImage(g, g, QImage.Format.Format_ARGB32)
        b.fill(0)
        p = QPainter(b)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(g * 0.08, g * 0.08)
        zeichne(p, g * 0.84)
        p.end()
        pf = os.path.join(ZIEL, f"_{g}.png")
        b.save(pf)
        bilder.append(Image.open(pf).convert("RGBA").copy())
        os.remove(pf)
    bilder[0].save(os.path.join(ZIEL, "icon.icns"), append_images=bilder[1:])


def main():
    app = QGuiApplication(sys.argv)
    os.makedirs(ZIEL, exist_ok=True)
    from PIL import Image
    bilder = []
    for g in (512, 256, 128, 64, 48, 32, 24, 16):
        b = QImage(g, g, QImage.Format.Format_ARGB32)
        b.fill(0)
        p = QPainter(b)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        zeichne(p, g)
        p.end()
        pf = os.path.join(ZIEL, f"_{g}.png")
        b.save(pf)
        bilder.append(Image.open(pf).convert("RGBA").copy())
        os.remove(pf)
    bilder[0].save(os.path.join(ZIEL, "icon.png"))
    bilder[1].save(os.path.join(ZIEL, "icon.ico"), sizes=[(i.width, i.height) for i in bilder[1:]], append_images=bilder[2:])
    b = QImage(460, 170, QImage.Format.Format_RGB32)
    b.fill(QColor("#14171C"))
    p = QPainter(b)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#35D0BA"), 2))
    p.drawRect(1, 1, 458, 168)
    p.save()
    p.translate(26, 35)
    zeichne(p, 100)
    p.restore()
    f = QFont("DejaVu Sans")
    f.setPointSizeF(19)
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor("#E6E9EE"))
    p.drawText(QPointF(152, 80), "Windkanal-MK1")
    f.setPointSizeF(10.5)
    f.setBold(False)
    p.setFont(f)
    p.setPen(QColor("#8A92A0"))
    p.drawText(QPointF(153, 108), "wird gestartet …")
    p.end()
    b.save(os.path.join(ZIEL, "start.png"))
    mac_symbol()
    del app


if __name__ == "__main__":
    main()
