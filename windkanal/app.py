"""Programmstart, Selbsttest und Unterprozess zum Einlesen."""
from __future__ import annotations

import os
import sys


def ressource(*teile) -> str:
    basis = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(basis, *teile)


def nutzerordner() -> str:
    from . import APP_NAME
    if sys.platform == "win32":
        basis = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        basis = os.path.expanduser("~/Library/Application Support")
    else:
        basis = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(basis, APP_NAME)


def rechenkern_vorbereiten():
    """Übersetzte Rechenfunktionen im Nutzerordner merken und Threads für die Oberfläche freilassen."""
    import numba
    if sys.platform == "darwin":               # auf dem Mac liegt numba keine andere Thread-Verwaltung bei
        numba.config.THREADING_LAYER = "workqueue"
    if getattr(sys, "frozen", False):
        try:
            _merkordner_setzen()
        except Exception:  # noqa: BLE001  (dann wird eben bei jedem Start neu übersetzt)
            pass
    n = os.cpu_count() or 2
    numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS, max(1, n - 2 if n > 4 else n)))


def _merkordner_setzen():
    """Die gepackte exe hat keine Quelldateien; numba braucht deshalb einen eigenen, festen Ablageort."""
    from numba.core import caching

    from . import __version__
    ordner = os.path.join(nutzerordner(), "rechenkern", __version__)
    os.makedirs(ordner, exist_ok=True)
    st = os.stat(sys.executable)
    stempel = f"{__version__}-{st.st_size}-{int(st.st_mtime)}"

    class Ablage(caching.UserWideCacheLocator):
        def __init__(self, funktion, datei):
            self._py_file = datei
            self._lineno = funktion.__code__.co_firstlineno
            self._cache_path = ordner

        def get_source_stamp(self):
            return stempel

    caching.CacheImpl._locator_classes = [Ablage]


def _argument(name):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1:]
    return None


def main():
    if (a := _argument("--step-pakete")) is not None:
        from .kern.step_gross import arbeiter
        sys.exit(arbeiter(a[0], int(a[1]), a[2]))
    if (a := _argument("--step-lesen")) is not None:
        from .kern.step_lader import arbeiter
        rechenkern_vorbereiten()
        sys.exit(arbeiter(a[0], a[1]))
    if sys.stdout is None:                 # Fenster-exe ohne Konsole
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    rechenkern_vorbereiten()
    if (a := _argument("--selbsttest")) is not None:
        from .selbsttest import laufen
        sys.exit(laufen(a[0] if a else None))

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Windkanal.MK1")
        except Exception:  # noqa: BLE001
            pass
    from PySide6.QtCore import QEvent, QLocale, Qt, QTimer
    from PySide6.QtWidgets import QApplication
    from vtkmodules.vtkCommonCore import vtkObject

    vtkObject.GlobalWarningDisplayOff()
    QLocale.setDefault(QLocale(QLocale.Language.German, QLocale.Country.Germany))
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    class App(QApplication):
        """Nimmt unter macOS Dateien an, die im Finder doppelt geklickt oder auf das Symbol gezogen werden."""
        fenster, wartet = None, None

        def event(self, ev):
            if ev.type() == QEvent.Type.FileOpen:
                if self.fenster is None:
                    self.wartet = ev.file()
                else:
                    self.fenster.lade(ev.file())
                return True
            return super().event(ev)

    app = App(sys.argv)
    app.setStyle("Fusion")
    if sys.platform == "darwin":
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)          # dunkle Titelleiste und Dateifenster
    from .kern import step_merken
    step_merken.ordner = os.path.join(nutzerordner(), "gelesen")
    from .ui.fenster import Hauptfenster
    from .ui.theme import STYLESHEET
    app.setStyleSheet(STYLESHEET)
    f = Hauptfenster(ressource("assets", "icon.png"), ressource("beispiele"))
    f.show()

    def melden(art, e, tb):
        sys.__excepthook__(art, e, tb)
        if isinstance(e, Exception):
            f.unerwartet(e)
    sys.excepthook = melden
    f.ansicht.starten()
    f.ansicht.zeichne()
    if (a := _argument("--starttest")) is not None:
        from .starttest import laufen
        code = laufen(app, f, a[0] if a else "starttest")
        f.close()
        sys.exit(code)
    app.fenster = f
    dateien = [x for x in (*sys.argv[1:], app.wartet) if x and os.path.isfile(x)]
    if dateien:
        QTimer.singleShot(200, lambda: f.lade(dateien[0]))
    if "_PYI_SPLASH_IPC" in os.environ:
        try:
            import pyi_splash
            pyi_splash.close()
        except Exception:  # noqa: BLE001
            pass
    sys.exit(app.exec())
