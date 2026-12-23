#!/usr/bin/env python3
"""Baut Windkanal-MK1 mit PyInstaller. Wird von GitHub Actions und vom Offline-Kit benutzt.

Aufruf:   python build_exe.py
Ergebnis: dist/Windkanal-MK1.exe (unter Windows, eine Datei) oder dist/Windkanal-MK1.app (auf dem Mac)
"""
import importlib.util
import os
import plistlib
import shutil
import subprocess
import sys

from windkanal import APP_NAME, __version__

ROOT = os.path.dirname(os.path.abspath(__file__))
MAC = sys.platform == "darwin"
MAC_AB = "14.0"          # älteste macOS-Version, für die alle Bausteine gebaut sind (Vorgabe von PyAV)


def versionsdatei() -> str:
    v = tuple(int(x) for x in (__version__.split(".") + ["0", "0", "0"])[:3]) + (0,)
    text = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={v}, prodvers={v}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040704B0', [
      StringStruct('FileDescription', '{APP_NAME} - Strömungsanalyse für Flugzeugmodelle und Quadrocopter'),
      StringStruct('FileVersion', '{__version__}'),
      StringStruct('InternalName', '{APP_NAME}'),
      StringStruct('OriginalFilename', '{APP_NAME}.exe'),
      StringStruct('ProductName', '{APP_NAME}'),
      StringStruct('ProductVersion', '{__version__}')])]),
    VarFileInfo([VarStruct('Translation', [1031, 1200])])
  ]
)
"""
    pfad = os.path.join(ROOT, "build", "version_info.txt")
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    with open(pfad, "w", encoding="utf-8") as f:
        f.write(text)
    return pfad


def mac_app_fertigstellen() -> str:
    """Ergänzt Version, Dateitypen und Mindestsystem im App-Paket und unterschreibt es neu (ohne Apple-Konto, „ad hoc“)."""
    app = os.path.join(ROOT, "dist", APP_NAME + ".app")
    shutil.rmtree(os.path.join(ROOT, "dist", APP_NAME), ignore_errors=True)          # Zwischenergebnis ohne Paket
    pfad = os.path.join(app, "Contents", "Info.plist")
    with open(pfad, "rb") as f:
        info = plistlib.load(f)
    info.update({
        "CFBundleName": APP_NAME, "CFBundleDisplayName": APP_NAME,
        "CFBundleShortVersionString": __version__, "CFBundleVersion": __version__,
        "LSMinimumSystemVersion": MAC_AB, "NSHighResolutionCapable": True,
        "LSAppNapIsDisabled": True,                      # sonst bremst macOS lange Rechnungen, wenn das Fenster verdeckt ist
        "LSApplicationCategoryType": "public.app-category.graphics-design",
        "CFBundleDocumentTypes": [{
            "CFBundleTypeName": "STEP-Datei", "CFBundleTypeRole": "Viewer", "LSHandlerRank": "Alternate",
            "CFBundleTypeExtensions": ["stp", "step", "STP", "STEP"]}],
    })
    with open(pfad, "wb") as f:
        plistlib.dump(info, f)
    if sys.platform == "darwin":
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", app], check=True)
        if subprocess.run(["codesign", "--verify", "--deep", "--strict", app]).returncode:
            print("::warning::Die Signatur der App ist unvollständig, macOS könnte sie als beschädigt melden")
    return app


def groesse(pfad) -> int:
    if os.path.isfile(pfad):
        return os.path.getsize(pfad)
    return sum(os.lstat(os.path.join(o, d)).st_size for o, _, dateien in os.walk(pfad) for d in dateien)


def main() -> int:
    import PyInstaller.__main__
    from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

    os.chdir(ROOT)
    for d in ("build", "dist"):
        shutil.rmtree(os.path.join(ROOT, d), ignore_errors=True)
    sep = os.pathsep
    args = ["--noconfirm", "--clean", "--onedir" if MAC else "--onefile", "--windowed", "--name", APP_NAME,
            "--icon", os.path.join(ROOT, "assets", "icon.icns" if MAC else "icon.ico"), "--specpath", "build", "--paths", ROOT]
    if MAC:
        args += ["--osx-bundle-identifier", "de.scorch1262.windkanalmk1"]
    for ordner in ("windkanal/daten", "beispiele", "assets"):
        args += ["--add-data", f"{os.path.join(ROOT, *ordner.split('/'))}{sep}{ordner}"]
    for q, z in collect_data_files("OCP", excludes=["**/*.pyi"]):
        args += ["--add-data", f"{q}{sep}{z}"]
    for q, z in collect_dynamic_libs("OCP"):
        args += ["--add-binary", f"{q}{sep}{z}"]
    for m in ("OCP.OCP", "vtkmodules.vtkRenderingOpenGL2", "vtkmodules.vtkRenderingFreeType", "vtkmodules.vtkRenderingUI",
              "vtkmodules.vtkInteractionStyle", "vtkmodules.vtkIOImage", "vtkmodules.util.data_model",
              "vtkmodules.util.execution_model", "vtkmodules.qt.QVTKRenderWindowInteractor", "PySide6.QtOpenGL",
              "PySide6.QtOpenGLWidgets", "av", "windkanal.selbsttest", "windkanal.starttest"):
        args += ["--hidden-import", m]
    for m in ("tkinter", "matplotlib", "IPython", "pytest", "PIL", "pandas", "PyQt5", "PyQt6", "vtkmodules.web", "wslink",
              "PySide6.QtWebEngineCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.QtMultimedia",
              "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtNetwork"):
        args += ["--exclude-module", m]
    if sys.platform == "win32":
        args += ["--version-file", versionsdatei()]
        # Startbild, weil sich die exe beim Start erst entpackt; braucht Tcl/Tk nur beim Bauen
        if importlib.util.find_spec("_tkinter"):
            args += ["--splash", os.path.join(ROOT, "assets", "start.png")]
    args.append(os.path.join(ROOT, "run.py"))
    PyInstaller.__main__.run(args)
    aus = mac_app_fertigstellen() if MAC else os.path.join(ROOT, "dist", APP_NAME + (".exe" if sys.platform == "win32" else ""))
    print(f"\nFertig: {aus}  (Version {__version__}, {groesse(aus) / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
