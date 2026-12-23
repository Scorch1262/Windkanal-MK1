#!/usr/bin/env python3
"""Baut Windkanal-MK1 als einzelne exe (PyInstaller). Wird von GitHub Actions und vom Offline-Kit benutzt.

Aufruf:   python build_exe.py
Ergebnis: dist/Windkanal-MK1.exe  (unter Windows)
"""
import importlib.util
import os
import shutil
import sys

from windkanal import APP_NAME, __version__

ROOT = os.path.dirname(os.path.abspath(__file__))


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


def main() -> int:
    import PyInstaller.__main__
    from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

    os.chdir(ROOT)
    for d in ("build", "dist"):
        shutil.rmtree(os.path.join(ROOT, d), ignore_errors=True)
    sep = os.pathsep
    args = ["--noconfirm", "--clean", "--onefile", "--windowed", "--name", APP_NAME,
            "--icon", os.path.join(ROOT, "assets", "icon.ico"), "--specpath", "build", "--paths", ROOT]
    for ordner in ("windkanal/daten", "beispiele", "assets"):
        args += ["--add-data", f"{os.path.join(ROOT, *ordner.split('/'))}{sep}{ordner}"]
    for q, z in collect_data_files("OCP", excludes=["**/*.pyi"]):
        args += ["--add-data", f"{q}{sep}{z}"]
    for q, z in collect_dynamic_libs("OCP"):
        args += ["--add-binary", f"{q}{sep}{z}"]
    for m in ("OCP.OCP", "vtkmodules.vtkRenderingOpenGL2", "vtkmodules.vtkRenderingFreeType", "vtkmodules.vtkRenderingUI",
              "vtkmodules.vtkInteractionStyle", "vtkmodules.vtkIOImage", "vtkmodules.util.data_model",
              "vtkmodules.util.execution_model", "vtkmodules.qt.QVTKRenderWindowInteractor", "PySide6.QtOpenGL",
              "PySide6.QtOpenGLWidgets", "av", "windkanal.selbsttest"):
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
    aus = os.path.join(ROOT, "dist", APP_NAME + (".exe" if sys.platform == "win32" else ""))
    print(f"\nFertig: {aus}  (Version {__version__}, {os.path.getsize(aus) / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
