@echo off
rem Schritt 2 (Windows 10, OHNE Internet): installiert die vorher geladenen Pakete in eine eigene Python-Umgebung.
setlocal EnableExtensions
cd /d "%~dp0"
title Windkanal-MK1 - Pakete installieren

where python >nul 2>nul
if errorlevel 1 (
  echo FEHLER: Python wurde nicht gefunden. Bitte Python 3.11 ^(64 Bit^) installieren
  echo und beim Installieren "Add python.exe to PATH" ankreuzen.
  pause
  exit /b 1
)
python -c "import struct,sys; sys.exit(0 if struct.calcsize('P')==8 else 1)"
if errorlevel 1 (
  echo FEHLER: Es wird Python 64 Bit benoetigt.
  pause
  exit /b 1
)
python -c "import sys; print(sys.version_info.major, sys.version_info.minor)" > "%TEMP%\windkanal_pyv.txt"
set /p PYV=<"%TEMP%\windkanal_pyv.txt"
del "%TEMP%\windkanal_pyv.txt" >nul 2>nul
echo Gefundene Python-Version ^(Haupt Neben^): %PYV%

if not exist "pakete\" (
  echo FEHLER: Der Ordner "pakete" fehlt. Zuerst Schritt 1 ^(1_mac_pakete_herunterladen.sh^) ausfuehren
  echo und den kompletten Ordner Offline-Build-Kit hierher kopieren.
  pause
  exit /b 1
)
if not exist "requirements-all.txt" (
  echo FEHLER: requirements-all.txt fehlt - bitte Schritt 1 erneut ausfuehren.
  pause
  exit /b 1
)

if exist "pakete\SHA256SUMS.txt" (
  echo Pruefe Pruefsummen der Pakete ...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$bad=0; Get-Content 'pakete\SHA256SUMS.txt' | ForEach-Object { $p = $_.Trim() -split '\s+',2; if ($p.Count -eq 2) { $f = 'pakete\' + $p[1].TrimStart('*'); if (-not (Test-Path $f)) { Write-Host ('FEHLT: ' + $f); $bad++ } elseif ((Get-FileHash -Algorithm SHA256 $f).Hash.ToLower() -ne $p[0].ToLower()) { Write-Host ('PRUEFSUMME FALSCH: ' + $f); $bad++ } } }; if ($bad -gt 0) { exit 1 }"
  if errorlevel 1 (
    echo FEHLER: Pakete beschaedigt oder unvollstaendig - Schritt 1 wiederholen.
    pause
    exit /b 1
  )
  echo Pruefsummen in Ordnung.
)

if exist "venv\" rmdir /s /q "venv"
python -m venv venv
if errorlevel 1 (
  echo FEHLER: Die virtuelle Umgebung konnte nicht angelegt werden.
  pause
  exit /b 1
)
echo Installiere Pakete ^(offline^) ...
"venv\Scripts\python.exe" -m pip install --no-index --find-links "pakete" -r requirements-all.txt
if errorlevel 1 (
  echo.
  echo FEHLER: Installation fehlgeschlagen. Python-Version hier: %PYV%.
  echo Die Pakete muessen zur Python-Version passen. Auf dem Mac neu laden, z. B. fuer Python 3.12:
  echo ./1_mac_pakete_herunterladen.sh 3.12
  pause
  exit /b 1
)
echo.
echo Fertig. Naechster Schritt: 3_win10_exe_aus_zip_bauen.bat
pause
exit /b 0
