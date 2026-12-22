@echo off
rem Schritt 3 (Windows 10, OHNE Internet): baut Windkanal-MK1.exe.
rem Quelle: die Projekt-ZIP-Datei in diesem Ordner (genau eine .zip) - oder, wenn keine ZIP da ist,
rem der uebergeordnete Projektordner (wenn das Kit im Repository liegt).
setlocal EnableExtensions
cd /d "%~dp0"
title Windkanal-MK1 - exe bauen

if not exist "venv\Scripts\python.exe" (
  echo FEHLER: Keine Python-Umgebung gefunden. Zuerst 2_win10_pakete_installieren.bat ausfuehren.
  pause
  exit /b 1
)

set ZIPCOUNT=0
set ZIPFILE=
for %%Z in (*.zip) do (
  set /a ZIPCOUNT+=1
  set "ZIPFILE=%%Z"
)
set SRC=
if %ZIPCOUNT% GTR 1 (
  echo FEHLER: Im Ordner liegen mehrere ZIP-Dateien. Bitte nur die Projekt-ZIP hier lassen.
  pause
  exit /b 1
)
if %ZIPCOUNT% EQU 1 (
  echo Entpacke %ZIPFILE% ...
  if exist "bauen\" rmdir /s /q "bauen"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%ZIPFILE%' -DestinationPath 'bauen' -Force"
  if errorlevel 1 (
    echo FEHLER: ZIP konnte nicht entpackt werden.
    pause
    exit /b 1
  )
  for /r "bauen" %%F in (build_exe.py) do (
    if exist "%%~dpFrun.py" set "SRC=%%~dpF"
  )
) else (
  if exist "..\build_exe.py" if exist "..\run.py" set "SRC=%~dp0..\"
)
if "%SRC%"=="" (
  echo FEHLER: Projektquelle nicht gefunden ^(build_exe.py und run.py^).
  pause
  exit /b 1
)
echo Quelle: %SRC%

set "PYEXE=%~dp0venv\Scripts\python.exe"
pushd "%SRC%"
"%PYEXE%" -c "from windkanal import __version__; print(__version__)" > "%TEMP%\windkanal_ver.txt"
set /p APPVER=<"%TEMP%\windkanal_ver.txt"
del "%TEMP%\windkanal_ver.txt" >nul 2>nul
echo Baue Windkanal-MK1 Version %APPVER% ...
"%PYEXE%" build_exe.py
if errorlevel 1 (
  popd
  echo FEHLER: Der Bau ist fehlgeschlagen.
  pause
  exit /b 1
)
popd

if not exist "ausgabe\" mkdir "ausgabe"
copy /y "%SRC%dist\Windkanal-MK1.exe" "ausgabe\Windkanal-MK1.exe" >nul
if errorlevel 1 (
  echo FEHLER: exe nicht gefunden.
  pause
  exit /b 1
)
echo Pruefe die exe ^(Selbsttest, dauert ein bis drei Minuten^) ...
start "" /wait "%~dp0ausgabe\Windkanal-MK1.exe" --selbsttest "%~dp0ausgabe\selbsttest.txt"
if errorlevel 1 (
  echo WARNUNG: Selbsttest meldet einen Fehler - siehe ausgabe\selbsttest.txt
) else (
  echo Selbsttest in Ordnung.
)
if exist "%~dp0ausgabe\selbsttest.txt" type "%~dp0ausgabe\selbsttest.txt"
echo.
echo Fertig: %~dp0ausgabe\Windkanal-MK1.exe  ^(Version %APPVER%^)
pause
exit /b 0
