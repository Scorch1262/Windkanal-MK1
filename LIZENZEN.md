# Verwendete Bausteine

| Baustein | Zweck | Lizenz |
|---|---|---|
| NeuralFoil (Peter Sharpe) | Netzgewichte für die Profilpolaren, unverändert in `windkanal/daten/profilnetz` | MIT (Text liegt daneben) |
| Open CASCADE über cadquery-ocp | STEP-Dateien lesen | LGPL 2.1 mit Ausnahme |
| Qt / PySide6 | Programmfenster | LGPL 3 |
| VTK | 3D-Darstellung | BSD |
| PyAV | Videodateien schreiben | BSD |
| FFmpeg mit x264 und x265 (im PyAV-Paket enthalten) | H.264-Kodierung der Videos | GPL 2 oder neuer |
| NumPy, SciPy, numba | Rechnen | BSD |

Wegen FFmpeg mit x264 gilt für die fertige exe bei einer Weitergabe die GPL, auch beim Herunterladen aus einem öffentlichen Release: Der Quellcode
dieses Programms muss mit angeboten werden. Er liegt im Repository, und GitHub hängt ihn jedem Release als „Source code“ an.

Die Beispielmodelle in `beispiele/` sind mit `tools/beispiele_erzeugen.py` selbst erzeugt.
