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

Windkanal-MK1 selbst steht unter der GPL 3, der Text liegt in `LICENSE`. Der Grund ist FFmpeg mit x264: Wer eine exe mit diesem Baustein weitergibt,
muss das ganze Programm unter die GPL stellen und den Quellcode mit anbieten. Er liegt im Repository, und GitHub hängt ihn jedem Release als
„Source code“ an.

Die Beispielmodelle in `beispiele/` sind mit `tools/beispiele_erzeugen.py` selbst erzeugt.
