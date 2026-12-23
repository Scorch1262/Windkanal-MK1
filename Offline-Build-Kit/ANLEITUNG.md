# Offline-Build-Kit für Windkanal-MK1

Baut die Windows-exe ohne GitHub und ohne Internet auf dem Windows-10-Rechner.
Der Mac (oder ein anderer Rechner mit Internet) lädt vorher nur die Pakete herunter (rund 340 MB).

## Ablauf

| Schritt | Wo | Was |
|---|---|---|
| 1 | Mac / Rechner mit Internet | `./1_mac_pakete_herunterladen.sh` lädt alle Windows-Pakete in den Ordner `pakete/` und erzeugt Prüfsummen |
| – | Kopieren | Den **ganzen** Ordner `Offline-Build-Kit` (mit `pakete/`) auf den Win10-Rechner kopieren. Die Projekt-ZIP (z. B. `Windkanal-MK1-v1.5.2.zip`) dazulegen, **nur eine ZIP** im Ordner |
| 2 | Win10, offline | `2_win10_pakete_installieren.bat` prüft die Prüfsummen und installiert die Pakete in eine eigene Umgebung (`venv/`) |
| 3 | Win10, offline | `3_win10_exe_aus_zip_bauen.bat` entpackt die ZIP, baut die exe, startet den Selbsttest und legt `ausgabe\Windkanal-MK1.exe` ab |

Liegt das Kit im entpackten Projekt (Ordner `Offline-Build-Kit` neben `run.py`), braucht es keine ZIP.
Schritt 3 baut dann direkt aus dem übergeordneten Ordner.

## Voraussetzungen auf dem Win10-Rechner

* Python **64 Bit**, Standard ist 3.11, „Add python.exe to PATH“ war angekreuzt.
* Bei Python 3.12 auf dem Mac so laden: `./1_mac_pakete_herunterladen.sh 3.12`.
  Die Version muss zur installierten passen, sonst meldet Schritt 2 einen Fehler. Andere Versionen gehen nicht.
* Rund 3 GB freier Platz zum Bauen.

## Hinweise

* Die fertige exe ist eine einzelne Datei. Übersetzte Rechenfunktionen merkt sie sich unter
  `%LOCALAPPDATA%\Windkanal-MK1`, der Ordner darf jederzeit gelöscht werden.
* Fehlersuche: `ausgabe\selbsttest.txt` zeigt das Ergebnis des automatischen Programmtests.
