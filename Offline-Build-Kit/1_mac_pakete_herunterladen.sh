#!/usr/bin/env bash
# Schritt 1 (auf dem Mac oder einem anderen Rechner MIT Internet):
# Lädt alle Python-Pakete für Windows (64 Bit) herunter, die zum Bauen von Windkanal-MK1 nötig sind.
#
# Aufruf:   ./1_mac_pakete_herunterladen.sh            (Python 3.11 auf dem Win10-Rechner)
#           ./1_mac_pakete_herunterladen.sh 3.12       (andere Python-Version auf dem Win10-Rechner)
set -euo pipefail
cd "$(dirname "$0")"

PYVER="${1:-3.11}"
TAG="${PYVER/./}"
DEST="pakete"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "FEHLER: python3 nicht gefunden." >&2
  exit 1
fi

# Reihenfolge: Laufzeitpakete des Programms + Build-Werkzeuge
REQ_ALL="requirements-all.txt"
{
  echo "# automatisch erzeugt von 1_mac_pakete_herunterladen.sh"
  grep -v -E '^\s*(#|$)' ../requirements.txt 2>/dev/null || true
  grep -v -E '^\s*(#|$)' requirements-build.txt
} > "$REQ_ALL"

rm -rf "$DEST"
mkdir -p "$DEST"
echo "Lade Windows-Pakete für Python $PYVER (cp$TAG, win_amd64) nach $DEST/ ..."
"$PY" -m pip download \
  --dest "$DEST" \
  --only-binary=:all: \
  --platform win_amd64 \
  --python-version "$PYVER" \
  --implementation cp \
  --abi "cp$TAG" --abi abi3 --abi none \
  -r "$REQ_ALL"

# Vollständigkeit prüfen: alle Hauptpakete müssen als Datei vorhanden sein
missing=0
for pkg in pyside6_essentials shiboken6 numpy scipy numba llvmlite cadquery_ocp_novtk vtk av pyinstaller pefile pywin32_ctypes altgraph; do
  if ! ls "$DEST" | tr 'A-Z' 'a-z' | tr '-' '_' | grep -q "^${pkg}"; then
    echo "FEHLT: $pkg" >&2
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "FEHLER: Es fehlen Pakete - bitte Ausgabe oben prüfen." >&2
  exit 1
fi

# Prüfsummen (werden auf dem Windows-Rechner kontrolliert)
(
  cd "$DEST"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 * > SHA256SUMS.txt
  else
    sha256sum * > SHA256SUMS.txt
  fi
)
# SHA256SUMS.txt soll sich nicht selbst enthalten
grep -v 'SHA256SUMS.txt' "$DEST/SHA256SUMS.txt" > "$DEST/SHA256SUMS.tmp" && mv "$DEST/SHA256SUMS.tmp" "$DEST/SHA256SUMS.txt"

echo
echo "Fertig: $(ls "$DEST" | grep -v SHA256 | wc -l | tr -d ' ') Pakete in $DEST/ ($(du -sh "$DEST" | cut -f1))."
echo "Nächster Schritt: den ganzen Ordner Offline-Build-Kit (mit pakete/) auf den Windows-10-Rechner kopieren"
echo "und dort 2_win10_pakete_installieren.bat ausführen."
