#!/usr/bin/env bash
# Legt das GitHub-Release zu einer Version an oder ersetzt die Dateien eines vorhandenen.
# Aufruf im Workflow: tools/release.sh <Version> <Ordner mit den heruntergeladenen Paketen>
set -euo pipefail

version="$1"
pakete="$2"
tag="v$version"
win="$pakete/Windkanal-MK1-$tag-Windows"
mac="$pakete/Windkanal-MK1-$tag-macOS/Windkanal-MK1-$tag-macOS-AppleSilicon.zip"
zip="Windkanal-MK1-$tag-Windows.zip"

rm -f "$zip"
(cd "$win" && zip -q -r "$OLDPWD/$zip" .)
dateien=("$zip" "$win/Windkanal-MK1.exe")
if [ -f "$mac" ]; then
  dateien+=("$mac")
else
  echo "::warning::Die Mac-App fehlt in diesem Release, weil ihr Build nicht durchlief"
fi

# Text: Abschnitt dieser Version aus dem CHANGELOG
awk -v kopf="## $version" '{ sub(/\r$/, "") } /^## / { an = ($0 == kopf); next } an' CHANGELOG.md > release-text.md
if ! grep -q '[^[:space:]]' release-text.md; then
  echo "::warning::CHANGELOG.md hat keinen Abschnitt \"## $version\""
  echo "Version $version" > release-text.md
fi
{
  echo
  echo "---"
  echo "**Windows 10 und 11 (64 Bit):** \`$zip\` enthält die exe mit Anleitung und Beispielmodellen, \`Windkanal-MK1.exe\` ist nur das Programm. Keine Installation nötig."
  if [ -f "$mac" ]; then
    echo
    echo "**Mac mit Apple-Chip (M1 oder neuer, ab macOS 14):** \`$(basename "$mac")\` entpacken und die App in „Programme“ ziehen. Beim ersten Start meldet macOS einen unbekannten Entwickler, die Freigabe steht in der Anleitung."
  fi
  echo
  echo "Freie Software unter der GPL 3, der Quellcode liegt hier als „Source code“ bei. Gebaut aus Commit ${GITHUB_SHA:0:7}."
} >> release-text.md
cat release-text.md

if gh release view "$tag" > /dev/null 2>&1; then
  echo "Release $tag ist schon da, Dateien und Text werden ersetzt."
  gh release upload "$tag" "${dateien[@]}" --clobber
  gh release edit "$tag" --notes-file release-text.md
else
  anlegen() {
    gh release create "$tag" "${dateien[@]}" --title "Windkanal-MK1 $tag" --notes-file release-text.md --latest "$@"
  }
  # GitHub lehnt einen Commit mit geändertem Workflow ab, wenn während des Builds schon ein neuerer gepusht wurde.
  # Dann zeigt der Tag auf den neuesten Stand des Zweigs, der gebaute Commit steht im Text.
  anlegen --target "$GITHUB_SHA" || anlegen
fi
