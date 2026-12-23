#!/usr/bin/env bash
# Legt das GitHub-Release zu einer Version an oder ersetzt die Dateien eines vorhandenen.
# Aufruf im Workflow: tools/release.sh <Version> <Ordner mit der gebauten exe>
set -euo pipefail

version="$1"
paket="$2"
tag="v$version"
zip="Windkanal-MK1-$tag-Windows.zip"

rm -f "$zip"
(cd "$paket" && zip -q -r "$OLDPWD/$zip" .)

# Text: Abschnitt dieser Version aus dem CHANGELOG
awk -v kopf="## $version" '{ sub(/\r$/, "") } /^## / { an = ($0 == kopf); next } an' CHANGELOG.md > release-text.md
if ! grep -q '[^[:space:]]' release-text.md; then
  echo "::warning::CHANGELOG.md hat keinen Abschnitt \"## $version\""
  echo "Version $version" > release-text.md
fi
cat >> release-text.md <<EOF

---
Für Windows 10 und 11 (64 Bit), keine Installation nötig. \`$zip\` enthält die exe mit Anleitung und Beispielmodellen, \`Windkanal-MK1.exe\` ist nur das Programm.
Freie Software unter der GPL 3, der Quellcode liegt hier als „Source code“ bei. Gebaut aus Commit ${GITHUB_SHA:0:7}.
EOF
cat release-text.md

if gh release view "$tag" > /dev/null 2>&1; then
  echo "Release $tag ist schon da, Dateien und Text werden ersetzt."
  gh release upload "$tag" "$zip" "$paket/Windkanal-MK1.exe" --clobber
  gh release edit "$tag" --notes-file release-text.md
else
  anlegen() {
    gh release create "$tag" "$zip" "$paket/Windkanal-MK1.exe" --title "Windkanal-MK1 $tag" --notes-file release-text.md --latest "$@"
  }
  # GitHub lehnt einen Commit mit geändertem Workflow ab, wenn während des Builds schon ein neuerer gepusht wurde.
  # Dann zeigt der Tag auf den neuesten Stand des Zweigs, der gebaute Commit steht im Text.
  anlegen --target "$GITHUB_SHA" || anlegen
fi
