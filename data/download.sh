#!/usr/bin/env bash
# Downloads and unpacks the Paris-rue-Madame dataset into data/.   Usage:  bash data/download.sh
set -euo pipefail
cd "$(dirname "$0")"

# The dataset host moved when MINES ParisTech became Mines Paris - PSL (checked Nov 2026):
# the old cmm.mines-paristech.fr link now times out or redirects to a 404 page.
URLS=(
  "https://people.cmm.minesparis.psl.eu/Projects/TerraMobilita/rueMadame_database.zip"
  "http://cmm.mines-paristech.fr/Projects/TerraMobilita/rueMadame_database.zip"
)
PAGE="https://people.cmm.minesparis.psl.eu/users/serna/rueMadameDataset.html"

if [ -f GT_Madame1_2.ply ] && [ -f GT_Madame1_3.ply ]; then
  echo "Dataset already present."; exit 0
fi

ok=0
for URL in "${URLS[@]}"; do
  echo "==> Downloading Paris-rue-Madame (~220 MB) from $URL"
  if curl -L --fail --connect-timeout 20 -o rueMadame_database.zip "$URL" \
     && unzip -tq rueMadame_database.zip >/dev/null 2>&1; then
    ok=1; break
  fi
  echo "    failed (or not a valid zip), trying the next source"
  rm -f rueMadame_database.zip
done

if [ "$ok" -ne 1 ]; then
  echo "Automatic download failed. Download the zip manually from:"
  echo "  $PAGE"
  echo "put it in data/ as rueMadame_database.zip and run this script again."
  exit 1
fi

echo "==> Unpacking"
unzip -o -j rueMadame_database.zip '*.ply' -d .
rm -f rueMadame_database.zip
ls -lh GT_Madame1_2.ply GT_Madame1_3.ply
echo "==> Done. Licence: CC BY-NC-ND 3.0, see data/README-data.txt"
