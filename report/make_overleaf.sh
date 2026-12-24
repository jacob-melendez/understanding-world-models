#!/usr/bin/env bash
# Package the v2 report as an Overleaf-ready project: report/overleaf-v2.zip
#   main.tex            (from report-v2.tex)
#   refs-v2.bib
#   sections/*-v2.tex
#   figures/            (every figure the report includes)
# Upload the zip in Overleaf with New Project -> Upload Project. Compiler: pdfLaTeX; main document: main.tex.
set -euo pipefail
cd "$(dirname "$0")"
OUT=overleaf-v2
rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/sections" "$OUT/figures"
cp report-v2.tex "$OUT/main.tex"
cp refs-v2.bib "$OUT/"
cp sections/*-v2.tex "$OUT/sections/"
for f in $(grep -ho 'includegraphics\[[^]]*\]{[^}]*}' report-v2.tex sections/*-v2.tex | sed 's/.*{\.\.\/figures\/\(.*\)}/\1/' | sort -u); do
  cp "../figures/$f" "$OUT/figures/"
done
sed -i 's#\\graphicspath{{../figures/}}#\\graphicspath{{figures/}}#' "$OUT/main.tex"
sed -i 's#{\.\./figures/#{figures/#g' "$OUT/main.tex" "$OUT"/sections/*.tex
(cd "$OUT" && zip -qr "../$OUT.zip" .)
echo "wrote report/$OUT.zip"
