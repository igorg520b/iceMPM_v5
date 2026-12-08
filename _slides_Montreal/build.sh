#!/usr/bin/env bash
# Builds slides.pdf and speech.pdf / speech.md (speech text is taken from \note{} blocks in slides.tex).
# Figures drawn for the slides are regenerated with:  python3 make_figures.py
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error slides.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error slides.tex >/dev/null
python3 make_speech.py
rm -f slides.aux slides.nav slides.out slides.snm slides.toc speech.aux speech.log
echo "built: slides.pdf ($(pdfinfo slides.pdf | awk '/Pages/{print $2}') pages), speech.pdf, speech.md"
