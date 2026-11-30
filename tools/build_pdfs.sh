#!/usr/bin/env bash
# Build paper/main.pdf and paper/supplement.pdf from the sources (pdflatex + bibtex, three passes), in a temporary
# directory so no auxiliary files are left in paper/. Fails if LaTeX reports an error or an undefined reference.
set -euo pipefail
cd "$(dirname "$0")/../paper"
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
for t in main supplement; do
  pdflatex -interaction=nonstopmode -output-directory="$d" "$t.tex" >/dev/null 2>&1 || true
  (cd "$d" && BIBINPUTS="$OLDPWD:" BSTINPUTS="$OLDPWD:" bibtex "$t" >/dev/null 2>&1) || true
  pdflatex -interaction=nonstopmode -output-directory="$d" "$t.tex" >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode -output-directory="$d" "$t.tex" >/dev/null 2>&1 || true
  if grep -q '^!' "$d/$t.log" || grep -qE 'Citation .* undefined|Reference .* undefined' "$d/$t.log"; then
    echo "build_pdfs: $t.tex has LaTeX errors or undefined references (see $t.log)"; cp "$d/$t.log" "/tmp/$t.log"; exit 1
  fi
  cp "$d/$t.pdf" "$t.pdf"
  echo "build_pdfs: $t.pdf ($(grep -o '([0-9]* pages' "$d/$t.log" | tail -1 | tr -d '('))"
done
cd .. && python3 tools/check_refs.py --write "$d/main.aux" "$d/supplement.aux" >/dev/null && echo "build_pdfs: paper/numbering.json updated"
