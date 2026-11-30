#!/usr/bin/env bash
# Build the arXiv package in arxiv/: the main text in a single-spaced reading layout (the journal submission uses the
# double-spaced JABES format of paper/main.tex) followed by the Supporting Information, compiled by arXiv as two top-level
# files and joined into one PDF in the order of 00README.json. The folder holds the two .tex files, the figures and
# generated tables they use, the Springer class and style files, the bibliography (without comments) and the matching
# .bbl files, so that arXiv does not depend on its own BibTeX run. Usage: bash tools/make_arxiv.sh  (from the repository
# root; also `make arxiv`). Writes arxiv/ and arxiv.tar.gz, and arxiv_preview.pdf (main text + supplement, not uploaded).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=arxiv; rm -rf "$OUT" arxiv.tar.gz; mkdir -p "$OUT/figs" "$OUT/tables"
python3 - <<'EOF'
import re, os, shutil
P, O = "paper", "arxiv"
m = open(os.path.join(P, "main.tex")).read()
jabes = re.search(r"% JABES submission format[^\n]*\n\\usepackage\{setspace\}\n\\geometry\{[^}]*\}", m)
assert jabes, "main.tex: JABES format block not found"
m = m.replace(jabes.group(0), "% arXiv reading layout (the journal submission is double spaced, 12 pt, one-inch margins)\n"
                               "\\geometry{text={160mm,235mm},top=25mm,bindingoffset=0mm}")
m = m.replace("\\fontsize{12}{14.5}\\selectfont\\doublespacing\n", "")
bib = "\\singlespacing\\def\\bibfont{\\fontsize{10}{12}\\selectfont}\\setlength{\\bibsep}{0.3em}\\bibliography{refs}"
assert m.count(bib) == 1, "main.tex: bibliography line of the JABES format not found"
m = m.replace(bib, "\\bibliography{refs}")
m = m.replace("\\graphicspath{{./figs/}{./images/}}", "\\graphicspath{{./figs/}}")
assert "doublespacing" not in m and "setspace" not in m
open(os.path.join(O, "main.tex"), "w").write(m)
s = open(os.path.join(P, "supplement.tex")).read()
open(os.path.join(O, "supplement.tex"), "w").write(s)
figs, tabs = set(), set()
def scan(t):
    for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", t): figs.add(os.path.basename(f))
    for f in re.findall(r"\\input\{tables/([^}]*)\}", t): tabs.add(f if f.endswith(".tex") else f + ".tex")
scan(m); scan(s)
for t in list(tabs): scan(open(os.path.join(P, "tables", t)).read())   # tables that input others
for f in sorted(figs): shutil.copy(os.path.join(P, "figs", f), os.path.join(O, "figs", f))
for t in sorted(tabs): shutil.copy(os.path.join(P, "tables", t), os.path.join(O, "tables", t))
for f in ("sn-jnl.cls", "sn-basic.bst"): shutil.copy(os.path.join(P, f), os.path.join(O, f))
open(os.path.join(O, "refs.bib"), "w").write("".join(l for l in open(os.path.join(P, "refs.bib")) if not l.startswith("%")))
open(os.path.join(O, "00README.json"), "w").write(
    '{\n  "spec_version": 1,\n  "process": {"compiler": "pdflatex"},\n  "sources": [\n'
    '    {"filename": "main.tex", "usage": "toplevel"},\n    {"filename": "supplement.tex", "usage": "toplevel"}\n  ]\n}\n')
print(f"arxiv/: {len(figs)} figures, {len(tabs)} tables")
EOF
cd "$OUT"
for t in main supplement; do
  pdflatex -interaction=nonstopmode "$t.tex" >/dev/null 2>&1 || true
  bibtex "$t" >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode "$t.tex" >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode "$t.tex" >/dev/null 2>&1 || true
  if grep -q '^!' "$t.log" || grep -qE 'Citation .* undefined|Reference .* undefined' "$t.log"; then
    echo "make_arxiv: $t.tex has LaTeX errors or undefined references"; exit 1; fi
  echo "make_arxiv: $t.pdf ($(grep -o '([0-9]* pages' "$t.log" | tail -1 | tr -d '('))"
done
pdfunite main.pdf supplement.pdf ../arxiv_preview.pdf
rm -f *.aux *.log *.out *.blg *.toc *.pdf
cd .. && tar -czf arxiv.tar.gz -C "$OUT" . && echo "make_arxiv: arxiv/, arxiv.tar.gz ($(du -h arxiv.tar.gz | cut -f1)), arxiv_preview.pdf"
