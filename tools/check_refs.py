"""Check cross-references in the documentation against the compiled numbering of the paper.

1. Numbering: paper/numbering.json maps every figure and table of the main text and the Supporting Information to its
   number and to the files it shows (figs/*.png, tables/*.tex). It is written by `python3 tools/check_refs.py --write
   MAIN.aux SUPPLEMENT.aux` after a build (tools/build_pdfs.sh keeps the .aux files), and committed.
2. Every line of the documentation, claims.yaml and the scripts that names one of those files together with
   "Figure(s)/Table(s) S<n>" (or a main-text "Figure <n>") must cite the number(s) of that file.
3. Every "Supporting Information Section/Figure/Table S..." cited in paper/main.tex must exist.
4. Every repository path written in backticks in the Markdown documentation must exist.
Usage: python3 tools/check_refs.py            (exit 1 on any problem)
       python3 tools/check_refs.py --write paper/main.aux paper/supplement.aux"""
import glob, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
NUM = os.path.join("paper", "numbering.json")


def floats(tex):
    """(label, kind, files) of every figure/table environment of a .tex file; \\input'd tables count as their file."""
    s = open(tex).read(); out = []
    for m in re.finditer(r"\\begin\{(figure|table)\*?\}(.*?)\\end\{\1\*?\}", s, re.S):
        body = m.group(2); lab = re.search(r"\\label\{([^}]*)\}", body)
        files = [os.path.basename(f) for f in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", body)]
        if lab: out.append((lab.group(1), m.group(1), files))
    for m in re.finditer(r"\\input\{tables/([^}]*)\}", s):   # generated tables carry their own label(s)
        f = os.path.join("paper", "tables", m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
        if os.path.exists(f):
            for lab in re.findall(r"\\label\{(tab:[^}]*)\}", open(f).read()):
                out.append((lab, "table", [os.path.basename(f)]))
    return out


def write(main_aux, si_aux):
    lab2num = {}
    for aux, pre in ((main_aux, ""), (si_aux, "")):
        for lab, num in re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(aux).read()):
            lab2num[(aux, lab)] = num
    out = {"files": {}, "sections": []}
    for tex, aux, doc in (("paper/main.tex", main_aux, "main"), ("paper/supplement.tex", si_aux, "si")):
        for lab, kind, files in floats(tex):
            n = lab2num.get((aux, lab))
            if n is None: continue
            for f in files:
                out["files"].setdefault(f, []).append({"doc": doc, "kind": kind, "num": n, "label": lab})
    out["sections"] = sorted({n for (a, l), n in lab2num.items() if a == si_aux and l.startswith("sec:")})
    out["si_numbers"] = sorted({n for (a, l), n in lab2num.items() if a == si_aux and (l.startswith("fig:") or l.startswith("tab:"))})
    json.dump(out, open(NUM, "w"), indent=1, sort_keys=True); print(f"{NUM} written ({len(out['files'])} files)")


def expand(tok):
    """'S8-S11' or 'S8--S11' -> {'S8',...,'S11'}; 'S3, S4 and S6' handled by the caller."""
    m = re.match(r"S?(\d+)\s*[-\u2013]+\s*S?(\d+)$", tok)
    if not m: return {tok}
    pre = "S" if tok.startswith("S") else ""
    return {f"{pre}{i}" for i in range(int(m.group(1)), int(m.group(2)) + 1)}


# Historical records whose figure and table numbers refer to earlier drafts are not checked: explorations/ and
# cluster/record/, plus any prefixes listed in tools/check_refs_exclude.txt (one per line), if that file exists.
SKIP = ("explorations/", "cluster/record/") + tuple(
    l.strip() for l in (open(os.path.join("tools", "check_refs_exclude.txt")) if os.path.exists(os.path.join("tools", "check_refs_exclude.txt")) else [])
    if l.strip() and not l.startswith("#"))


def check():
    N = json.load(open(NUM)); bad = []
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
    texts = [f for f in tracked if f.endswith((".md", ".py", ".yaml", ".sh", ".R")) and not f.startswith(SKIP)]
    for f in texts:
        for i, line in enumerate(open(f, errors="ignore"), 1):
            for fname, entries in N["files"].items():
                if fname not in line: continue
                si = {e["num"] for e in entries if e["doc"] == "si"}; mn = {e["num"] for e in entries if e["doc"] == "main"}
                kinds = {e["kind"] for e in entries}
                seg = line[line.index(fname) + len(fname):][:220]   # the numbers cited right after the file name,
                for other in N["files"]:                                    # up to the next figure or table file named
                    j = seg.find(other)
                    if other != fname and j >= 0: seg = seg[:j]
                seg = re.split(r"[;|]", seg)[0]                             # and within the same clause or table cell
                cited = set()
                for m in re.finditer(r"(?:Figures?|Tables?)\s+((?:S?\d+(?:\s*[-\u2013]+\s*S?\d+)?(?:,\s*|\s+and\s+)?)+)", seg):
                    for tok in re.split(r",\s*|\s+and\s+", m.group(1).strip()):
                        if tok.strip(): cited |= expand(tok.strip())
                    break
                if not cited: continue
                want = si | mn
                if not cited & want:
                    bad.append(f"{f}:{i}: {fname} is {sorted(want)}, cited as {sorted(cited)}")
    main = open("paper/main.tex").read()
    for m in re.finditer(r"(?:Supporting\s+Information\s+)?(Section|Figure|Table)s?~(S\d+(?:\.\d+)?)", main):
        kind, n = m.groups()
        pool = N["sections"] if kind == "Section" else N["si_numbers"]
        if n not in pool: bad.append(f"paper/main.tex: {kind} {n} (Supporting Information) does not exist")
    top = {t.split("/")[0] for t in tracked}   # internal paths start with a top-level entry or a subfolder name
    sub = {d for t in tracked for d in t.split("/")[:-1]}
    docs = [t for t in tracked if t.endswith(".md") and not t.startswith(tuple(p for p in SKIP if p not in ("explorations/", "cluster/record/")))]
    for f in docs:
        for i, line in enumerate(open(f, errors="ignore"), 1):
            for p in re.findall(r"`([A-Za-z0-9_./-]+/[A-Za-z0-9_.*{},<>-]+)`", line):
                if any(c in p for c in "*{}<>") or p.startswith(("http", "~", "$", "/")) or p.endswith("/"): continue
                if p.split("/")[0] not in top | sub: continue          # an external archive or dataset path
                ok = os.path.exists(p) or os.path.exists(os.path.join(os.path.dirname(f), p)) \
                     or any(t == p or t.endswith("/" + p) or ("/" + p + "/") in ("/" + t) for t in tracked)
                if not ok: bad.append(f"{f}:{i}: path `{p}` does not exist")
    for b in bad: print(b)
    print(f"check_refs: {len(bad)} problem(s)"); return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--write": write(sys.argv[2], sys.argv[3])
    else: sys.exit(check())
