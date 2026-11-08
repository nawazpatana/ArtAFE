"""Verify every number in the manuscript prose against its source file.

1. Every row of paper/claims_ledger.csv (id, claim, value, source_file, field, transform, fmt) is re-derived from its
   source and must print exactly as `value` (fmt.format(transform(x))). Field syntax:
     json:a>b>c          JSON path ('>' separated; integers index lists); a final '>#len' takes len()
     csv:COL|FILTER|AGG  FILTER = col=value[&col=value...] or '-'; AGG = mean|std|first|sum|count|max|min|nunique
     re:PATTERN          first match in a text file; group 1, thousands separators removed
     expr:PYTHON         derived from other rows' raw (unrounded) values: v['id'] (source_file = derived)
2. The prose (paper/sections/*.tex, abstract included) may print numbers only through \\val{id}; any other number
   outside citations, references, labels, generated tables, equations and an explicit allow-list (figure captions
   are scanned of identifiers) fails.
3. On success, writes paper/numbers.tex, which defines \\val{id} for LaTeX (an unknown id is a LaTeX error).
usage: python paper/check_claims.py     (exit code 0 = all claims match)
       python paper/check_claims.py --fill   (one-time: replace '?' placeholders with the source value)
"""
import csv
import json
import math  # noqa: F401  (available to transform/expr)
import re
import sys
from pathlib import Path

import numpy as np  # noqa: F401
import pandas as pd

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
LEDGER = PAPER / "claims_ledger.csv"

# identifiers that contain digits but are names, not claims
ALLOW = [r"H[1-5]", r"RQ[1-4]", r"R[0-4][a-z]?n?", r"B[1-5]", r"L/14(@336)?", r"B/32", r"ViT-[BL]/(14|16|32)(@336)?",
         r"fp(16|32)", r"v2\.0", r"v[12]\b", r"[Ss]tep~?[012][ab]?", r"Phase~?[ABC]", r"\\textsuperscript\{PH\}",
         r"R3\\_MF1", r"MF1", r"Rec\.~?709", r"sha256", r"s4[2-6]", r"CRediT", r"ORCID[^}]*\}?",
         r"0009-0008-6376-6851", r"p\^\*", r"\\ell_?\d?", r"Appendix~?[A-Z]\d?", r"[A-Z]\d\b",
         r"\d+K(/\d+K)*\b",        # split names: 43K train, paper 14K, 20K subsets, 14K/3K/3K
         r"SHA-256", r"v2\.0", r"_\{?\d"]


def load_source(rel):
    p = ROOT / rel
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix in (".json",) or rel.endswith("final_selection_v3.txt"):
        return json.loads(p.read_text())
    return p.read_text()


def derive(row, cache, raw):
    src, field = row["source_file"], row["field"]
    kind, spec = field.split(":", 1)
    if kind == "expr":
        return eval(spec, {"v": raw, "np": np, "math": math})
    key = (src, kind == "re")
    if key not in cache:
        cache[key] = (ROOT / src).read_text() if kind == "re" else load_source(src)
    obj = cache[key]
    if kind == "json":
        parts = spec.split(">")
        for k in parts:
            if k == "#len":
                obj = len(obj)
                break
            obj = obj[int(k)] if isinstance(obj, list) else obj[k]
        return obj
    if kind == "csv":
        col, flt, agg = spec.split("|")
        d = obj
        if flt != "-":
            for cond in flt.split("&"):
                c, val = cond.split("=", 1)
                d = d[d[c].astype(str) == val]
        if len(d) == 0:
            raise ValueError("filter matched no rows")
        s = d[col]
        return {"mean": s.mean, "std": lambda: s.std(ddof=1), "first": lambda: s.iloc[0], "sum": s.sum,
                "count": s.count, "max": s.max, "min": s.min, "nunique": s.nunique}[agg]()
    if kind == "re":
        m = re.search(spec, obj, re.S)
        if not m:
            raise ValueError("pattern not found")
        return float(m.group(1).replace(",", ""))
    raise ValueError(f"unknown field kind {kind}")


def tex_value(s):
    s = s.replace("−", "-")
    s = re.sub(r"(?<![0-9])-", r"\\ensuremath{-}", s)
    return s.replace("%", "\\%")


def check_ledger(fill=False):
    rows = list(csv.DictReader(open(LEDGER, newline="")))
    cache, raw, bad, ids = {}, {}, [], set()
    order = [r for r in rows if not r["field"].startswith("expr:")] + [r for r in rows if r["field"].startswith("expr:")]
    for r in order:
        if r["id"] in ids:
            bad.append((r["id"], "duplicate id", "", ""))
            continue
        ids.add(r["id"])
        try:
            x = derive(r, cache, raw)
            raw[r["id"]] = float(x)
            t = eval(r["transform"] or "x", {"x": float(x), "abs": abs, "math": math})
            got = (r["fmt"] or "{}").format(t)
        except Exception as e:  # noqa: BLE001
            bad.append((r["id"], f"{type(e).__name__}: {e}", r["value"], ""))
            continue
        if fill and r["value"] == "?":
            r["value"] = got
            print("  filled", r["id"], got)
        if got != r["value"]:
            bad.append((r["id"], "mismatch", r["value"], got))
    if fill:
        with open(LEDGER, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return rows, bad


def strip_nonprose(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(table\*?|equation\*?|align\*?)\}.*?\\end\{\1\}", " ", t, flags=re.S)
    t = re.sub(r"\\(val|cite[pt]?|ref|eqref|label|input|includegraphics|url|href|autoref|Cref|cref)(\[[^]]*\])?"
               r"\{[^}]*\}", " ", t)
    t = re.sub(r"\\href\{[^}]*\}\{[^}]*\}", " ", t)
    return t


def scan_prose():
    hits = []
    allow = re.compile("|".join(f"(?:{a})" for a in ALLOW))
    for f in sorted((PAPER / "sections").glob("*.tex")):
        for ln, line in enumerate(strip_nonprose(f.read_text()).splitlines(), 1):
            line2 = allow.sub(" ", line)
            for m in re.finditer(r"(?<![A-Za-z\\])\d[\d,.]*", line2):
                hits.append((f.name, ln, m.group(0), line.strip()[:110]))
    return hits


def main():
    rows, bad = check_ledger(fill="--fill" in sys.argv)
    print(f"ledger: {len(rows)} claims, {len(rows) - len(bad)} match, {len(bad)} fail")
    for b in bad:
        print("  FAIL", b)
    hits = scan_prose()
    used = set()
    for f in (PAPER / "sections").glob("*.tex"):
        used |= set(re.findall(r"\\val\{([^}]+)\}", f.read_text()))
    ids = {r["id"] for r in rows}
    undefined = sorted(used - ids)
    unused = sorted(ids - used)
    print(f"prose: {len(used)} \\val ids used; {len(undefined)} undefined; {len(hits)} numbers outside \\val; "
          f"{len(unused)} ledger rows not used in prose")
    for u in undefined:
        print("  UNDEFINED", u)
    for h in hits:
        print("  BARE NUMBER", h)
    if bad or undefined or hits:
        print("check_claims: FAILED")
        return 1
    lines = ["% generated by paper/check_claims.py after every claim matched its source -- do not edit",
             "\\makeatletter",
             "\\newcommand{\\val}[1]{\\@ifundefined{val@#1}{\\PackageError{claims}{unknown claim id #1}{}}"
             "{\\@nameuse{val@#1}}}"]
    for r in rows:
        lines.append(f"\\@namedef{{val@{r['id']}}}{{{tex_value(r['value'])}}}")
    lines.append("\\makeatother")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("check_claims: PASSED (numbers.tex written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
