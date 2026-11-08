# CHANGES — TIIS revision (branch `tiis-revision`)

Repository: `paper/` was not under version control. It was initialised on 2026-11-06 with the untouched
source as the baseline commit on `main` (3ebb59c, compiles to 47 pages, elsarticle preprint 12 pt);
all revision work is on `tiis-revision`. `runs/`, `src/` and the data live outside this repository and
are read only. Build: `tectonic -X compile main.tex` (tectonic 0.15; no pdflatex/bibtex/pandoc installed).

Open author items are marked `\todo{...}` (a red **[TODO: …]** in the PDF). Exception: inside the two
`\affiliation` blocks they are plain text `[TODO: …]`, because elsarticle's affiliation fields reject any
macro (`Use of \@uad doesn't match its definition`). `grep -rn TODO` finds both kinds.

## Phase 1 — Author information

| where | change | why |
|---|---|---|
| `main.tex` front matter | Authors: Nawazish Hussain (e-mail nawazishpatana@gmail.com, ORCID 0009-0008-6376-6851) and Shih-yun Lu (lucia@mail.ntcu.edu.tw), both National Taichung University of Education, Taichung, Taiwan; departments as TODO (Lu: "AI New Media Art Lab" to confirm) | author information was placeholders |
| `main.tex` `\cortext` | corresponding-author mark kept on Hussain; TODO to confirm it with Prof. Lu; TODO to confirm author order | per instructions |
| `main.tex` `\journal` | "(target journal to be decided)" → "KSII Transactions on Internet and Information Systems" | target journal decided |
| `main.tex` preamble | `\todo{}` macro (robust, red, bold) | visible open items |
| `sections/10_backmatter.tex` CRediT | `[Supervisor name]` → Shih-yun Lu: Supervision, Writing – review & editing + TODO further roles | placeholder |
| `sections/10_backmatter.tex` competing interest | "The authors declare no competing interests." + TODO CONFIRM | placeholder |
| `sections/10_backmatter.tex` acknowledgements | TEEP sentence kept; funding placeholder → TODO (source and grant number, or no specific funding) | placeholder |
| `sections/10_backmatter.tex` generative-AI declaration | draft sentence with TODO tool names / purpose + TODO "must be accurate" | placeholder |
| `sections/12_biographies.tex` (new), input at the very end of `main.tex` | Author Biographies: Hussain's text as supplied; Lu as TODO | TIIS requires author profiles |

Result: 48 pages (+1, the biographies), 0 undefined citations/references, 12 TODOs printed (p. 1, 36, 37, 48).
Note: in the elsarticle preprint footer the long journal name runs into the date ("…SystemsNovember 6,
2026"); cosmetic, elsarticle-only, disappears in the Word version (Phase 5).
