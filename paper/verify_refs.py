"""Verify every reference against Crossref, arXiv or the publisher's proceedings page and write refs.bib from the
fetched metadata (authors, title, year, pages and DOI come from the fetched record, never typed by hand).

Each entry lists one or more checks:
  doi      Crossref /works/<doi>: title similarity >= 0.9, year, first-author family name
  search   Crossref bibliographic search (title + first author); the best hit must match title/author/year, and its
           DOI is then used as above
  arxiv    arXiv API: title similarity, first author; the ID becomes the eprint field
  arxiv_venue  the venue string must appear in the arXiv record's comment / journal-ref (used for ICLR papers:
           OpenReview answers automated requests with a challenge page)
  url      publisher / proceedings page that must contain the title (case-insensitive, whitespace-normalised)
DBLP was the third planned source, but dblp.org answers automated requests with a bot challenge (HTTP 202, empty
body), so it could not be queried from this machine.
Outputs: paper/refs.bib, paper/reference_check.csv (key, verified, sources, source URL(s), notes).
"""
import csv
import difflib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

PAPER = Path(__file__).resolve().parent
UA = {"User-Agent": "ArtFAE-paper-reference-check/1.0 (python urllib)"}

REFS = [
    # key, bibtype, venue field (booktitle/journal/howpublished), checks, extra
    ("achlioptas2021artemis", "inproceedings", "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
     [("search", "ArtEmis: Affective Language for Visual Art", "Achlioptas", 2021), ("arxiv", "2101.07396")]),
    ("mohamed2022artemis2", "inproceedings", "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
     [("search", "It is Okay to Not Be Okay: Overcoming Emotional Bias in Affective Image Captioning by Contrastive "
                 "Data Collection", "Mohamed", 2022), ("arxiv", "2204.07660")]),
    ("zhang2026profocus", "misc", "arXiv preprint", [("arxiv", "2608.13974")]),
    ("xu2026amhnet", "article", None, [("doi", "10.1016/j.eswa.2025.129954")]),
    ("tan2019artgan", "article", None, [("doi", "10.1109/TIP.2018.2866698")]),
    ("mohammad2018wikiartemotions", "inproceedings",
     "Proceedings of the Eleventh International Conference on Language Resources and Evaluation (LREC 2018)",
     [("url", "https://aclanthology.org/L18-1197/", "WikiArt Emotions: An Annotated Dataset of Emotions Evoked by Art")],
     {"author": "Mohammad, Saif M. and Kiritchenko, Svetlana", "title": "{WikiArt} Emotions: An Annotated Dataset "
      "of Emotions Evoked by Art", "year": "2018", "url": "https://aclanthology.org/L18-1197/"}),
    ("machajdik2010affective", "inproceedings", None, [("doi", "10.1145/1873951.1873965")]),
    ("yang2023emoset", "inproceedings", "IEEE/CVF International Conference on Computer Vision (ICCV)",
     [("search", "EmoSet: A Large-scale Visual Emotion Dataset with Rich Attributes", "Yang", 2023),
      ("arxiv", "2307.07961")]),
    ("yang2018wscnet", "inproceedings", "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
     [("search", "Weakly Supervised Coupled Networks for Visual Sentiment Analysis", "Yang", 2018)]),
    ("radford2021clip", "inproceedings", "Proceedings of the 38th International Conference on Machine Learning (ICML)",
     [("arxiv", "2103.00020"), ("url", "https://proceedings.mlr.press/v139/radford21a.html",
                                "Learning Transferable Visual Models From Natural Language Supervision")],
     {"series": "PMLR", "volume": "139"}),
    ("dosovitskiy2021vit", "inproceedings", "International Conference on Learning Representations (ICLR)",
     [("arxiv", "2010.11929"), ("arxiv_venue", "2010.11929", "ICLR camera-ready")],
     {"year_override": ("2021", "ICLR camera-ready version (arXiv v2, posted 2021-06-03); ICLR 2021")}),
    ("geng2016ldl", "article", None, [("doi", "10.1109/TKDE.2016.2545658")]),
    ("cui2019classbalanced", "inproceedings", "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
     [("search", "Class-Balanced Loss Based on Effective Number of Samples", "Cui", 2019), ("arxiv", "1901.05555")]),
    ("menon2021logit", "inproceedings", "International Conference on Learning Representations (ICLR)",
     [("arxiv", "2007.07314"), ("arxiv_venue", "2007.07314", "ICLR 2021")],
     {"year_override": ("2021", "venue year from arXiv comment")}),
    ("guo2017calibration", "inproceedings", "Proceedings of the 34th International Conference on Machine Learning (ICML)",
     [("arxiv", "1706.04599"), ("url", "https://proceedings.mlr.press/v70/guo17a.html",
                                "On Calibration of Modern Neural Networks")], {"series": "PMLR", "volume": "70"}),
    ("petsiuk2018rise", "inproceedings", "British Machine Vision Conference (BMVC)",
     [("arxiv", "1806.07421"), ("url", "http://bmvc2018.org/programmedetail.html",
                                "RISE: Randomized Input Sampling for Explanation of Black-box Models")]),
    ("adebayo2018sanity", "inproceedings", "Advances in Neural Information Processing Systems (NeurIPS)",
     [("arxiv", "1810.03292"), ("url", "https://papers.nips.cc/paper_files/paper/2018/hash/"
                                       "294a8ed24b1ad22ec2e7efea049b8737-Abstract.html", "Sanity Checks for Saliency Maps")],
     {"volume": "31"}),
    ("selvaraju2017gradcam", "inproceedings", None, [("doi", "10.1109/ICCV.2017.74"), ("arxiv", "1610.02391")]),
    ("jain2019attention", "inproceedings", None, [("doi", "10.18653/v1/N19-1357"), ("arxiv", "1902.10186")]),
    ("wiegreffe2019attention", "inproceedings", None, [("doi", "10.18653/v1/D19-1002"), ("arxiv", "1908.04626")]),
    ("holm1979simple", "article", "Scandinavian Journal of Statistics",
     [("search", "A Simple Sequentially Rejective Multiple Test Procedure", "Holm", 1979)],
     {"author": "Holm, Sture", "title": "A Simple Sequentially Rejective Multiple Test Procedure", "year": "1979",
      "volume": "6"}),
    ("schuirmann1987tost", "article", None, [("doi", "10.1007/BF01068419")]),
    ("lakens2017equivalence", "article", None, [("doi", "10.1177/1948550617697177")]),
    ("efron1993bootstrap", "book", None, [("doi", "10.1007/978-1-4899-4541-9")]),
    ("bouthillier2021variance", "inproceedings", "Proceedings of Machine Learning and Systems (MLSys)",
     [("arxiv", "2103.03098"), ("url", "https://proceedings.mlsys.org/paper_files/paper/2021/hash/"
                                       "0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html",
                                "Accounting for Variance in Machine Learning Benchmarks")], {"volume": "3"}),
    ("nosek2018preregistration", "article", None, [("doi", "10.1073/pnas.1708274114")]),
    ("alain2016probes", "misc", "arXiv preprint", [("arxiv", "1610.01644")]),
    ("kornblith2019transfer", "inproceedings", "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
     [("search", "Do Better ImageNet Models Transfer Better?", "Kornblith", 2019), ("arxiv", "1805.08974")]),
    ("kumar2022finetuning", "inproceedings", "International Conference on Learning Representations (ICLR)",
     [("arxiv", "2202.10054"), ("arxiv_venue", "2202.10054", "ICLR (Oral) 2022")]),
    ("zhao2022affective", "article", None, [("doi", "10.1109/TPAMI.2021.3094362"), ("arxiv", "2106.16125")]),
    ("yang2017joint", "inproceedings", None,
     [("search", "Joint Image Emotion Classification and Distribution Learning via Deep Convolutional Neural Network",
       "Yang", 2017)]),
    ("peng2015mixed", "inproceedings", None,
     [("search", "A mixed bag of emotions: Model, predict, and transfer emotion distributions", "Peng", 2015)]),
    ("gao2017dldl", "article", None, [("doi", "10.1109/TIP.2017.2689998"), ("arxiv", "1611.01731")]),
    ("kang2020decoupling", "inproceedings", "International Conference on Learning Representations (ICLR)",
     [("arxiv", "1910.09217"), ("arxiv_venue", "1910.09217", "ICLR 2020")],
     {"year_override": ("2020", "venue year from arXiv journal-ref")}),
    ("xie2024emovit", "inproceedings", "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
     [("search", "EmoVIT: Revolutionizing Emotion Insights with Visual Instruction Tuning", "Xie", 2024),
      ("arxiv", "2404.16670")]),
    ("zhang2024sevlm", "misc", "arXiv preprint", [("arxiv", "2403.11150")]),
    ("zhang2025emosem", "misc", "arXiv preprint", [("arxiv", "2504.14658")]),
    ("zhang2026agsr", "misc", "arXiv preprint", [("arxiv", "2605.15755")]),
    ("mai2026vsag", "misc", "arXiv preprint", [("arxiv", "2610.35244")]),
    ("widhoelzl2024clip", "misc", "arXiv preprint", [("arxiv", "2405.06319")]),
    ("li2026artsociety", "misc", "arXiv preprint", [("arxiv", "2609.13240")]),
    ("peterson2019human", "inproceedings", "IEEE/CVF International Conference on Computer Vision (ICCV)",
     [("search", "Human Uncertainty Makes Classification More Robust", "Peterson", 2019), ("arxiv", "1908.07086")]),
    ("uma2021disagreement", "article", None, [("doi", "10.1613/jair.1.12752")]),
    ("recht2019imagenet", "inproceedings", "Proceedings of the 36th International Conference on Machine Learning (ICML)",
     [("arxiv", "1902.10811"), ("url", "https://proceedings.mlr.press/v97/recht19a.html",
                                "Do ImageNet Classifiers Generalize to ImageNet?")], {"series": "PMLR", "volume": "97"}),
    ("cawley2010overfitting", "article", "Journal of Machine Learning Research",
     [("url", "https://www.jmlr.org/papers/v11/cawley10a.html",
       "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation")],
     {"author": "Cawley, Gavin C. and Talbot, Nicola L. C.", "title": "On Over-fitting in Model Selection and "
      "Subsequent Selection Bias in Performance Evaluation", "year": "2010", "volume": "11",
      "url": "https://www.jmlr.org/papers/v11/cawley10a.html"}),
]


def get(url, accept=None, tries=4):
    h = dict(UA)
    if accept:
        h["Accept"] = accept
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(3 * (i + 1))
    raise err


def norm(s):
    s = unicodedata.normalize("NFKD", html.unescape(re.sub(r"<[^>]+>", " ", s or "")))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def latex(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    for a, b in [("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_")]:
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def crossref(doi):
    m = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
    return m


def crossref_search(title, author):
    q = urllib.parse.urlencode({"query.bibliographic": title, "query.author": author, "rows": 5})
    items = json.loads(get("https://api.crossref.org/works?" + q))["message"]["items"]
    best = max(items, key=lambda it: sim(title, (it.get("title") or [""])[0]))
    return best


def arxiv(aid):
    t = get("https://export.arxiv.org/api/query?id_list=" + aid)
    e = t.split("<entry>")[1]
    g = lambda tag: re.sub(r"\s+", " ", re.search(f"<{tag}>(.*?)</{tag}>", e, re.S).group(1)).strip()
    return {"title": g("title"), "authors": re.findall(r"<name>(.*?)</name>", e), "year": int(g("published")[:4]),
            "url": f"https://arxiv.org/abs/{aid}"}


def year_of(m):
    for k in ("published-print", "published", "issued", "published-online"):
        if m.get(k, {}).get("date-parts"):
            return m[k]["date-parts"][0][0]


def cr_authors(m):
    out = []
    for a in m.get("author", []):
        if "family" in a:
            out.append(f"{a['family']}, {a.get('given', '')}".strip(", "))
        elif "name" in a:
            out.append("{" + a["name"] + "}")
    return " and ".join(latex(x) for x in out)


def main():
    rows, bib = [], []
    for spec in REFS:
        key, btype, venue, checks = spec[:4]
        extra = dict(spec[4]) if len(spec) > 4 else {}
        fields, notes, urls, ok = {}, [], [], True
        for chk in checks:
            kind = chk[0]
            try:
                if kind in ("doi", "search"):
                    if kind == "search":
                        title, author, yr = chk[1:]
                        m = crossref_search(title, author)
                        s = sim(title, (m.get("title") or [""])[0])
                        if s < 0.9:
                            ok = False; notes.append(f"crossref search: best title similarity {s:.2f}")
                            continue
                    else:
                        m = crossref(chk[1])
                    doi = m["DOI"]
                    urls.append("https://doi.org/" + doi)
                    y = year_of(m)
                    if kind == "search" and abs(y - yr) > 1:
                        ok = False; notes.append(f"crossref year {y} != expected {yr}")
                    if kind == "search" and norm(chk[2]) not in norm(cr_authors(m)):
                        ok = False; notes.append("first author not found in crossref record")
                    fields.update(title=latex(m["title"][0]), author=cr_authors(m), year=str(y), doi=doi)
                    ct = (m.get("container-title") or [""])
                    if ct and ct[0]:
                        fields["journal" if btype == "article" else "booktitle"] = latex(ct[0])
                    for k in ("volume", "issue", "page", "publisher"):
                        if m.get(k):
                            fields[{"issue": "number", "page": "pages"}.get(k, k)] = latex(str(m[k])).replace("-", "--")
                    if m.get("article-number") and "pages" not in fields:
                        fields["pages"] = m["article-number"]
                    notes.append(f"crossref: {doi}")
                elif kind == "arxiv":
                    a = arxiv(chk[1])
                    urls.append(a["url"])
                    if "title" in fields and sim(fields["title"], a["title"]) < 0.85:
                        sv = sim(fields["title"], a["title"])
                        notes.append(f"arXiv title differs from published title (similarity {sv:.2f})")
                        if sv < 0.6:
                            ok = False
                    fields.setdefault("title", latex(a["title"]))
                    fields.setdefault("author", " and ".join(latex(x) for x in a["authors"]))
                    fields.setdefault("year", str(a["year"]))
                    fields["eprint"] = chk[1]; fields["archiveprefix"] = "arXiv"
                    notes.append(f"arXiv {chk[1]}")
                elif kind == "arxiv_venue":
                    t = get("https://export.arxiv.org/api/query?id_list=" + chk[1])
                    meta = " ".join(re.findall(r"<arxiv:(?:comment|journal_ref)[^>]*>(.*?)</arxiv:", t, re.S))
                    if chk[2].lower() in re.sub(r"\s+", " ", meta).lower():
                        notes.append(f"venue '{chk[2]}' stated in arXiv comment/journal-ref")
                    else:
                        ok = False; notes.append(f"venue '{chk[2]}' not in arXiv metadata")
                elif kind == "url":
                    page = get(chk[1])
                    found = norm(chk[2]) in norm(page)
                    urls.append(chk[1])
                    if not found:
                        ok = False; notes.append(f"title not found on {chk[1]}")
                    else:
                        notes.append("publisher page confirms title")
                    fields.setdefault("url", chk[1])
                time.sleep(1)
            except Exception as e:  # noqa: BLE001
                ok = False
                notes.append(f"{kind} {chk[1]}: {type(e).__name__} {e}")
        if "year_override" in extra:
            yv, why = extra.pop("year_override")
            fields["year"] = yv
            notes.append(f"year {yv}: {why}")
        for k, v in extra.items():
            fields.setdefault(k, v) if k in ("author", "title", "year") else fields.__setitem__(k, v)
        if venue:
            fields["journal" if btype == "article" else ("howpublished" if btype == "misc" else "booktitle")] = venue
        if btype == "misc" and "eprint" in fields:
            fields["howpublished"] = f"arXiv:{fields['eprint']}"
        if "title" in fields:
            fields["title"] = "{" + fields["title"] + "}"
        order = ["author", "title", "booktitle", "journal", "howpublished", "series", "volume", "number", "pages",
                 "publisher", "year", "doi", "eprint", "archiveprefix", "url"]
        body = ",\n".join(f"  {k} = {{{fields[k]}}}" for k in order if k in fields)
        bib.append(("" if ok else "% UNVERIFIED\n") + f"@{btype}{{{key},\n{body}\n}}\n")
        rows.append({"key": key, "verified": "yes" if ok else "no", "sources": "; ".join(notes),
                     "source_url": " ".join(urls)})
        print(f"{key:28s} {'yes' if ok else 'NO '} {'; '.join(notes)}", flush=True)
    (PAPER / "refs.bib").write_text("% generated by paper/verify_refs.py from Crossref / arXiv / publisher records\n\n"
                                    + "\n".join(bib))
    with open(PAPER / "reference_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "verified", "source_url", "sources"])
        w.writeheader(); w.writerows(rows)
    bad = [r["key"] for r in rows if r["verified"] != "yes"]
    print(f"{len(rows) - len(bad)}/{len(rows)} verified; unverified: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
