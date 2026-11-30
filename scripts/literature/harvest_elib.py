"""Harvest OPUS (elib.uni-stuttgart.de, DSpace 8.5) for the thesis literature corpus.

Two jobs:
  A. try to find the 83 papers that still have no PDF by title search in OPUS,
  B. grow the corpus with relevant open-access Uni Stuttgart works (mostly theses) on the thesis topics.

New items are appended to literature/papers.json with theme "stuttgart_opus" and provenance "elib", and
all index files (papers.csv, bibtex.bib, by_theme/, README.md) are regenerated. Re-running is idempotent:
previous OPUS entries are dropped first.

Run:
    C:\\per\\thesis\\.venv\\Scripts\\python.exe scripts\\literature\\harvest_elib.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import ssl
import time
import urllib.parse
import urllib.request

ROOT = r"C:\per\thesis\literature"
PDFS = os.path.join(ROOT, "pdfs")
BASE = "https://elib.uni-stuttgart.de/server/api"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

TOPIC_QUERIES = [
    # thesis-core topics first
    "humanoid manipulation", "humanoid locomotion", "loco-manipulation", "whole-body control",
    "gaussian splatting", "gaussian splatting slam", "visual slam", "robot navigation",
    "risk-aware planning", "conformal prediction", "uncertainty robot", "reinforcement learning robot",
    "motion planning robot", "humanoid robot", "legged robot locomotion", "teleoperation humanoid",
    "neural rendering robot", "semantic mapping", "object navigation", "collision avoidance robot",
]
MAX_PER_QUERY = 40
MAX_NEW = 120

STRONG = re.compile(
    r"humanoid|legged|quadruped|loco[- ]?manipulat|locomotion|manipulat|slam|gaussian|splat|radiance|"
    r"navigation|path planning|motion planning|whole[- ]body|teleoperat|conformal|reinforcement learning|"
    r"uncertainty|semantic map|object navigation|collision avoid|visual odometry|relocali", re.I)


def slug(s: str, n: int = 45) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:n]


def norm_tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2}


def get_json(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=40, context=CTX) as r:
                return json.loads(r.read().decode("utf-8", "ignore"))
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                print(f"  ! {exc} :: {url[:110]}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def get_bytes(url: str, retries: int = 2):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90, context=CTX) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            time.sleep(1.0 * (attempt + 1))
    return b""


def search(query: str, size: int = 25, page: int = 1):
    q = urllib.parse.quote(query)
    d = get_json(f"{BASE}/discover/search/objects?query={q}&size={size}&page={page}")
    if not d:
        return []
    try:
        return d["_embedded"]["searchResult"]["_embedded"]["objects"]
    except Exception:  # noqa: BLE001
        return []


def meta(item, key, join=False):
    vals = [v.get("value", "") for v in (item.get("metadata", {}).get(key) or [])]
    if join:
        return "; ".join(vals)
    return vals[0] if vals else ""


def relevant(item) -> bool:
    text = (meta(item, "dc.title") + " " + meta(item, "dc.description.abstract"))[:1500]
    return bool(STRONG.search(text))


def pdf_bitstream(item):
    """Return (filename, content_url) of the first PDF in the ORIGINAL bundle."""
    links = item.get("_links") or {}
    if "bundles" not in links:
        return None
    bundles = get_json(links["bundles"]["href"])
    if not bundles:
        return None
    for b in bundles.get("_embedded", {}).get("bundles", []):
        if b.get("name") != "ORIGINAL":
            continue
        bs = get_json(b["_links"]["bitstreams"]["href"])
        if not bs:
            continue
        for x in bs.get("_embedded", {}).get("bitstreams", []):
            nm = x.get("name", "")
            size = x.get("sizeBytes") or 0
            if (nm.lower().endswith(".pdf") or "pdf" in nm.lower()) and 20000 < size < 80_000_000:
                return nm, x["_links"]["content"]["href"]
    return None


def download_pdf(content_url: str, filename: str) -> bool:
    path = os.path.join(PDFS, filename)
    if os.path.exists(path) and os.path.getsize(path) > 20_000:
        return True
    data = get_bytes(content_url)
    if data.startswith(b"%PDF") and len(data) > 20_000:
        with open(path, "wb") as f:
            f.write(data)
        return True
    return False


def write_indexes(rows):
    with open(os.path.join(ROOT, "papers.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(ROOT, "papers.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    from collections import Counter

    themes = Counter(r["theme"] for r in rows)
    years = Counter(r["year"] for r in rows)
    with open(os.path.join(ROOT, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Literature corpus (citation-chained + OPUS)\n\n")
        f.write(f"{len(rows)} entries, {sum(1 for r in rows if r.get('pdf'))} with a local PDF.\n\n")
        f.write("Built by `scripts/literature/build_literature.py` (OpenAlex citation chaining from ~105 curated "
                "seeds: ancestors, children, children-of-children), then extended with open-access works from the "
                "Uni Stuttgart repository OPUS (`harvest_elib.py`, theme `stuttgart_opus`).\n\n")
        f.write("| file | content |\n|---|---|\n")
        f.write("| `papers.csv` / `papers.json` | one row per entry: theme, provenance, year, venue, citations, DOI, OA url, local PDF |\n")
        f.write("| `bibtex.bib` | BibTeX for all entries |\n")
        f.write("| `by_theme/*.md` | reading lists per theme, sorted by citations |\n")
        f.write("| `pdfs/` | open-access PDFs |\n")
        f.write("| `missing_papers.csv` | papers still without a PDF (DOI + candidate URLs) |\n")
        f.write("| `_cache/` | raw OpenAlex/OPUS responses |\n\n")
        f.write("## Entries per theme\n\n")
        for t, n in themes.most_common():
            f.write(f"- {t}: {n}\n")
        f.write("\n## By year\n\n")
        for y in sorted(years):
            f.write(f"- {y}: {years[y]}\n")
        f.write("\nNote: `stuttgart_opus` entries are mainly master/PhD theses from Uni Stuttgart; they are "
                "clearly marked so they can be cited or excluded as needed.\n")

    by_theme = os.path.join(ROOT, "by_theme")
    os.makedirs(by_theme, exist_ok=True)
    for theme in sorted({r["theme"] for r in rows}):
        items = [r for r in rows if r["theme"] == theme]
        with open(os.path.join(by_theme, theme + ".md"), "w", encoding="utf-8") as f:
            f.write(f"# {theme} ({len(items)} entries)\n\n")
            for r in sorted(items, key=lambda x: (-x["citations"], -int(x["year"] or 0))):
                line = (f"- {r['year']} — **{r['title']}** ({r['venue'] or 'preprint'}), "
                        f"{r['citations']} citations, {r['provenance']}")
                if r.get("pdf"):
                    line += f", [pdf](pdfs/{r['pdf']})"
                f.write(line + "\n")

    with open(os.path.join(ROOT, "bibtex.bib"), "w", encoding="utf-8") as f:
        for r in rows:
            last = (r["authors"][0].split()[-1] if r.get("authors") else "anon")
            key = f"{slug(last)}{r['year']}_{slug(r['title'], 25)}"
            authors = " and ".join(r.get("authors") or []) or "Unknown"
            f.write(f"@misc{{{key},\n  title = {{{r['title']}}},\n  author = {{{authors}}},\n"
                    f"  year = {{{r['year']}}},\n  howpublished = {{{r['venue']}}},\n"
                    f"  doi = {{{r.get('doi','')}}},\n  note = {{{r['theme']}; {r['provenance']}}}\n}}\n\n")


def main() -> int:
    os.makedirs(PDFS, exist_ok=True)
    rows = [r for r in json.load(open(os.path.join(ROOT, "papers.json"), encoding="utf-8"))
            if r.get("theme") != "stuttgart_opus"]  # idempotent re-run: drop previous OPUS entries
    have_titles = {r["title"].lower().strip() for r in rows}
    have_dois = {r["doi"].lower() for r in rows if r.get("doi")}
    next_nr = max(r["nr"] for r in rows) + 1
    print(f"[elib] base corpus: {len(rows)} entries")

    # ---- A: missing PDFs, title search
    missing = [r for r in rows if not r.get("pdf")]
    print(f"[elib] A: {len(missing)} missing PDFs, title search")
    resolved = 0
    for r in missing:
        q = " ".join(r["title"].split()[:8])
        hits = search(q, size=10)
        want = norm_tokens(r["title"])
        for h in hits:
            it = h.get("_embedded", {}).get("indexableObject", {})
            if not it:
                continue
            got = norm_tokens(meta(it, "dc.title") or it.get("name", ""))
            if not want or not got:
                continue
            jac = len(want & got) / len(want | got)
            if jac < 0.72:
                continue
            y = meta(it, "dc.date.issued")
            if y and r.get("year") and abs(int(y[:4]) - int(r["year"])) > 1:
                continue
            pdf = pdf_bitstream(it)
            if not pdf:
                continue
            fname = f"{r['id']}_{r['year']}_{slug(r['title'])}.pdf"
            if download_pdf(pdf[1], fname):
                r["pdf"] = fname
                r["oa_url"] = f"https://elib.uni-stuttgart.de/handle/{it.get('handle', '')}"
                resolved += 1
                print(f"[elib] A: resolved {r['id']} <- {it.get('name','')[:60]}")
            break
    print(f"[elib] A: {resolved} missing PDFs resolved via OPUS")

    # ---- B: topical harvest
    print("[elib] B: topical harvest")
    new_rows = []
    for q in TOPIC_QUERIES:
        added = 0
        for page in (1, 2):
            objs = search(q, size=25, page=page)
            if not objs:
                break
            for o in objs:
                if len(new_rows) >= MAX_NEW:
                    break
                it = o.get("_embedded", {}).get("indexableObject", {})
                if not it or not it.get("discoverable", True):
                    continue
                title = meta(it, "dc.title") or it.get("name", "")
                key = title.lower().strip()
                if not title or key in have_titles:
                    continue
                if not relevant(it):
                    continue
                doi = meta(it, "dc.identifier.doi").replace("https://doi.org/", "")
                if doi and doi.lower() in have_dois:
                    continue
                pdf = pdf_bitstream(it)
                if not pdf:
                    continue
                year = (meta(it, "dc.date.issued") or "")[:4]
                try:
                    year = int(year)
                except ValueError:
                    year = 0
                item_type = meta(it, "dc.type") or "thesis"
                fname = f"elib-{it['uuid'][:8]}_{year}_{slug(title)}.pdf"
                if not download_pdf(pdf[1], fname):
                    continue
                authors = [a.get("value", "") for a in (it.get("metadata", {}).get("dc.contributor.author") or [])][:6]
                new_rows.append({
                    "nr": next_nr, "theme": "stuttgart_opus", "provenance": f"elib ({q})", "why": "elib",
                    "id": f"elib-{it['uuid'][:8]}", "doi": doi, "title": title, "year": year,
                    "venue": f"OPUS Uni Stuttgart ({item_type})", "citations": 0, "authors": authors,
                    "oa_url": f"https://elib.uni-stuttgart.de/handle/{it.get('handle', '')}",
                    "type": item_type, "refs": 0, "pdf": fname,
                })
                next_nr += 1
                have_titles.add(key)
                if doi:
                    have_dois.add(doi.lower())
                added += 1
        print(f"[elib] B: '{q}' -> +{added}", flush=True)
        if len(new_rows) >= MAX_NEW:
            break

    print(f"[elib] B: {len(new_rows)} new open-access works added")
    rows.extend(new_rows)
    write_indexes(rows)

    still = [r for r in rows if not r.get("pdf") and r["theme"] != "stuttgart_opus"]
    with open(os.path.join(ROOT, "missing_pdfs.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["nr", "year", "title", "doi", "venue"])
        for r in still:
            wr.writerow([r["nr"], r["year"], r["title"], r["doi"], r["venue"]])
    with open(os.path.join(ROOT, "elib_harvest_log.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "year", "title", "type", "pdf"])
        for r in new_rows:
            wr.writerow([r["id"], r["year"], r["title"], r["type"], r["pdf"]])

    keep = {r["pdf"] for r in rows if r.get("pdf")}
    orphans = 0
    for fn in os.listdir(PDFS):
        if fn.endswith(".pdf") and fn not in keep:
            os.remove(os.path.join(PDFS, fn))
            orphans += 1

    print(f"[elib] done: corpus now {len(rows)} entries, {sum(1 for r in rows if r.get('pdf'))} PDFs "
          f"(removed {orphans} orphans), {len(still)} original papers still missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
