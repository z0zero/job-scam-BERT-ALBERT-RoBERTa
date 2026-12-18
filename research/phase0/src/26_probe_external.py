"""R3 probe 26: reviewer numbers computed on data other than EMSCAD.

1. Mafindo fact-checks (attack 4.1, judge): Hugging Face dataset
   ``umn-cyber/mafindo-2024``, file ``mafindo/mafindo_raw.csv``, pinned to
   revision e9608acb2db7d70945679b2f91854cb0ebce66fe.  Public, not gated, no
   credentials.  Downloaded to ``data/mafindo/`` (git-ignored, never committed);
   the licence text is recorded as found (the dataset card).  Job-vacancy items
   are selected with the reviewer's title regex (``adv/scripts/a1.py``,
   written out below), and the heuristic rates of ``a2.py`` / ``a3.py`` are
   recomputed with their patterns.
2. TurnBackHoax scrape (attack 4.0): ``Rifky/indonesian-hoax-news``.  The
   environment has no parquet reader, so the title counts are taken from the
   Hugging Face datasets-server ``/filter`` endpoint (DuckDB
   ``"title" ILIKE '%term%'``: case-insensitive substring); only the counts are
   stored.
3. Djinni job descriptions (attack 0.1): ``lang-uk/recruitment-dataset-job-
   descriptions-english``, the 100 rows at offset 5000 served by the
   datasets-server ``/rows`` endpoint (the offset is stated in the v1 search
   record).  Saved to ``data/djinni/``.  Contact regexes are this script's
   (the reviewer's were not recorded) and are written out below.

Output: ``results/rp26_external.json``.  Network: huggingface.co and
datasets-server.huggingface.co.  ``--offline`` reuses the local files.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

import common as C
import rp_common as R

UA = "phase0-reviewer-probes/1.0 (python-urllib)"
MAFINDO_REPO = "umn-cyber/mafindo-2024"
MAFINDO_REV = "e9608acb2db7d70945679b2f91854cb0ebce66fe"
MAFINDO_FILE = "mafindo/mafindo_raw.csv"
MAFINDO_DIR = C.DATA_DIR / "mafindo"
DJINNI_REPO = "lang-uk/recruitment-dataset-job-descriptions-english"
DJINNI_DIR = C.DATA_DIR / "djinni"
RIFKY_REPO = "Rifky/indonesian-hoax-news"

# ---- reviewer patterns (adv/scripts/a1.py, a2.py, a3.py; attack 4.1), verbatim ----
TITLE_JOB = r"lowongan|\bloker\b|rekrutmen|rekrutment|recruitment|lowker|penerimaan (?:karyawan|pegawai|calon)|\bkerja paruh waktu|freelance|part ?time"
TITLE_JOB_STRICT = r"lowongan|\bloker\b|rekrutmen|recruitment|lowker"
A2 = {
    "narasi_opens_as_paraphrase": ("content_start", r"^[“\"']?\s*(?:telah |sebuah |)?(?:beredar|akun|unggahan|sebuah|pengguna|tersebar|muncul|terdapat|ada sebuah|viral)"),
    "narasi_meta_words": ("content", r"beredar|mencatut|mengatasnamakan|diklaim|mengunggah"),
    "narasi_mobile_number": ("content", r"(?:\+62|62|0)8\d{7,11}"),
    "narasi_url_or_domain": ("content", r"https?://|www\.|bit\.ly|\.com|\.id\b|\.info|\.site|\.xyz"),
    "narasi_email": ("content", r"@\w+\."),
    "narasi_wa_telegram": ("content", r"whatsapp|\bwa\b|telegram"),
    "narasi_fee_payment_travel": ("content", r"biaya|transfer|bayar|deposit|setor|travel|akomodasi|tiket"),
    "narasi_salary": ("content", r"gaji|rp\.? ?\d|juta"),
    "debunk_fee_payment_travel": ("fact", r"biaya|transfer|bayar|deposit|setor|travel|akomodasi|tiket|pungut"),
    "debunk_official_clarification_or_channel": ("fact", r"klarifikasi|akun resmi|situs resmi|laman resmi|website resmi|resmi"),
    "debunk_link_phishing_personal_data": ("fact", r"phishing|data pribadi|tautan|link"),
    "debunk_impersonation_wording": ("fact", r"mencatut|mengatasnamakan|akun palsu|tiruan|bukan akun resmi|palsu"),
    "task_parttime_style_content_or_debunk": ("both", r"paruh waktu|part ?time|freelance|like|follow|tugas|komisi|misi"),
    "overseas_placement_content_or_debunk": ("both", r"luar negeri|kamboja|myanmar|malaysia|jepang|korea|taiwan|pmi|tki"),
    "refs_social_media_url": ("references", r"instagram\.com|twitter\.com|x\.com|facebook\.com"),
    "refs_careers_or_gov_url": ("references", r"karir|career|rekrut|recruit|\.go\.id|bumn"),
    "refs_news_media": ("references", r"kompas|detik|liputan6|tempo|medcom|tribun|antaranews|suara\.com|merdeka|cnn"),
    "debunk_org_denies_posting": ("fact", r"tidak pernah|tidak (?:sedang )?membuka|bukan (?:dari|berasal)|tidak benar|membantah|menegaskan|memastikan"),
    "debunk_mentions_genuine_channel": ("fact", r"lowongan (?:resmi|asli)|sedang membuka|memang membuka|benar membuka|rekrutmen resmi hanya|hanya melalui"),
}

# ---- Djinni contact patterns (this script; the reviewer's were not recorded) ----
DJINNI_PATTERNS = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "url": r"https?://\S+|www\.\S+",
    "url_or_bare_domain": r"https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|io|net|org|ua|co|dev|ai)\b",
    "messaging_app": r"(?i)\b(?:whatsapp|telegram|viber|signal|skype|wechat)\b",
}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def mafindo(offline: bool) -> dict:
    MAFINDO_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = MAFINDO_DIR / "mafindo_raw.csv"
    card_path = MAFINDO_DIR / "README.md"
    base = f"https://huggingface.co/datasets/{MAFINDO_REPO}/resolve/{MAFINDO_REV}"
    fetched = {}
    if not offline:
        for path, name in ((csv_path, MAFINDO_FILE), (card_path, "README.md")):
            if not path.exists():
                path.write_bytes(get(f"{base}/{name}"))
                fetched[name] = True
    info = dict(repo=MAFINDO_REPO, revision=MAFINDO_REV, file=MAFINDO_FILE, url=f"{base}/{MAFINDO_FILE}",
                bytes=csv_path.stat().st_size, sha256=C.sha256_file(csv_path),
                licence_text_as_found=card_path.read_text(encoding="utf-8"),
                licence_note=("The card's front matter says 'license: mit'. This is the uploader's declaration; the "
                              "fact-check texts come from Mafindo / TurnBackHoax, whose own reuse terms were not found."),
                committed=False)
    df = pd.read_csv(csv_path, low_memory=False)
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    title = df["title"].fillna("").str.lower()
    job_mask = title.str.contains(TITLE_JOB, regex=True)
    job = df[job_mask].copy()
    n = len(job)
    cl, fl = job["content"].fillna("").str.lower(), job["fact"].fillna("").str.lower()
    rl = job["references"].fillna("").str.lower()
    src = {"content": cl, "content_start": cl.str.strip(), "fact": fl, "references": rl, "both": cl + fl}
    rates = {}
    for name, (field, pat) in A2.items():
        m = src[field].str.contains(pat, regex=True)
        rates[name] = dict(field=field, pattern=pat, count=int(m.sum()), pct=100 * float(m.mean()))
    para = src["content_start"].str.contains(A2["narasi_opens_as_paraphrase"][1], regex=True)
    meta = cl.str.contains(A2["narasi_meta_words"][1], regex=True)
    orig = job[~para & ~meta]
    owc = orig["content"].fillna("").str.split().str.len()
    years = job["tanggal"].dt.year.value_counts().sort_index()
    allyears = df["tanggal"].dt.year.value_counts().sort_index()
    m2024 = job[job["tanggal"].dt.year == 2024]["tanggal"].dt.month.value_counts().sort_index()
    wc = job["content"].fillna("").str.split().str.len()
    return dict(
        source=info,
        rows=int(len(df)), date_min=str(df["tanggal"].min().date()), date_max=str(df["tanggal"].max().date()),
        title_regex=TITLE_JOB, title_regex_strict=TITLE_JOB_STRICT,
        job_items=n, job_items_strict=int(title.str.contains(TITLE_JOB_STRICT, regex=True).sum()),
        job_items_by_year={str(int(k)): int(v) for k, v in years.items()},
        job_share_by_year={str(int(k)): float(years.get(k, 0) / allyears[k]) for k in allyears.index if k >= 2018},
        job_items_2024_by_month={str(int(k)): int(v) for k, v in m2024.items()},
        narasi_words_median=float(wc.median()),
        verbatim_like_items=int(len(orig)), verbatim_like_ge30_words=int((owc >= 30).sum()),
        rates=rates,
        title_prefixes=job["title"].str.extract(r"^\[([^\]]+)\]")[0].str.upper().value_counts().head(8).to_dict(),
        note=("Classification heuristics are the reviewer's regexes; they are not validated, and 'impersonation "
              "wording' counts words in the fact-checker's debunk, not a property of the vacancy text."),
    )


def rifky(offline: bool) -> dict:
    if offline:
        return dict(status="skipped (offline)")
    out = dict(repo=RIFKY_REPO, method="datasets-server /filter, DuckDB ILIKE (case-insensitive substring) on 'title'")
    size = json.loads(get(f"https://datasets-server.huggingface.co/size?dataset={urllib.parse.quote(RIFKY_REPO)}"))
    out["rows"] = int(size["size"]["dataset"]["num_rows"])
    terms = {"lowongan": "\"title\" ILIKE '%lowongan%'", "rekrutmen": "\"title\" ILIKE '%rekrutmen%'",
             "any_lowongan_rekrutmen_loker_penerimaan": " OR ".join(f"\"title\" ILIKE '%{t}%'" for t in
                                                                     ("lowongan", "rekrutmen", "loker", "penerimaan"))}
    out["counts"] = {}
    for name, where in terms.items():
        q = urllib.parse.urlencode(dict(dataset=RIFKY_REPO, config="default", split="train", where=where, length=1))
        res = json.loads(get(f"https://datasets-server.huggingface.co/filter?{q}"))
        out["counts"][name] = dict(where=where, num_rows_total=int(res["num_rows_total"]))
    return out


def djinni(offline: bool) -> dict:
    DJINNI_DIR.mkdir(parents=True, exist_ok=True)
    path = DJINNI_DIR / "rows_offset5000_len100.json"
    if not path.exists() and not offline:
        q = urllib.parse.urlencode(dict(dataset=DJINNI_REPO, config="default", split="train", offset=5000, length=100))
        path.write_bytes(get(f"https://datasets-server.huggingface.co/rows?{q}"))
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [r["row"] for r in data["rows"]]
    text = pd.Series([str(r.get("Long Description") or "") for r in rows])
    out = dict(repo=DJINNI_REPO, offset=5000, n=len(rows), row_idx_first=int(data["rows"][0]["row_idx"]),
               num_rows_total=int(data.get("num_rows_total", -1)), sha256_of_saved_json=C.sha256_file(path),
               patterns=DJINNI_PATTERNS, field="Long Description")
    for k, p in DJINNI_PATTERNS.items():
        out[f"rows_with_{k}"] = int(text.str.contains(p, regex=True).sum())
    out["median_words"] = float(text.str.split().str.len().median())
    return out


def main() -> None:
    offline = "--offline" in sys.argv
    out = {}
    for name, fn in (("mafindo", mafindo), ("turnbackhoax_rifky", rifky), ("djinni", djinni)):
        try:
            out[name] = fn(offline)
        except Exception as exc:  # recorded, the other parts still run
            out[name] = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        R.log(name, {k: v for k, v in out[name].items() if k not in ("rates", "source")})
    prev = C.RESULTS_DIR / "rp26_external.json"
    if offline and prev.exists():
        old = C.read_json(prev)
        if out.get("turnbackhoax_rifky", {}).get("status", "").startswith("skipped"):
            out["turnbackhoax_rifky"] = old.get("turnbackhoax_rifky")
    R.write_result("rp26_external.json", out)


if __name__ == "__main__":
    main()
