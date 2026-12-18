#!/usr/bin/env python3
"""Build the G0 addendum to the literature inventory (v2) deterministically.

The prior-art matrix (../matriks-prior-art.csv) lists works with ids N01, N02, ...
that are missing from ../inventaris-literatur-v2.csv. Their bibliographic
verification is stored in one JSON file per batch; this script merges the
batches, rejects duplicates and writes the addendum.

Inputs (read only):
    ../data/inventory-addendum-g0-part*.json  verification batches (any number;
                                              missing parts are reported, not an error)
    ../inventaris-literatur-v2.csv            inventory v2 (duplicate check)
    ../matriks-prior-art.csv                  prior-art matrix (coverage check and
                                              search-angle column; optional)

Outputs (overwritten on every run, byte-identical for identical inputs):
    ../inventaris-literatur-v2-addendum.csv
    ../inventaris-literatur-v2-addendum.md

Batch file layout:
    {"batch": n, "verified_on": "YYYY-MM-DD", "method": "...",
     "failed_lookups": ["..."], "works": [ {work}, ... ],
     "matrix_corrections": [ {"matrix_id": "...", "field": "...", "old": "...",
                              "new": "...", "basis": "..."} ]     (optional)}
    work = {id, matrix_id, citation, doi_url, year, source_type, peer_reviewed,
            status, read_depth, duplicate_of, verification_sources, verified_on, note}
    Works found in the G0 agent records but missing from both the inventory and
    the matrix use ids X01, X02, ... with matrix_id null and may name the agent
    records they come from in an optional "source_records" list (used for the
    search-angle column). New works found by a G0 panel lens (not matrix rows)
    use ids P01, P02, ... and statistical-method references cited by eponym use
    ids M01, M02, ...; both are treated exactly like X works.

Coverage rule: every N id of the matrix must appear exactly once, either as one
work with id == matrix_id or as split group members (N41a, N41b, ...), never both.

Duplicate rules (applied against the inventory first, then between batches in
batch order and id order):
    * same DOI, arXiv id or normalised URL (scheme, www., trailing slash and .git
      removed, lower case; doi.org and arxiv.org URLs count as DOI / arXiv ids);
    * or the same normalised title (diacritics folded, a-z0-9 only, at least 20
      characters), compatible years, and no conflicting identifier of the same
      kind (two different DOIs, two different URLs, ...).
    A work whose duplicate_of names an inventory id is rejected as declared.
    An undetected but declared duplicate, or a detected but undeclared one, is
    reported; --strict turns the undeclared case into an error.

Standard library only. No network access. Run from anywhere:
    python3 build_addendum.py            # build both files
    python3 build_addendum.py --strict   # also fail on undeclared duplicates
"""

import csv
import glob
import hashlib
import io
import json
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "data")
PART_PATTERN = os.path.join(DATA, "inventory-addendum-g0-part*.json")
INV_PATH = os.path.join(BASE, "inventaris-literatur-v2.csv")
MATRIX_PATH = os.path.join(BASE, "matriks-prior-art.csv")
CSV_PATH = os.path.join(BASE, "inventaris-literatur-v2-addendum.csv")
MD_PATH = os.path.join(BASE, "inventaris-literatur-v2-addendum.md")

STATUS_LEVELS = ["confirmed", "corrected", "not_found"]
DEPTH_LEVELS = ["full_text", "partial_full_text", "abstract_only", "metadata_only",
                "code_or_data_archive_only", "snippet_only"]
TYPE_LEVELS = ["journal", "conference", "workshop", "preprint", "thesis",
               "dataset_or_model_card", "code_repository",
               "agency_or_industry_report", "news_or_blog", "other"]
PEER_LEVELS = ["yes", "no", "unclear"]
REQUIRED = ["id", "matrix_id", "citation", "doi_url", "year", "source_type",
            "peer_reviewed", "status", "read_depth", "duplicate_of",
            "verification_sources", "verified_on", "note"]
CSV_HEADER = ["id", "sitasi", "doi_url", "jenis_sumber", "peer_reviewed",
              "status_bibliografis", "kedalaman_baca", "sudut_penelusuran", "catatan",
              "matrix_id", "verification_sources"]
MIN_TITLE = 20


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>,;]+", re.I)
ARXIV_RES = (
    re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?", re.I),
    re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})(?:v\d+)?", re.I),
    re.compile(r"arxiv[:\s]\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.I),
)
URL_RE = re.compile(r"https?://[^\s,;<>\"]+", re.I)
ID_HOSTS = {"doi.org", "dx.doi.org", "arxiv.org", "export.arxiv.org"}
YEAR_PAREN_RE = re.compile(r"\((\d{4})[a-z]?(?:[^)]{0,40})?\)\.\s+|\(n\.d\.\)\.\s+")


def fold_title(text):
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def norm_url(raw):
    url = raw.strip().rstrip(".)]/")
    url = re.sub(r"^https?://(www\.)?", "", url, flags=re.I).lower()
    url = re.sub(r"\.git$", "", url)
    return url.rstrip("/")


def identifiers(*texts):
    """Canonical identifiers found in the given strings."""
    found = set()
    for text in texts:
        text = text or ""
        for regex in ARXIV_RES:
            for match in regex.finditer(text):
                found.add("arxiv:" + match.group(1))
        for match in DOI_RE.finditer(text):
            doi = match.group(0).rstrip(".)]").lower()
            if not doi.startswith("10.48550/arxiv."):
                found.add("doi:" + doi)
        for raw in URL_RE.findall(text):
            key = norm_url(raw)
            if key.split("/", 1)[0] in ID_HOSTS:
                continue
            found.add("url:" + key)
    return found


def title_of(citation):
    """Title segment of an APA-style citation: after '(year). ' up to '. ', ' [' or '? '."""
    match = YEAR_PAREN_RE.search(citation or "")
    if not match:
        return ""
    rest = citation[match.end():]
    cut = len(rest)
    for pattern, keep in ((r"\s\[", 0), (r"\.\s", 0), (r"\.$", 0), (r"\?\s", 1)):
        hit = re.search(pattern, rest)
        if hit:
            cut = min(cut, hit.start() + keep)
    return rest[:cut]


def year_of_citation(citation):
    match = YEAR_PAREN_RE.search(citation or "")
    return match.group(1) if match and match.group(1) else ""


def kinds(ids):
    out = {}
    for item in ids:
        kind = item.split(":", 1)[0]
        out.setdefault(kind, set()).add(item)
    return out


def title_clash(title_a, year_a, title_b, year_b):
    """Same long title and compatible years (used to flag non-rejected look-alikes)."""
    if len(title_a) < MIN_TITLE or title_a != title_b:
        return False
    return not (year_a and year_b and str(year_a) != str(year_b))


def match_reason(ids_a, title_a, year_a, ids_b, title_b, year_b):
    """Return the reason two records denote one work, or '' if they do not."""
    shared = sorted(ids_a & ids_b)
    if shared:
        return "pengenal sama: " + shared[0]
    if len(title_a) < MIN_TITLE or title_a != title_b:
        return ""
    if year_a and year_b and str(year_a) != str(year_b):
        return ""
    kinds_a, kinds_b = kinds(ids_a), kinds(ids_b)
    for kind in set(kinds_a) & set(kinds_b):
        if not kinds_a[kind] & kinds_b[kind]:
            return ""
    return "judul ternormalisasi sama"


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------

def sha256_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def part_number(path):
    match = re.search(r"part(\d+)\.json$", os.path.basename(path))
    return int(match.group(1)) if match else None


def id_key(identifier):
    match = re.match(r"([A-Z]+)(\d+)([a-z]*)$", identifier or "")
    if not match:
        return ("~", 0, identifier or "")
    return (match.group(1), int(match.group(2)), match.group(3))


def is_extra(work):
    """A work outside the matrix (id X01, ..., panel id P01, ..., or method reference M01, ...)."""
    return bool(re.match(r"[XPM]\d{2,}$", str(work.get("id", ""))))


def coverage_problems(parts, matrix_n):
    """Matrix N ids not covered exactly once (single work or split members only)."""
    by_matrix = {}
    for part in parts:
        for work in part["doc"]["works"]:
            if work.get("matrix_id") is not None:
                by_matrix.setdefault(work["matrix_id"], []).append(work["id"])
    problems = []
    for mid in matrix_n:
        ids = by_matrix.get(mid, [])
        if not ids:
            problems.append("%s: tidak tercakup" % mid)
        elif len(ids) != len(set(ids)):
            problems.append("%s: id karya ganda (%s)" % (mid, ", ".join(sorted(ids))))
        elif mid in ids and len(ids) > 1:
            problems.append("%s: dicatat sebagai karya tunggal sekaligus dipecah (%s)"
                            % (mid, ", ".join(sorted(ids, key=id_key))))
    return problems


def load_parts(errors):
    parts = []
    for path in sorted(glob.glob(PART_PATTERN), key=lambda p: (part_number(p) or 0, p)):
        number = part_number(path)
        if number is None:
            errors.append("%s: nama berkas tidak berpola part<n>.json" % os.path.basename(path))
            continue
        with open(path, encoding="utf-8") as handle:
            try:
                doc = json.load(handle)
            except ValueError as exc:
                errors.append("%s: JSON tidak valid (%s)" % (os.path.basename(path), exc))
                continue
        if doc.get("batch") != number:
            errors.append("%s: batch=%r tidak sama dengan nomor berkas %d"
                          % (os.path.basename(path), doc.get("batch"), number))
        for key in ("verified_on", "method", "failed_lookups", "works"):
            if key not in doc:
                errors.append("%s: kunci tingkat atas '%s' tidak ada" % (os.path.basename(path), key))
        doc.setdefault("works", [])
        doc.setdefault("failed_lookups", [])
        doc.setdefault("matrix_corrections", [])
        parts.append({"path": path, "number": number, "doc": doc, "sha256": sha256_of(path)})
    return parts


def validate_work(work, label, errors):
    for key in REQUIRED:
        if key not in work:
            errors.append("%s: kolom '%s' tidak ada" % (label, key))
    if errors and any(e.startswith(label + ":") for e in errors):
        return
    checks = (("status", STATUS_LEVELS), ("read_depth", DEPTH_LEVELS),
              ("source_type", TYPE_LEVELS), ("peer_reviewed", PEER_LEVELS))
    for key, levels in checks:
        if work[key] not in levels:
            errors.append("%s: %s=%r tidak dikenal" % (label, key, work[key]))
    if is_extra(work):
        if work["matrix_id"] is not None:
            errors.append("%s: karya X/P/M (di luar matriks) harus ber-matrix_id null" % label)
        records = work.get("source_records", [])
        if not isinstance(records, list) or any(not isinstance(r, str) for r in records):
            errors.append("%s: source_records harus daftar nama berkas" % label)
    elif not re.match(r"N\d{2,}$", str(work["matrix_id"])):
        errors.append("%s: matrix_id=%r bukan id N" % (label, work["matrix_id"]))
    elif not re.match(re.escape(work["matrix_id"]) + r"[a-z]*$", str(work["id"])):
        errors.append("%s: id tidak diawali matrix_id %s" % (label, work["matrix_id"]))
    if not re.match(r"\d{4}$", str(work["year"])):
        errors.append("%s: year=%r bukan tahun empat digit" % (label, work["year"]))
    if not re.match(r"\d{4}-\d{2}-\d{2}$", str(work["verified_on"])):
        errors.append("%s: verified_on=%r bukan YYYY-MM-DD" % (label, work["verified_on"]))
    if work["duplicate_of"] is not None and not re.match(r"L\d{3}$", str(work["duplicate_of"])):
        errors.append("%s: duplicate_of=%r bukan id inventaris" % (label, work["duplicate_of"]))
    sources = work["verification_sources"]
    if not isinstance(sources, list) or not sources:
        errors.append("%s: verification_sources harus daftar URL yang tidak kosong" % label)
    elif any(not re.match(r"https?://", str(url)) for url in sources):
        errors.append("%s: verification_sources memuat butir yang bukan URL" % label)
    for key in ("citation", "doi_url", "note"):
        if not isinstance(work[key], str) or not work[key].strip():
            errors.append("%s: %s kosong" % (label, key))


def load_inventory():
    with open(INV_PATH, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        out.append({
            "id": row["id"],
            "ids": identifiers(row["doi_url"], row["sitasi"]),
            "title": fold_title(title_of(row["sitasi"])),
            "year": year_of_citation(row["sitasi"]),
            "status": row["status_bibliografis"],
            "citation": row["sitasi"],
        })
    return out


def load_matrix():
    if not os.path.exists(MATRIX_PATH):
        return None
    with open(MATRIX_PATH, encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def angles_of(matrix, work):
    if is_extra(work):
        source = ";".join(work.get("source_records", []))
    elif not matrix or work["matrix_id"] not in matrix:
        return ""
    else:
        source = matrix[work["matrix_id"]].get("source_record", "")
    names = []
    for chunk in source.split(";"):
        name = re.sub(r"\(.*?\)", "", chunk).strip()
        name = re.sub(r"\.json$", "", name).strip()
        if name and name not in names:
            names.append(name)
    return ", ".join(names)


# --------------------------------------------------------------------------
# Deduplication
# --------------------------------------------------------------------------

def deduplicate(parts, inventory, warnings):
    inv_by_id = {row["id"]: row for row in inventory}
    accepted, rejected, clashes = [], [], []
    for part in parts:
        works = sorted(part["doc"]["works"], key=lambda w: id_key(w["id"]))
        for work in works:
            ids = identifiers(work["doi_url"], work["citation"])
            title = fold_title(title_of(work["citation"]))
            year = str(work["year"])
            hits = []
            for row in inventory:
                reason = match_reason(ids, title, year, row["ids"], row["title"], row["year"])
                if reason:
                    hits.append((row["id"], reason))
                elif title_clash(title, year, row["title"], row["year"]):
                    clashes.append((work["id"], row["id"]))
            declared = work["duplicate_of"]
            if declared or hits:
                hit_ids = [h[0] for h in hits]
                if declared and declared not in inv_by_id:
                    warnings.append("%s: duplicate_of %s tidak ada di inventaris" % (work["id"], declared))
                if declared and hits and declared not in hit_ids:
                    warnings.append("%s: dinyatakan duplikat %s, deteksi otomatis menemukan %s"
                                    % (work["id"], declared, ", ".join(hit_ids)))
                if declared and declared in hit_ids:
                    basis = "dinyatakan pemverifikasi; terdeteksi otomatis: " + "; ".join(
                        "%s (%s)" % h for h in hits if h[0] == declared)
                elif declared and hits:
                    basis = ("dinyatakan pemverifikasi; deteksi otomatis menunjuk karya lain: "
                             + "; ".join("%s (%s)" % h for h in hits))
                elif declared:
                    basis = "dinyatakan pemverifikasi; tidak terdeteksi otomatis"
                else:
                    basis = "TIDAK DINYATAKAN; terdeteksi otomatis: " + "; ".join("%s (%s)" % h for h in hits)
                    warnings.append("%s: duplikat inventaris yang tidak dinyatakan (%s)"
                                    % (work["id"], ", ".join(hit_ids)))
                rejected.append({"work": work, "part": part["number"],
                                 "duplicate_of": declared or hit_ids[0], "basis": basis,
                                 "declared": bool(declared)})
                continue
            between = ""
            for prev in accepted:
                reason = match_reason(ids, title, year, prev["ids"], prev["title"], prev["year"])
                if reason:
                    between = "%s (%s)" % (prev["work"]["id"], reason)
                    break
                if title_clash(title, year, prev["title"], prev["year"]):
                    clashes.append((work["id"], prev["work"]["id"]))
            if between:
                warnings.append("%s: duplikat antarbagian dengan %s" % (work["id"], between))
                rejected.append({"work": work, "part": part["number"],
                                 "duplicate_of": between.split(" ")[0],
                                 "basis": "duplikat antarbagian: " + between, "declared": False})
                continue
            accepted.append({"work": work, "part": part["number"], "ids": ids,
                             "title": title, "year": year})
    accepted_ids = {item["work"]["id"] for item in accepted}
    clashes = [c for c in clashes if c[0] in accepted_ids]
    for work_id, other in clashes:
        warnings.append("%s: judul sama dengan %s tetapi pengenal sejenis berbeda; tidak ditolak, "
                        "periksa manual" % (work_id, other))
    return accepted, rejected, clashes


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def cell(text):
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return lines


def compress_ids(ids):
    """['N01','N02','N03','N05'] -> 'N01-N03, N05'."""
    nums = sorted(int(i[1:]) for i in ids)
    out, start, prev = [], None, None
    for num in nums + [None]:
        if start is None:
            start = prev = num
            continue
        if num is not None and num == prev + 1:
            prev = num
            continue
        out.append("N%02d" % start if start == prev else "N%02d-N%02d" % (start, prev))
        start = prev = num
    return ", ".join(out)


MATRIX_FILE = "matriks-prior-art.csv"
MATRIX_MD_PATH = os.path.join(BASE, "matriks-prior-art.md")


def correction_applied(correction, matrix):
    """True if a recorded matrix correction is present in the current matrix file."""
    target = correction.get("file", MATRIX_FILE)
    if target == MATRIX_FILE:
        row = (matrix or {}).get(correction.get("matrix_id"))
        return bool(row) and row.get(correction.get("field")) == correction.get("new")
    if target == os.path.basename(MATRIX_MD_PATH) and os.path.exists(MATRIX_MD_PATH):
        with open(MATRIX_MD_PATH, encoding="utf-8") as handle:
            text = handle.read()
        return correction.get("new", "") in text and correction.get("old", "") not in text
    return False


def write_csv(accepted, matrix):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    for item in accepted:
        work = item["work"]
        writer.writerow([work["id"], work["citation"], work["doi_url"], work["source_type"],
                         work["peer_reviewed"], work["status"], work["read_depth"],
                         angles_of(matrix, work),
                         "Diverifikasi %s. %s" % (work["verified_on"], work["note"]),
                         work["matrix_id"] or "", " ; ".join(work["verification_sources"])])
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as handle:
        handle.write(buf.getvalue())


def write_md(parts, accepted, rejected, clashes, inventory, matrix):
    works = [item["work"] for item in accepted]
    out = []
    out.append("# Adendum Inventaris Literatur v2: karya matriks prior-art di luar inventaris (G0)")
    out.append("")
    out.append("Berkas ini dihasilkan oleh `tools/build_addendum.py` dari "
               "`data/inventory-addendum-g0-part*.json`, `inventaris-literatur-v2.csv` dan "
               "`matriks-prior-art.csv`. Jangan disunting dengan tangan; ubah berkas bagian lalu "
               "jalankan ulang skrip. Inventaris v2 dan matriks prior-art tidak diubah oleh skrip ini.")
    out.append("")

    out.append("## Tujuan")
    out.append("")
    n_matrix = len([k for k in (matrix or {}) if re.match(r"N\d+$", k)])
    out.append("Matriks prior-art memuat %s baris ber-id N untuk karya yang menurut matriks tidak "
               "tercatat di inventaris literatur v2 (sebagian baris adalah kelompok beberapa karya; "
               "karya yang ternyata sudah ada di inventaris ditolak sebagai duplikat, lihat bagian "
               "Duplikat yang ditolak). Tinjauan literatur sistematis wajib mencantumkan setiap karya yang "
               "dipakai sebagai bukti beserta tingkat verifikasinya. Adendum ini mencatat karya-karya "
               "itu secara terbuka: status bibliografis, kedalaman baca, status telaah sejawat, sumber "
               "verifikasi, dan karya yang tidak boleh dikutip. Karya yang disebut rekaman agen G0 "
               "tetapi tidak tercatat sebagai entri tersendiri di inventaris maupun matriks diberi "
               "id X01, X02, ... dan dicatat di sini juga. Karya baru yang ditemukan panel G0 "
               "(bukan baris matriks) diberi id P01, P02, ... dan diperlakukan sama dengan karya X."
               % (n_matrix if matrix is not None else "sejumlah"))
    out.append("")

    out.append("## Metode")
    out.append("")
    out.append("1. **Masukan.** Setiap bagian verifikasi (`data/inventory-addendum-g0-part<n>.json`) "
               "memuat satu rentang id N dari `matriks-prior-art.csv`. Baris kelompok di matriks "
               "dipecah menjadi karya individual dengan id berakhiran huruf (mis. N28a, N28b).")
    out.append("2. **Deduplikasi.** Sebuah karya ditolak bila sama dengan karya inventaris v2 atau "
               "dengan karya bagian sebelumnya: DOI, id arXiv atau URL ternormalisasi yang sama "
               "(skema, `www.`, garis miring akhir dan `.git` dibuang; URL doi.org/arxiv.org dibaca "
               "sebagai DOI/arXiv), atau judul ternormalisasi yang sama (diakritik dilipat, hanya a-z0-9, "
               "minimal %d karakter) dengan tahun yang cocok dan tanpa pengenal sejenis yang "
               "bertentangan. Karya yang dinyatakan `duplicate_of` oleh pemverifikasi juga ditolak."
               % MIN_TITLE)
    out.append("3. **Status bibliografis.** `confirmed`: semua unsur yang ditulis matriks cocok dengan "
               "sumber primer yang diambil pada tanggal verifikasi (melengkapi anak judul, halaman atau "
               "DOI yang hilang tidak dihitung sebagai koreksi). `corrected`: karya ada, tetapi ada unsur "
               "sitasi matriks yang bertentangan dengan sumber primer; sitasi yang benar dan perubahannya "
               "dicatat. `not_found`: tidak dapat diverifikasi setelah sedikitnya dua penelusuran "
               "independen; ini bukan bukti bahwa karya tidak ada, tetapi karya tersebut tidak boleh "
               "dikutip.")
    out.append("4. **Kedalaman baca** disalin dari matriks dan rekaman agen G0, tidak pernah dinaikkan "
               "tanpa pembacaan baru, dan diturunkan bila deskripsi rekaman agen sendiri hanya menyebut "
               "bagian tertentu. Kosakata kedalaman baca adendum (`full_text`, `partial_full_text`, "
               "`abstract_only`, `metadata_only`, `code_or_data_archive_only`, `snippet_only`) mengikuti "
               "matriks; `partial_full_text` setara dengan `partial` di inventaris v2, dan "
               "`code_or_data_archive_only` tidak punya padanan di inventaris v2.")
    out.append("5. **Telaah sejawat** (`yes`/`no`/`unclear`) disertai alasan di kolom catatan; telaah "
               "per artikel tidak pernah diverifikasi, hanya kebijakan venue.")
    out.append("")
    out.append("Uraian metode per bagian, apa adanya dari berkas bagian:")
    out.append("")
    for part in parts:
        out.append("- **Bagian %d.** %s" % (part["number"], cell(part["doc"].get("method", ""))))
    if not parts:
        out.append("- Belum ada berkas bagian.")
    out.append("")

    out.append("## Tanggal verifikasi dan berkas masukan")
    out.append("")
    rows = []
    for part in parts:
        rows.append(["Bagian %d" % part["number"], "`data/%s`" % os.path.basename(part["path"]),
                     part["doc"].get("verified_on", ""), len(part["doc"]["works"]),
                     "`%s`" % part["sha256"]])
    rows.append(["Inventaris v2", "`inventaris-literatur-v2.csv`", "-", len(inventory),
                 "`%s`" % sha256_of(INV_PATH)])
    if matrix is not None:
        rows.append(["Matriks prior-art", "`matriks-prior-art.csv`", "-", len(matrix),
                     "`%s`" % sha256_of(MATRIX_PATH)])
    out.extend(md_table(["Masukan", "Berkas", "Tanggal verifikasi", "Baris/karya", "sha256"], rows))
    out.append("")

    out.append("## Cakupan")
    out.append("")
    all_works = [w for p in parts for w in p["doc"]["works"]]
    covered = sorted({w["matrix_id"] for w in all_works if w["matrix_id"] is not None}, key=id_key)
    n_matrix_works = sum(1 for w in all_works if w["matrix_id"] is not None)
    extras = sorted((w for w in all_works if is_extra(w)), key=lambda w: id_key(w["id"]))
    if matrix is not None:
        matrix_n = sorted([k for k in matrix if re.match(r"N\d+$", k)], key=id_key)
        missing = [k for k in matrix_n if k not in covered]
        unknown = [k for k in covered if k not in matrix]
        out.append("- Baris ber-id N di matriks: %d (%s)." % (len(matrix_n), compress_ids(matrix_n) or "-"))
        out.append("- Tercakup oleh bagian yang ada: %d baris matriks (%s), dipecah menjadi %d karya."
                   % (len(covered), compress_ids(covered) or "-", n_matrix_works))
        if missing:
            out.append("- **Belum tercakup:** %d baris matriks (%s). Bagian verifikasi untuk rentang ini "
                       "belum ada; karya-karya itu belum boleh dianggap terverifikasi."
                       % (len(missing), compress_ids(missing)))
        else:
            out.append("- Semua baris ber-id N di matriks sudah tercakup.")
        problems = [p for p in coverage_problems(parts, matrix_n) if not p.endswith("tidak tercakup")]
        if problems:
            out.append("- **Pelanggaran aturan tepat-satu-kali:** %s." % "; ".join(problems))
        else:
            out.append("- Aturan tepat-satu-kali terpenuhi: setiap id N yang tercakup muncul sebagai satu "
                       "karya dengan id yang sama, atau hanya sebagai anggota kelompok yang dipecah "
                       "(id berakhiran huruf), tidak keduanya.")
        if unknown:
            out.append("- Id matriks di berkas bagian yang tidak ada di matriks: %s." % ", ".join(unknown))
    else:
        out.append("- `matriks-prior-art.csv` tidak ditemukan; cakupan tidak dapat diperiksa.")
    if extras:
        out.append("- Karya di luar matriks (id X: disebut rekaman agen G0; id P: ditemukan panel G0; "
                   "id M: referensi metode statistik eponim; ketiganya bukan entri tersendiri di "
                   "inventaris maupun matriks): %d (%s)."
                   % (len(extras), ", ".join(w["id"] for w in extras)))
    out.append("- Masuk adendum: %d karya. Ditolak sebagai duplikat: %d karya."
               % (len(accepted), len(rejected)))
    out.append("")

    out.append("## Ringkasan")
    out.append("")
    out.append("### Status bibliografis × kedalaman baca (karya yang masuk adendum)")
    out.append("")
    rows = []
    for status in STATUS_LEVELS:
        counts = [sum(1 for w in works if w["status"] == status and w["read_depth"] == d)
                  for d in DEPTH_LEVELS]
        rows.append([status] + counts + [sum(counts)])
    totals = [sum(1 for w in works if w["read_depth"] == d) for d in DEPTH_LEVELS]
    rows.append(["**jumlah**"] + totals + [len(works)])
    out.extend(md_table(["Status"] + DEPTH_LEVELS + ["jumlah"], rows))
    out.append("")
    out.append("### Jenis sumber × telaah sejawat")
    out.append("")
    rows = []
    for kind in TYPE_LEVELS:
        subset = [w for w in works if w["source_type"] == kind]
        if not subset:
            continue
        rows.append([kind, len(subset)] + [sum(1 for w in subset if w["peer_reviewed"] == p)
                                           for p in PEER_LEVELS])
    rows.append(["**jumlah**", len(works)] + [sum(1 for w in works if w["peer_reviewed"] == p)
                                              for p in PEER_LEVELS])
    out.extend(md_table(["Jenis sumber", "Jumlah", "yes", "no", "unclear"], rows))
    out.append("")

    out.append("## Daftar karya")
    out.append("")
    rows = []
    for item in accepted:
        w = item["work"]
        rows.append([w["id"], w["matrix_id"] or "-", w["citation"], w["doi_url"], w["year"],
                     w["source_type"], w["peer_reviewed"], w["status"], w["read_depth"], w["note"]])
    out.extend(md_table(["ID", "ID matriks", "Sitasi", "DOI/URL", "Tahun", "Jenis", "Telaah sejawat",
                         "Status", "Kedalaman baca", "Catatan"], rows))
    out.append("")

    out.append("## Duplikat yang ditolak")
    out.append("")
    if rejected:
        rows = [[r["work"]["id"], r["work"]["matrix_id"] or "-", r["duplicate_of"], r["basis"],
                 r["work"]["note"]] for r in rejected]
        out.extend(md_table(["ID", "ID matriks", "Duplikat dari", "Dasar", "Catatan"], rows))
    else:
        out.append("Tidak ada.")
    out.append("")
    out.append("Kemiripan judul yang tidak ditolak (judul ternormalisasi sama, tetapi pengenal sejenis "
               "berbeda; perlu diperiksa manual):")
    out.append("")
    if clashes:
        for work_id, other in clashes:
            out.append("- %s dan %s" % (work_id, other))
    else:
        out.append("- Tidak ada.")
    out.append("")

    out.append("## Jangan dikutip")
    out.append("")
    out.append("Karya berikut berstatus `not_found` pada tanggal verifikasinya. Karya tersebut tidak boleh "
               "dikutip sebagai bukti sampai ada verifikasi ulang yang berhasil dari sumber primer.")
    out.append("")
    dont = [w for w in works if w["status"] == "not_found"]
    if dont:
        for w in dont:
            out.append("- **%s** (%s, diverifikasi %s): %s. Alasan: %s"
                       % (w["id"], w["matrix_id"] or "di luar matriks", w["verified_on"],
                          cell(w["citation"]), cell(w["note"])))
    else:
        out.append("- Tidak ada karya adendum berstatus `not_found`.")
    inv_nf = [row for row in inventory if row["status"] == "not_found"]
    if inv_nf:
        out.append("")
        out.append("Inventaris v2 sendiri memuat %d karya `not_found` yang juga tidak boleh dikutip: %s."
                   % (len(inv_nf), ", ".join(row["id"] for row in inv_nf)))
    out.append("")

    out.append("## Koreksi pada matriks prior-art")
    out.append("")
    corrections = [(p["number"], c) for p in parts for c in p["doc"].get("matrix_corrections", [])]
    if corrections:
        out.append("Koreksi berikut diterapkan dengan tangan pada berkas matriks (hanya teks sitasi "
                   "dan/atau `doi_or_url`; kolom lain seperti `source_type`, `peer_reviewed` dan "
                   "`access_level` tidak diubah, nilai terverifikasinya ada di daftar karya di atas). "
                   "Kolom \"Diterapkan\" diperiksa skrip setiap kali dijalankan: untuk CSV, sel matriks "
                   "harus sama dengan nilai baru; untuk MD, nilai baru harus ada dan nilai lama tidak ada "
                   "lagi di berkas.")
        out.append("")
        rows = [[c.get("matrix_id", ""), c.get("file", MATRIX_FILE), c.get("field", ""), c.get("old", ""),
                 c.get("new", ""), "bagian %d: %s" % (number, c.get("basis", "")),
                 "ya" if correction_applied(c, matrix) else "**TIDAK**"]
                for number, c in corrections]
        out.extend(md_table(["ID matriks", "Berkas", "Kolom", "Nilai lama", "Nilai baru", "Dasar",
                             "Diterapkan"], rows))
    else:
        out.append("Belum ada koreksi yang diterapkan pada `matriks-prior-art.csv`. Selisih yang ditemukan "
                   "selama verifikasi (karya berstatus `corrected`, kedalaman baca yang diturunkan, status "
                   "telaah sejawat yang berubah) tercatat di kolom catatan per karya dan belum dipindahkan "
                   "ke matriks.")
    out.append("")

    out.append("## Penelusuran yang gagal")
    out.append("")
    any_failed = False
    for part in parts:
        for item in part["doc"].get("failed_lookups", []):
            out.append("- Bagian %d: %s" % (part["number"], cell(item)))
            any_failed = True
    if not any_failed:
        out.append("- Tidak ada yang dilaporkan.")
    out.append("")

    out.append("## Reproduksi")
    out.append("")
    out.append("```")
    out.append("python3 tools/build_addendum.py")
    out.append("```")
    out.append("")
    out.append("Skrip hanya memakai pustaka standar Python, tidak mengakses jaringan, dan menghasilkan "
               "berkas yang identik byte demi byte untuk masukan yang identik. Bagian yang belum ada "
               "dilaporkan pada bagian Cakupan, bukan dianggap galat.")
    out.append("")

    with open(MD_PATH, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(out))


def main(argv):
    errors, warnings = [], []
    parts = load_parts(errors)
    seen = {}
    for part in parts:
        for index, work in enumerate(part["doc"]["works"]):
            label = "bagian %d, karya %s" % (part["number"], work.get("id", "#%d" % index))
            validate_work(work, label, errors)
            wid = work.get("id")
            if wid in seen:
                errors.append("%s: id %s juga dipakai di bagian %d" % (label, wid, seen[wid]))
            seen[wid] = part["number"]
    matrix = load_matrix()
    if matrix is not None:
        for part in parts:
            for work in part["doc"]["works"]:
                if is_extra(work):
                    continue
                if work.get("matrix_id") not in matrix:
                    errors.append("bagian %d, karya %s: matrix_id %s tidak ada di matriks"
                                  % (part["number"], work.get("id"), work.get("matrix_id")))
        matrix_n = sorted([k for k in matrix if re.match(r"N\d+$", k)], key=id_key)
        for problem in coverage_problems(parts, matrix_n):
            if not problem.endswith("tidak tercakup"):
                errors.append("cakupan: " + problem)
    if errors:
        for line in errors:
            print("GALAT: " + line, file=sys.stderr)
        return 1
    inventory = load_inventory()
    accepted, rejected, clashes = deduplicate(parts, inventory, warnings)
    write_csv(accepted, matrix)
    write_md(parts, accepted, rejected, clashes, inventory, matrix)
    for part in parts:
        for correction in part["doc"].get("matrix_corrections", []):
            if not correction_applied(correction, matrix):
                warnings.append("koreksi matriks %s (%s) belum diterapkan"
                                % (correction.get("matrix_id"), correction.get("field")))
    for line in warnings:
        print("PERINGATAN: " + line, file=sys.stderr)
    print("bagian: %s ; masuk adendum: %d ; ditolak: %d -> %s ; %s"
          % (",".join(str(p["number"]) for p in parts) or "-", len(accepted), len(rejected),
             os.path.relpath(CSV_PATH, BASE), os.path.relpath(MD_PATH, BASE)))
    if "--strict" in argv and any(not r["declared"] for r in rejected):
        print("GALAT: ada duplikat yang tidak dinyatakan (--strict)", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
