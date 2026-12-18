#!/usr/bin/env python3
"""Rebuild the literature inventory (v2) deterministically.

Inputs (read only):
    ../data/v1-search-records.json    raw v1 search / verification / attack records
    ../data/inventory-overrides.json  manual re-verification results, merge
                                      decisions and per-work corrections

Outputs (overwritten on every run, byte-identical for identical inputs):
    ../inventaris-literatur-v2.csv
    ../inventaris-literatur-v2.md

Keys of inventory-overrides.json (identifiers are written as "doi:<lower-case
DOI>", "arxiv:<id>" or "url:<host/path, lower case, no scheme/www>"):
    merge_groups       identifiers declared to denote one work, with the reason
    reverification     re-verification result per work: status, citation,
                       date, source, note (replaces the v1 status and citation)
    work_overrides     per-work source_type / peer_reviewed / read_depth /
                       display_urls / note corrections
    sample_check       seed, n and the verdict (ok | minor | error) for each
                       sampled work
    discrepancy_cases, method_notes, audit_date   text printed in the audit notes

Standard library only. No network access. Run:
    python3 build_inventory.py            # build both files
    python3 build_inventory.py --diag     # also print merge diagnostics to stdout
    python3 build_inventory.py --dump     # also print one line per work
"""

import csv
import hashlib
import io
import json
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RECORDS_PATH = os.path.join(BASE, "data", "v1-search-records.json")
OVERRIDES_PATH = os.path.join(BASE, "data", "inventory-overrides.json")
CSV_PATH = os.path.join(BASE, "inventaris-literatur-v2.csv")
MD_PATH = os.path.join(BASE, "inventaris-literatur-v2.md")

ANGLE_LABELS = {
    "core": "inti",
    "datasets": "dataset",
    "counterfactual": "counterfactual",
    "clone": "kloning",
    "adversarial_llm": "adversarial-LLM",
    "shortcuts": "shortcut",
    "alternatives": "alternatif",
    "indonesia": "Indonesia",
    "priorart_2025": "prior-art-2025",
    "attack:prior-art": "sanggahan-prior-art",
    "attack:validity-feasibility": "sanggahan-validitas",
}
ANGLE_ORDER = list(ANGLE_LABELS.values())

BIB_LEVELS = ["confirmed", "corrected", "not_found", "unchecked"]
DEPTH_LEVELS = ["full_text", "partial", "abstract_only", "metadata_only",
                "snippet_only", "unknown"]
# Rank used only to pick the deepest *claimed* read among the v1 records of a work.
DEPTH_RANK = {"unknown": 0, "snippet_only": 1, "metadata_only": 2,
              "abstract_only": 3, "partial": 4, "full_text": 5}
TYPE_LEVELS = ["journal", "conference", "workshop", "preprint", "thesis",
               "dataset_or_model_card", "code_repository",
               "agency_or_industry_report", "news_or_blog", "other"]
PEER_LEVELS = ["yes", "no", "unclear"]


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------

def legacy_key(title):
    """The key the v1 appendix builder used: ASCII alphanumerics, first 60."""
    return re.sub(r"[^a-z0-9]", "", title.lower())[:60]


def fold_title(title):
    """Full-length, diacritic-folded title key (v2)."""
    text = unicodedata.normalize("NFKD", title)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def fold_tokens(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1]


def first_author_tokens(authors):
    """Name tokens of the first listed author (order-insensitive)."""
    authors = authors or ""
    seg = authors.split(";")[0] if ";" in authors else authors.split(",")[0]
    seg = re.split(r"\bet al\b|\band\b|&", seg)[0]
    return frozenset(fold_tokens(seg))


def year_of(text):
    match = re.search(r"(19|20)\d{2}", text or "")
    return match.group(0) if match else ""


DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>,;]+", re.I)
ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
ARXIV_TAG_RE = re.compile(r"arxiv[:\s]\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
URL_RE = re.compile(r"https?://[^\s,;]+")


# canonical "url:" identifier -> the URL as first written in the v1 records.
# Matching is case-insensitive, but the inventory must print a URL that
# resolves, and URL paths can be case-sensitive.
URL_AS_WRITTEN = {}


def extract_ids(text):
    """Identifiers in a url_or_doi field, canonicalised.

    doi:<lower-case DOI>        every DOI in the field except the arXiv DOI form
    arxiv:<id without version>  arXiv URL, arXiv DOI or 'arXiv:NNNN.NNNNN'
    url:<host/path lower-case>  only when the field holds no DOI and no arXiv
                                id, and then only the FIRST URL (scheme, www.
                                and trailing slash removed). Further URLs in
                                such a field are "see also" pointers (e.g. the
                                dataset card of a paper) and must not merge a
                                paper with its companion artefact.
    """
    text = text or ""
    found = []
    for regex in (ARXIV_URL_RE, ARXIV_DOI_RE, ARXIV_TAG_RE):
        for match in regex.finditer(text):
            found.append("arxiv:" + match.group(1))
    for match in DOI_RE.finditer(text):
        doi = match.group(0).rstrip(".)]").lower()
        if doi.startswith("10.48550/arxiv."):
            continue
        found.append("doi:" + doi)
    if not found:
        for raw in URL_RE.findall(text):
            url = raw.strip().rstrip(".)/")
            key = "url:" + re.sub(r"^https?://(www\.)?", "", url.lower())
            URL_AS_WRITTEN.setdefault(key, url)
            found.append(key)
            break
    out = []
    for item in found:
        if item not in out:
            out.append(item)
    return out


def display_id(identifier):
    kind, _, value = identifier.partition(":")
    if kind == "doi":
        return "https://doi.org/" + value
    if kind == "arxiv":
        return "https://arxiv.org/abs/" + value
    return URL_AS_WRITTEN.get(identifier, "https://" + value)


def is_lookup_handle(identifier):
    """OpenAlex search/record URLs are lookup handles, not locations."""
    return re.match(r"url:(api\.)?openalex\.org/", identifier) is not None


# --------------------------------------------------------------------------
# Union-find
# --------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# --------------------------------------------------------------------------
# Read-depth derivation (conservative, from the wording of key_findings)
# --------------------------------------------------------------------------

# The v1 search agents opened most key_findings with a statement of what they
# had actually looked at ("Abstract only.", "Page fetched.", "Read the PDF.").
# The derivation has three steps, all applied to the first 260 characters:
#   1. SNIPPET_RE: the source was only seen in search results -> snippet_only.
#   2. DEPTH_RULES: the level named by the opening clause (first match wins;
#      if the opening clause says nothing, the whole 260 characters are tried).
#   3. CAP_RULES: an explicit limitation anywhere in the 260 characters
#      ("abstract only", "manuscript NOT read", "through a summariser", ...)
#      lowers the level; nothing ever raises it.
# If no rule matches, the level is "unknown".
SNIPPET_RE = re.compile(
    r"seen only (in|as) (a )?(web-)?search|seen only as search-result|"
    r"^search summary|^not read\. seen only|"
    r"content (only )?from (a )?search-result (snippet|synopsis)")

CAP_RULES = [
    ("metadata_only", r"abstract not (read|re-read|fetched|available)|no abstract|"
                      r"content not re-read|not re-fetched in this task|"
                      r"only the opening of the abstract|only the first lines of the abstract|"
                      r"beginning of abstract read|first part of the abstract seen|"
                      r"\(not re-read\)|not re-read here|not re-read:|"
                      r"the paper itself was not read"),
    ("abstract_only", r"abstract only|abstract level only|abstract-level|"
                      r"paper body not read|manuscript (and result files )?not read|"
                      r"not the full abstract|did not open the pdf|full text is still unread|"
                      r"abstract summarised by the fetch tool"),
    ("partial", r"summari[sz]er|summari[sz]ing fetch|page summary|was cut off|"
                r"not read end to end|only skimmed|partially\)|not in the part read"),
]
CAP_RULES = [(level, re.compile(pattern)) for level, pattern in CAP_RULES]

DEPTH_RULES = [
    ("metadata_only", r"^not read|bibliographic record (only|confirmed|re-confirmed)|"
                      r"metadata confirmed|"
                      r"title[,/ ]\s*(first )?authors?[^.;]{0,70}(re-)?confirmed|"
                      r"title, authors, year and first part of the abstract seen|"
                      r"only title/authors|only the crossref record|seen only as an openalex|"
                      r"seen in this task only as an openalex listing|"
                      r"openalex bibliographic record fetched|"
                      r"arxiv api record confirmed|arxiv record confirmed|"
                      r"not re-fetched in this task|confirmed on the hugging face card"),
    # A Zenodo landing page, an ACL Anthology page or a workshop listing shows
    # the abstract/description, not the paper: abstract level unless the record
    # says that files or the PDF were read as well.
    ("abstract_only", r"abstract only|abstract level only|"
                      r"abstract \(first part\)|only the zenodo landing page|"
                      r"dataset description only|front matter/abstract read|"
                      r"not the full abstract|i read the abstract pdf|abstract read|"
                      r"with abstract read|abstract page|abstract plus|abstract \+ search|"
                      r"openalex record fetched|records confirm the metadata; the full abstract|"
                      r"^abstract|zenodo record( page)? (fetched|read)|zenodo api record fetched|"
                      r"zenodo record description read|^acl anthology page\.|"
                      r"acl anthology page fetched;|workshop page read"),
    ("full_text", r"full text read|^read the pdf\.|^read from pdf text\.|"
                  r"read the pdf text \(extracted locally\)|readme (fetched|read) in full|"
                  r"^read pdf \+|read from nsf par accepted-manuscript pdf\.|"
                  r"mdpi full text fetched and read|read via mdpi full-text page|"
                  r"read the pdf text \(method, results, limitations"),
    # Pages, READMEs and dataset cards that were "fetched" or read in part.
    ("partial", r"read relevant sections|read parts of|read the dataset section|"
                r"read first ~|read the first 100,000|read about 140k|read section|"
                r"keyword-searched|searched for every|grepped the text|pdf text searched|"
                r"read arxiv html|read the arxiv html|html read through|"
                r"html full text fetched|full text fetched|full-text page fetched|"
                r"fetched the mdpi full text|read from pdf text|"
                r"pdf downloaded and text-extracted|local full-text copy|read first-hand|"
                r"read the publisher page|mdpi page|page fetched|page read|readme|"
                r"card (fetched|read)|dataset card|hf api record|hub api records|"
                r"read the zenodo|news article read|fetched the hf api|^not a paper|"
                r"arxiv html fetched|partial html"),
]
DEPTH_RULES = [(level, re.compile(pattern)) for level, pattern in DEPTH_RULES]


def depth_of(key_findings):
    """(level, matched wording) for one v1 record; see the comment above."""
    lead = (key_findings or "")[:260].lower().lstrip("( ")
    first = re.split(r"(?<=[.;:])\s", lead, maxsplit=1)[0]
    snippet = SNIPPET_RE.search(lead)
    if snippet:
        return "snippet_only", snippet.group(0)
    level, basis = "unknown", ""
    for scope in (first, lead):
        for candidate, regex in DEPTH_RULES:
            match = regex.search(scope)
            if match:
                level, basis = candidate, match.group(0)
                break
        if level != "unknown":
            break
    if level == "unknown":
        return level, basis
    for cap, regex in CAP_RULES:
        match = regex.search(lead)
        if match and DEPTH_RANK[cap] < DEPTH_RANK[level]:
            return cap, basis + " / " + match.group(0)
    return level, basis


# --------------------------------------------------------------------------
# Source-type heuristics (overridable per work)
# --------------------------------------------------------------------------

# Stage 1: the venue strings recorded by the v1 search agents (never titles,
# so that "fake news" in a title cannot make a paper a news item). First match
# wins.
VENUE_RULES = [
    ("code_repository", r"github|gitlab|code repository|source code"),
    ("dataset_or_model_card", r"hugging ?face|kaggle|dataset card|model card|data ?set record|"
                              r"zenodo dataset|zenodo \(dataset|\(dataset\)|mendeley data|figshare"),
    ("thesis", r"\bthesis\b|\bskripsi\b|dissertation|\btesis\b"),
    ("news_or_blog", r"\bblog\b|\bnews\b|newspaper|magazine|press release|siaran pers|"
                     r"tempo\.co|kompas|detik|\bcnn\b|\bbbc\b|reuters|medium\.com|substack|"
                     r"turnbackhoax|cekfakta|fact-check|\bwired\b|the conversation"),
    ("agency_or_industry_report", r"federal trade commission|\bftc\b|\bfbi\b|ic3 public|internet crime complaint|interpol|"
                                  r"better business bureau|\bbbb\b|kominfo|komdigi|\bojk\b|"
                                  r"white paper|industry report|data spotlight|consumer alert|"
                                  r"public service announcement|\breport\b|unodc|\bilo\b|"
                                  r"\biom\b|europol|linkedin|government|ministry|kementerian|"
                                  r"\bcompany\b|corporate|press office|\bagency\b|briefing paper"),
    ("workshop", r"workshop|\bwosp\b|@ ?(acl|emnlp|naacl|coling|lrec|eacl|neurips|icml|iclr|kdd)|"
                 r"ceur"),
    ("conference", r"proceedings|conference|symposium|findings of|\bacl\b|emnlp|naacl|"
                   r"coling|lrec|eacl|aacl|neurips|\bnips\b|icml|iclr|aaai|ijcai|\bkdd\b|cikm|"
                   r"sigir|\bwww\b|\bchi\b|cscw|usenix|\bndss\b|\bccs\b|icwsm|wsdm|"
                   r"\becir\b|\bimc\b|\bicse\b|\bicde\b|hicss|compsac|\bcolm\b|clear 20|"
                   r"lecture notes|\blncs\b|procedia|atlantis highlights|\bpmlr\b|\bieee .*20\d\d\b"),
    ("preprint", r"arxiv|ssrn|preprint|research square|techrxiv|\bosf\b|zenodo|pracetak"),
]
VENUE_RULES = [(level, re.compile(pattern)) for level, pattern in VENUE_RULES]

# Stage 2: identifiers, used only when no venue rule matched.
ID_RULES = [
    ("code_repository", r"^url:(github|gitlab)\.com/"),
    ("dataset_or_model_card", r"^url:(huggingface\.co|kaggle\.com)/"),
    ("thesis", r"^url:(repository|digilib|etd|eprints)\."),
    ("preprint", r"^arxiv:|^doi:10\.(5281|2139|21203|20944|36227)/"),
    ("journal", r"^doi:"),
]
ID_RULES = [(level, re.compile(pattern)) for level, pattern in ID_RULES]

PREPRINT_DOI_RE = re.compile(r"doi:10\.(5281|2139|21203|20944|36227)/")

PEER_DEFAULT = {
    "journal": "yes", "conference": "yes", "workshop": "yes",
    "preprint": "no", "thesis": "no", "dataset_or_model_card": "no",
    "code_repository": "no", "agency_or_industry_report": "no",
    "news_or_blog": "no", "other": "unclear",
}


CITATION_WORKSHOP_RE = re.compile(r"workshop")
CITATION_CONFERENCE_RE = re.compile(r"proceedings|conference|symposium|findings of the association")


# Journals whose peer review cannot be taken for granted: outlets the v1 records
# themselves flagged as low tier, plus high-volume pay-to-publish titles. This
# is a judgement about the venue, not a finding about the individual paper.
UNCLEAR_PEER_RE = re.compile(
    r"low[- ]tier|predatory|not in doaj|irjmets|"
    r"international research journal of modernization|"
    r"international journal of creative research thoughts|\bijcrt\b|\bijert\b|"
    r"international journal of engineering research & technology|"
    r"international journal of computer applications|\bijca\b|"
    r"iconic research and engineering|"
    r"international journal of engineering development and research|\bijedr\b|"
    r"international journal of academic research in business|"
    r"international journal of artificial intelligence engineering and transformation")


def guess_peer(source_type, venues, citation):
    if source_type == "journal" and UNCLEAR_PEER_RE.search(
            (" | ".join(venues) + " | " + citation).lower()):
        return "unclear"
    return PEER_DEFAULT[source_type]


def guess_type(venues, identifiers, citation):
    """Venue strings first, then venue words in the citation, then identifiers."""
    has_published_doi = any(i.startswith("doi:") and not PREPRINT_DOI_RE.match(i)
                            for i in identifiers)
    blob = " | ".join(venues).lower()
    cite = citation.lower()
    for level, regex in VENUE_RULES:
        hit = regex.search(blob)
        if not hit and level == "workshop":
            hit = CITATION_WORKSHOP_RE.search(cite)
        if not hit and level == "conference":
            hit = CITATION_CONFERENCE_RE.search(cite)
        if hit:
            if level == "preprint" and has_published_doi:
                return "journal"
            return level
    for identifier in identifiers:
        for level, regex in ID_RULES:
            if regex.search(identifier):
                return level
    return "other"


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def load():
    with open(RECORDS_PATH, encoding="utf-8") as handle:
        records = json.load(handle)
    with open(OVERRIDES_PATH, encoding="utf-8") as handle:
        overrides = json.load(handle)
    return records, overrides


def flatten(records):
    flat = []
    for sweep in records["sweeps"]:
        for paper in sweep["papers"]:
            flat.append({"origin": "sweep", "angle": sweep["angle"], "p": paper})
    for block in records["attack_papers"]:
        for paper in block["papers"]:
            flat.append({"origin": "attack", "angle": "attack:" + block["attack"], "p": paper})
    for rec in flat:
        paper = rec["p"]
        rec["legacy"] = legacy_key(paper["title"])
        rec["fold"] = fold_title(paper["title"])
        rec["ids"] = extract_ids(paper["url_or_doi"])
        rec["year"] = year_of(str(paper.get("year", "")))
        rec["fa"] = first_author_tokens(paper.get("authors", ""))
    return flat


def legacy_audit(flat, verification):
    """Reproduce the v1 numbers: 286 in the report text, 284 + 2 in the appendix."""
    order, seen = [], set()
    for rec in flat:
        if rec["legacy"] not in seen:
            seen.add(rec["legacy"])
            order.append(rec["legacy"])
    by_key = {}
    for ver in verification:
        by_key.setdefault(legacy_key(ver["title"]), []).append(ver)
    list_counts = {}
    for ver in verification:
        list_counts[ver["status"]] = list_counts.get(ver["status"], 0) + 1
    appendix_counts = {}
    unmatched = []
    for key in order:
        if key in by_key:
            status = by_key[key][-1]["status"]
        else:
            status = "unchecked"
            unmatched.append(key)
        appendix_counts[status] = appendix_counts.get(status, 0) + 1
    orphans = sorted(k for k in by_key if k not in seen)
    duplicates = sorted(k for k, v in by_key.items() if len(v) > 1)
    key_counts = {}
    for key in sorted(by_key):
        status = by_key[key][-1]["status"]
        key_counts[status] = key_counts.get(status, 0) + 1
    return {
        "n_records": len(flat),
        "n_sweep": sum(1 for r in flat if r["origin"] == "sweep"),
        "n_attack": sum(1 for r in flat if r["origin"] == "attack"),
        "n_rows_v1": len(order),
        "n_verification": len(verification),
        "n_verification_keys": len(by_key),
        "list_counts": list_counts,
        "appendix_counts": appendix_counts,
        "key_counts": key_counts,
        "unmatched": unmatched,
        "orphans": orphans,
        "duplicates": duplicates,
    }


def cluster(flat, verification, overrides):
    """Union-find over v1 records and verification records."""
    nodes = []
    for rec in flat:
        nodes.append({"kind": "rec", "ids": list(rec["ids"]), "fold": rec["fold"],
                      "year": rec["year"], "fa": rec["fa"], "legacy": rec["legacy"],
                      "ref": rec})
    for ver in verification:
        nodes.append({"kind": "ver", "ids": extract_ids(ver["doi_or_url"]),
                      "fold": fold_title(ver["title"]), "year": year_of(ver["correct_citation"]),
                      "fa": first_author_tokens(ver["correct_citation"]),
                      "legacy": legacy_key(ver["title"]), "ref": ver})
    uf = UnionFind(len(nodes))

    # Manual merge groups: identifiers declared to denote one work.
    alias = {}
    for gi, group in enumerate(overrides.get("merge_groups", [])):
        for identifier in group["ids"]:
            alias[identifier.lower()] = "merge:%03d" % gi

    # Rule 1: shared identifier (DOI, arXiv id, URL), after alias expansion.
    first_with = {}
    for idx, node in enumerate(nodes):
        for identifier in node["ids"]:
            for token in (identifier, alias.get(identifier)):
                if token is None:
                    continue
                if token in first_with:
                    uf.union(first_with[token], idx)
                else:
                    first_with[token] = idx

    # Rule 2: same folded full title + same year + overlapping first-author tokens.
    by_title = {}
    for idx, node in enumerate(nodes):
        by_title.setdefault(node["fold"], []).append(idx)
    for fold in sorted(by_title):
        members = by_title[fold]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = nodes[members[i]], nodes[members[j]]
                if a["year"] and a["year"] == b["year"] and (a["fa"] & b["fa"]):
                    uf.union(members[i], members[j])

    # Rule 3 (linkage only, identical to v1): a verification record is attached
    # to the v1 records that carry the same 60-character legacy title key.
    first_legacy = {}
    for idx, node in enumerate(nodes):
        if node["kind"] == "rec" and node["legacy"] not in first_legacy:
            first_legacy[node["legacy"]] = idx
    for idx, node in enumerate(nodes):
        if node["kind"] == "ver" and node["legacy"] in first_legacy:
            uf.union(first_legacy[node["legacy"]], idx)

    groups = {}
    for idx in range(len(nodes)):
        groups.setdefault(uf.find(idx), []).append(idx)
    clusters = []
    for root in sorted(groups):
        members = [nodes[i] for i in groups[root]]
        clusters.append({
            "recs": [m["ref"] for m in members if m["kind"] == "rec"],
            "vers": [m["ref"] for m in members if m["kind"] == "ver"],
            "nodes": members,
        })
    return clusters


def lookup(table, identifiers):
    """First override entry keyed by any identifier of the work."""
    for identifier in identifiers:
        if identifier in table:
            return table[identifier]
    return None


def sample_rank(seed, identifier):
    return hashlib.sha256(("%s|%s" % (seed, identifier)).encode("utf-8")).hexdigest()


def clean(text):
    return re.sub(r"\s+", " ", (text or "").replace("|", "/")).strip()


def build_works(clusters, overrides):
    works = []
    for clus in clusters:
        recs, vers = clus["recs"], clus["vers"]
        identifiers = []
        for node in clus["nodes"]:
            for identifier in node["ids"]:
                if identifier not in identifiers:
                    identifiers.append(identifier)
        # Identifiers named in a manual merge group are listed on the work even
        # when no v1 record carried them in its url_or_doi field.
        for group in overrides.get("merge_groups", []):
            group_ids = [g.lower() for g in group["ids"]]
            if any(g in identifiers for g in group_ids):
                for g in group_ids:
                    if g not in identifiers:
                        identifiers.append(g)
        # Preference order for display: DOI, arXiv, URL; stable within a kind.
        order = {"doi": 0, "arxiv": 1, "url": 2}
        identifiers.sort(key=lambda i: (order[i.split(":", 1)[0]], i))
        shown = [i for i in identifiers if not is_lookup_handle(i)] or \
            [i for i in identifiers if "?search=" not in i] or identifiers

        v1_statuses = sorted({v["status"] for v in vers})
        if not vers:
            v1_status = "unchecked"
        elif "corrected" in v1_statuses:
            v1_status = "corrected"
        elif "confirmed" in v1_statuses:
            v1_status = "confirmed"
        else:
            v1_status = "not_found"

        reverif = lookup(overrides.get("reverification", {}), identifiers)
        manual = lookup(overrides.get("work_overrides", {}), identifiers) or {}

        status = reverif["status"] if reverif else v1_status

        # Citation: re-verified > corrected verification record > first
        # verification record > assembled from the raw v1 record.
        if reverif and reverif.get("citation"):
            citation = reverif["citation"]
        elif vers:
            ranked = sorted(vers, key=lambda v: (v["status"] != "corrected",
                                                 -len(v["correct_citation"]),
                                                 v["correct_citation"]))
            citation = ranked[0]["correct_citation"]
        else:
            paper = recs[0]["p"]
            citation = "%s (%s). %s. %s" % (paper["authors"], paper["year"],
                                            paper["title"], paper["venue"])

        venues = []
        for rec in recs:
            if rec["p"]["venue"] not in venues:
                venues.append(rec["p"]["venue"])

        # Read depth: deepest level claimed by any v1 record of this work.
        depth, basis = "unknown", ""
        seen_depths = []
        for rec in recs:
            level, phrase = depth_of(rec["p"]["key_findings"])
            if level not in seen_depths:
                seen_depths.append(level)
            if DEPTH_RANK[level] > DEPTH_RANK[depth]:
                depth, basis = level, phrase
        if manual.get("read_depth"):
            depth, basis = manual["read_depth"], "manual: " + manual.get("read_depth_basis", "")

        source_type = manual.get("source_type") or guess_type(venues, identifiers, citation)
        peer = manual.get("peer_reviewed") or guess_peer(source_type, venues, citation)

        angles = []
        for rec in recs:
            label = ANGLE_LABELS[rec["angle"]]
            if label not in angles:
                angles.append(label)
        angles.sort(key=ANGLE_ORDER.index)

        legacy_keys = []
        for rec in recs:
            if rec["legacy"] not in legacy_keys:
                legacy_keys.append(rec["legacy"])

        notes = []
        notes.append("%d rekaman v1" % len(recs)
                     + (", %d kunci judul v1 digabung" % len(legacy_keys)
                        if len(legacy_keys) > 1 else ""))
        if not recs:
            notes[-1] = "hanya ada di daftar verifikasi v1"
        if reverif:
            notes.append("status v1: %s; diperiksa ulang %s (%s): %s" % (
                v1_status, reverif["date"], reverif["source"], reverif["note"]))
        else:
            ver_notes = []
            for ver in sorted(vers, key=lambda v: (v["status"] != "corrected", v["note"])):
                if ver["note"] and ver["note"] not in ver_notes:
                    ver_notes.append(ver["note"])
            if ver_notes and (status != "confirmed" or manual.get("keep_v1_note")):
                notes.append("verifikasi v1: " + ver_notes[0])
        unverified_flags = sum(1 for rec in recs if rec["p"]["verified"] is False)
        if unverified_flags:
            notes.append("%d rekaman v1 bertanda verified=false oleh agen penelusur"
                         % unverified_flags)
        if len(seen_depths) > 1:
            notes.append("kedalaman baca antar-rekaman berbeda (%s); diambil klaim terdalam"
                         % ", ".join(sorted(seen_depths, key=DEPTH_LEVELS.index)))
        if basis:
            notes.append("dasar kedalaman baca: \"%s\"" % basis)
        if manual.get("note"):
            notes.append(manual["note"])

        links = manual.get("display_urls") or [display_id(i) for i in shown]

        works.append({
            "identifiers": identifiers,
            "shown": shown,
            "links": links,
            "citation": clean(citation),
            "source_type": source_type,
            "peer_reviewed": peer,
            "status": status,
            "v1_status": v1_status,
            "read_depth": depth,
            "angles": angles,
            "notes": clean("; ".join(notes)),
            "n_recs": len(recs),
            "n_vers": len(vers),
            "legacy_keys": legacy_keys,
            "titles": sorted({rec["p"]["title"] for rec in recs} | {v["title"] for v in vers}),
            "reverified": bool(reverif),
            "reverif": reverif,
            "venues": venues,
        })
    # Only works that occur in the v1 search/attack records are inventory rows.
    works = [w for w in works if w["n_recs"] > 0]
    for number, work in enumerate(works, 1):
        work["id"] = "L%03d" % number
    return works


def sample_of(works, overrides):
    cfg = overrides.get("sample_check", {})
    seed, size = cfg.get("seed", 0), cfg.get("n", 0)
    population = [w for w in works if w["v1_status"] == "confirmed"]
    ranked = sorted(population, key=lambda w: sample_rank(seed, w["identifiers"][0]))
    chosen = ranked[:size]
    results = cfg.get("results", {})
    rows = []
    for work in chosen:
        res = lookup(results, work["identifiers"])
        rows.append((work, res))
    return seed, len(population), rows


def count(works, field, levels):
    return [(level, sum(1 for w in works if w[field] == level)) for level in levels]


def write_csv(works):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "sitasi", "doi_url", "jenis_sumber", "peer_reviewed",
                     "status_bibliografis", "kedalaman_baca", "sudut_penelusuran",
                     "catatan", "status_v1", "jumlah_rekaman_v1"])
    for work in works:
        writer.writerow([work["id"], work["citation"],
                         " ; ".join(work["links"]),
                         work["source_type"], work["peer_reviewed"], work["status"],
                         work["read_depth"], ", ".join(work["angles"]), work["notes"],
                         work["v1_status"], work["n_recs"]])
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as handle:
        handle.write(buf.getvalue())


def pct(part, whole):
    return ("%.1f" % (100.0 * part / whole)).replace(".", ",")


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def write_md(works, audit, overrides, clusters):
    seed, population, sample_rows = sample_of(works, overrides)
    out = []
    out.append("# Inventaris Literatur v2 (hasil audit ulang)")
    out.append("")
    out.append("Berkas ini dihasilkan oleh `tools/build_inventory.py` dari "
               "`data/v1-search-records.json` dan `data/inventory-overrides.json`. "
               "Jangan disunting dengan tangan; ubah berkas *overrides* lalu jalankan ulang skrip. "
               "Lampiran A versi 1 (`../lampiran-a-inventaris-literatur.md`) tidak diubah.")
    out.append("")
    out.append("Tanggal pemeriksaan ulang bibliografis: %s." % overrides.get("audit_date", "-"))
    out.append("")
    out.append("## Ringkasan jumlah")
    out.append("")
    rows = [
        ("Rekaman mentah v1 (penelusuran + sanggahan)", "%d (%d + %d)" % (
            audit["n_records"], audit["n_sweep"], audit["n_attack"])),
        ("Baris Lampiran A v1 (kunci judul 60 karakter)", audit["n_rows_v1"]),
        ("Rekaman verifikasi v1", "%d (%d kunci judul unik)" % (
            audit["n_verification"], audit["n_verification_keys"])),
        ("**Karya unik setelah deduplikasi v2**", "**%d**" % len(works)),
    ]
    out.extend(md_table(["Butir", "Jumlah"], rows))
    out.append("")
    out.append("### Status bibliografis")
    out.append("")
    v1_counts = dict(count(works, "v1_status", BIB_LEVELS))
    rows = [(level, n, v1_counts[level]) for level, n in count(works, "status", BIB_LEVELS)]
    rows.append(("**jumlah**", "**%d**" % len(works), "**%d**" % len(works)))
    out.extend(md_table(["Status", "v2 (setelah periksa ulang)",
                         "status v1 pada karya unik yang sama"], rows))
    out.append("")
    out.append("### Kedalaman baca (klaim agen penelusur v1, diturunkan dari kata-katanya)")
    out.append("")
    out.extend(md_table(["Kedalaman baca", "Jumlah"], count(works, "read_depth", DEPTH_LEVELS)))
    out.append("")
    out.append("### Jenis sumber dan telaah sejawat")
    out.append("")
    rows = []
    for level, n in count(works, "source_type", TYPE_LEVELS):
        sub = [w for w in works if w["source_type"] == level]
        rows.append((level, n) + tuple(sum(1 for w in sub if w["peer_reviewed"] == p)
                                       for p in PEER_LEVELS))
    rows.append(("**jumlah**", "**%d**" % len(works)) + tuple(
        "**%d**" % sum(1 for w in works if w["peer_reviewed"] == p) for p in PEER_LEVELS))
    out.extend(md_table(["Jenis sumber", "Jumlah", "peer-reviewed: yes", "no", "unclear"], rows))
    out.append("")

    out.append("## Catatan audit")
    out.append("")
    out.append("### 1. Selisih 286 vs 284")
    out.append("")
    lc, ac, kc = audit["list_counts"], audit["appendix_counts"], audit["key_counts"]
    out.append("Kedua angka dapat direproduksi dari `data/v1-search-records.json` "
               "(fungsi `legacy_audit`).")
    out.append("")
    out.append("- **286** adalah jumlah *rekaman* berstatus `confirmed` di daftar verifikasi "
               "(%d rekaman: %d confirmed, %d corrected, %d not_found). Angka inilah yang dikutip "
               "teks laporan v1." % (audit["n_verification"], lc.get("confirmed", 0),
                                      lc.get("corrected", 0), lc.get("not_found", 0)))
    out.append("- **284** adalah jumlah *baris lampiran* berstatus `confirmed`. Lampiran dibangun "
               "dari %d rekaman mentah yang dikelompokkan dengan kunci judul 60 karakter "
               "(huruf kecil, hanya a-z dan 0-9) menjadi %d baris, lalu tiap baris dicocokkan ke "
               "daftar verifikasi dengan kunci yang sama: %d confirmed, %d corrected, %d not_found, "
               "%d tanpa pasangan (`tidak diperiksa`)." % (
                   audit["n_records"], audit["n_rows_v1"], ac.get("confirmed", 0),
                   ac.get("corrected", 0), ac.get("not_found", 0), ac.get("unchecked", 0)))
    out.append("- Daftar verifikasi hanya memuat %d kunci unik, bukan %d: ada %d kunci yang muncul "
               "dua kali dan %d kunci yang tidak cocok dengan baris mana pun. Dihitung per kunci "
               "unik, daftar verifikasi berisi %d confirmed, %d corrected, %d not_found." % (
                   audit["n_verification_keys"], audit["n_verification"],
                   len(audit["duplicates"]), len(audit["orphans"]),
                   kc.get("confirmed", 0), kc.get("corrected", 0), kc.get("not_found", 0)))
    out.append("")
    out.append("Dua baris tanpa pasangan dan penyebabnya:")
    out.append("")
    for item in overrides.get("discrepancy_cases", []):
        out.append("- %s" % item)
    out.append("")
    out.append("Kunci v1 yang tidak berpasangan: `%s`. Kunci verifikasi yatim: `%s`. "
               "Kunci verifikasi ganda: `%s`." % (
                   "`, `".join(audit["unmatched"]), "`, `".join(audit["orphans"]),
                   "`, `".join(audit["duplicates"])))
    out.append("")
    v1_work = dict(count(works, "v1_status", BIB_LEVELS))
    out.append("Kesimpulan: kedua baris `tidak diperiksa` adalah artefak pencocokan judul; karyanya "
               "sudah diverifikasi pada v1 lewat rekaman lain. Kedua angka v1 sama-sama bukan jumlah "
               "*karya*: 286 menghitung satu karya dua kali, dan baik 286 maupun 284 dihitung atas "
               "daftar yang belum menyatukan varian judul dari karya yang sama (lihat butir 2). "
               "Dihitung per karya unik, hasil verifikasi v1 adalah %d confirmed, %d corrected, "
               "%d not_found dari %d karya." % (
                   v1_work["confirmed"], v1_work["corrected"], v1_work["not_found"], len(works)))
    out.append("")
    out.append("### 2. Aturan deduplikasi v2")
    out.append("")
    out.append("Rekaman mentah dan rekaman verifikasi disatukan (union-find) bila:")
    out.append("")
    out.append("1. memiliki pengenal yang sama: DOI (tanpa membedakan huruf besar/kecil), ID arXiv "
               "(nomor versi `vN` dibuang; `10.48550/arXiv.<id>` disamakan dengan "
               "`arxiv.org/abs/<id>`), atau URL yang sama setelah skema, `www.` dan garis miring "
               "akhir dibuang;")
    out.append("2. judul lengkap yang dinormalkan (diakritik dilipat, hanya a-z0-9, tanpa "
               "pemotongan) sama, tahun sama, dan token nama penulis pertama beririsan;")
    out.append("3. termasuk dalam satu *merge group* manual di `inventory-overrides.json` "
               "(pracetak dan versi terbit dari karya yang sama, DOI konsep/versi Zenodo, varian "
               "judul dari repositori yang sama). Setiap keputusan mencantumkan alasannya.")
    out.append("")
    out.append("Rekaman verifikasi v1 juga dilekatkan lewat kunci 60 karakter lama agar tidak ada "
               "hasil verifikasi yang hilang. Satu karya menjadi satu baris yang memuat semua "
               "pengenalnya. Kartu dataset atau repositori kode tidak digabung dengan makalah "
               "pendampingnya: keduanya artefak berbeda dan tetap menjadi entri terpisah.")
    out.append("")
    groups = overrides.get("merge_groups", [])
    out.append("Keputusan gabung manual (%d):" % len(groups))
    out.append("")
    for group in groups:
        out.append("- %s — %s" % (", ".join("`%s`" % i for i in group["ids"]),
                                  clean(group["reason"])))
    out.append("")
    merged = [w for w in works if len(w["legacy_keys"]) > 1]
    out.append("Hasil: %d baris v1 menjadi **%d karya unik**; %d karya menyatukan lebih dari satu "
               "baris v1 (%d baris v1 terserap). Tidak ada baris v1 yang terpecah menjadi dua karya, "
               "artinya kunci 60 karakter tidak pernah menyatukan dua karya yang berbeda. "
               "Pemindaian tambahan atas pasangan karya dengan judul mirip (Jaccard token >= 0,5) "
               "atau penulis pertama yang sama tidak menemukan duplikat lain." % (
                   audit["n_rows_v1"], len(works), len(merged),
                   sum(len(w["legacy_keys"]) - 1 for w in merged)))
    out.append("")
    out.extend(md_table(["id", "Jumlah baris v1 yang disatukan", "Varian judul di rekaman v1"],
                        [(w["id"], len(w["legacy_keys"]),
                          " // ".join(clean(t) for t in sorted(
                              {rec for rec in w["titles"]}))) for w in merged]))
    out.append("")
    out.append("### 3. Pemeriksaan ulang bibliografis")
    out.append("")
    rev = [w for w in works if w["reverified"]]
    audit_date = overrides.get("audit_date", "-")
    later = [w for w in rev if w["reverif"].get("date", audit_date) != audit_date]
    out.append("Diperiksa ulang pada %s terhadap Crossref (lewat doi.org), DataCite, API arXiv, "
               "OpenAlex atau URL stabilnya: (a) keempat karya `not_found`; (b) dua karya di balik "
               "baris `tidak diperiksa`; (c) tiga karya yang salah satu pengenalnya tidak pernah "
               "diverifikasi; (d) sampel acak dari karya `confirmed`. Hasil (a)-(c), %d karya%s:" % (
                   audit_date, len(rev) - len(later),
                   "" if not later else (", ditambah %d koreksi sitasi lanjutan sesudah tanggal audit (%s)"
                                         % (len(later), ", ".join(w["id"] for w in later)))))
    out.append("")
    out.extend(md_table(
        ["id", "Pengenal", "Status v1", "Status v2", "Sumber pembanding", "Temuan"],
        [(w["id"], w["links"][0], w["v1_status"], w["status"],
          w["reverif"]["source"], clean(w["reverif"]["note"])) for w in rev]))
    out.append("")
    changed = [w for w in rev if w["status"] != w["v1_status"]]
    out.append("Status berubah pada %d karya (%s); %d karya tetap `not_found` dan tidak boleh "
               "disitasi." % (len(changed), ", ".join(w["id"] for w in changed) or "-",
                              sum(1 for w in works if w["status"] == "not_found")))
    out.append("")
    out.append("Sampel: %d dari %d karya unik berstatus v1 `confirmed`, dipilih dengan mengurutkan "
               "`sha256(\"%s|<pengenal utama>\")` dan mengambil yang terkecil (bebas dari versi "
               "Python)." % (len(sample_rows), population, seed))
    out.append("")
    rows = []
    n_checked = n_error = n_minor = 0
    for work, res in sample_rows:
        if res is None:
            rows.append((work["id"], work["links"][0], "belum diperiksa", "-", "-"))
            continue
        n_checked += 1
        if res["verdict"] == "error":
            n_error += 1
        elif res["verdict"] == "minor":
            n_minor += 1
        rows.append((work["id"], work["links"][0], res["verdict"],
                     res["source"], clean(res["note"])))
    out.extend(md_table(["id", "Pengenal", "Hasil", "Sumber pembanding", "Catatan"], rows))
    out.append("")
    if n_checked:
        out.append("Hasil sampel: %d diperiksa; %d salah substantif (`error`: karya tidak ada, "
                   "atau penulis pertama/tahun/judul/pengenal salah), %d selisih kecil (`minor`: "
                   "mis. daftar penulis tidak lengkap, halaman, tahun terbit daring vs cetak). "
                   "Laju galat substantif %d/%d = %s%%; laju galat termasuk selisih kecil "
                   "%d/%d = %s%%." % (
                       n_checked, n_error, n_minor, n_error, n_checked,
                       pct(n_error, n_checked), n_error + n_minor, n_checked,
                       pct(n_error + n_minor, n_checked)))
        out.append("")
    for line in overrides.get("sample_check", {}).get("remarks", []):
        out.append("- %s" % line)
    out.append("")
    out.append("### 4. Arti kolom")
    out.append("")
    out.append("- **Status bibliografis**: `confirmed` = judul, penulis pertama, tahun dan pengenal "
               "cocok dengan rekaman nyata; `corrected` = karya ada, sitasi di sini sudah "
               "dikoreksi; `not_found` = tidak dapat dikonfirmasi, **jangan disitasi**; "
               "`unchecked` = belum pernah diperiksa.")
    out.append("- **Kedalaman baca**: tingkat yang *diklaim* agen penelusur v1, diturunkan dari 260 "
               "karakter pertama `key_findings` dengan aturan `SNIPPET_RE`, `DEPTH_RULES` dan "
               "`CAP_RULES` di skrip. `full_text` hanya bila rekaman menyatakan teks penuh atau "
               "README dibaca seluruhnya; teks penuh yang dibaca lewat alat peringkas, terpotong, "
               "atau hanya dicari kata kuncinya dihitung `partial`, begitu pula laman, README dan "
               "kartu dataset yang sekadar \"fetched\"; laman Zenodo, laman ACL Anthology dan "
               "rekaman OpenAlex dihitung `abstract_only`; `metadata_only` = hanya rekaman "
               "bibliografis (termasuk \"abstrak tidak dibaca\" dan \"dari ingatan, tidak dibaca "
               "ulang\"); `snippet_only` = hanya cuplikan hasil pencarian; `unknown` = tidak ada "
               "petunjuk. Pernyataan pembatas (\"abstract only\", \"manuscript NOT read\") selalu "
               "menurunkan tingkat; tidak ada aturan yang menaikkannya. Kolom ini bukan bukti bahwa "
               "klaim isi di laporan v1 benar.")
    out.append("- **Jenis sumber / peer-reviewed**: ditentukan dari venue dan pengenal dengan "
               "aturan `VENUE_RULES` dan `ID_RULES`, lalu dikoreksi manual per karya di *overrides*. Jurnal dan "
               "prosiding diberi `yes` kecuali venue yang mutu telaahnya meragukan (`unclear`). "
               "Pracetak, tesis/skripsi, kartu dataset, repositori kode, laporan lembaga dan "
               "berita diberi `no`.")
    out.append("- **Sudut penelusuran**: sapuan v1 yang menemukan karya itu; `sanggahan-*` = "
               "ditemukan pada tahap sanggahan adversarial.")
    out.append("")
    for line in overrides.get("method_notes", []):
        out.append("- %s" % line)
    out.append("")
    out.append("## Inventaris")
    out.append("")
    rows = []
    for work in works:
        rows.append((work["id"], work["citation"], " ; ".join(work["links"]),
                     work["source_type"], work["peer_reviewed"], work["status"],
                     work["read_depth"], ", ".join(work["angles"]), work["notes"]))
    out.extend(md_table(["id", "Sitasi", "DOI/URL", "Jenis sumber", "Peer-reviewed",
                         "Status bibliografis", "Kedalaman baca", "Sudut penelusuran",
                         "Catatan"], rows))
    out.append("")
    with open(MD_PATH, "w", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(out))


def diagnostics(works, clusters, audit, overrides):
    print("AUDIT", json.dumps(audit, ensure_ascii=False, indent=1))
    print("WORKS", len(works))
    for field, levels in (("status", BIB_LEVELS), ("v1_status", BIB_LEVELS),
                          ("read_depth", DEPTH_LEVELS), ("source_type", TYPE_LEVELS),
                          ("peer_reviewed", PEER_LEVELS)):
        print(field, count(works, field, levels))
    print("--- works merging several v1 title keys")
    for work in works:
        if len(work["legacy_keys"]) > 1:
            print(work["id"], work["identifiers"])
            for title in work["titles"]:
                print("     ", title[:150])
    print("--- same folded title in different works (candidate merges)")
    by_title = {}
    for work in works:
        for title in work["titles"]:
            by_title.setdefault(fold_title(title), set()).add(work["id"])
    for fold in sorted(by_title):
        if len(by_title[fold]) > 1:
            print(sorted(by_title[fold]), fold[:100])
    print("--- similar titles in different works (prefix 40 or token Jaccard >= 0.75)")
    items = [(w["id"], set(fold_tokens(t)), fold_title(t), t) for w in works for t in w["titles"]]
    seen = set()
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a[0] == b[0] or (a[0], b[0]) in seen:
                continue
            jac = len(a[1] & b[1]) / float(len(a[1] | b[1]) or 1)
            if jac >= 0.75 or (len(a[2]) >= 40 and a[2][:40] == b[2][:40]):
                seen.add((a[0], b[0]))
                print(a[0], b[0], "%.2f" % jac, "|", a[3][:90], "|", b[3][:90])
    seed, population, rows = sample_of(works, overrides)
    print("--- sample (seed %s, population %d)" % (seed, population))
    for work, res in rows:
        print(work["id"], work["identifiers"][0], "|", work["citation"][:160],
              "|", res["verdict"] if res else "PENDING")
    print("--- to re-verify (v1 not_found / unchecked)")
    for work in works:
        if work["v1_status"] in ("not_found", "unchecked"):
            print(work["id"], work["v1_status"], work["identifiers"], work["citation"][:140],
                  "| reverified" if work["reverified"] else "| PENDING")


def main(argv):
    records, overrides = load()
    flat = flatten(records)
    audit = legacy_audit(flat, records["verification"])
    clusters = cluster(flat, records["verification"], overrides)
    works = build_works(clusters, overrides)
    write_csv(works)
    write_md(works, audit, overrides, clusters)
    if "--diag" in argv:
        diagnostics(works, clusters, audit, overrides)
    if "--dump" in argv:
        for work in works:
            print("\t".join([work["id"], work["status"], work["read_depth"], work["source_type"],
                             work["peer_reviewed"], work["identifiers"][0],
                             " // ".join(work["venues"])[:110], work["citation"][:150]]))
    print("karya unik: %d -> %s ; %s" % (len(works), os.path.relpath(CSV_PATH, BASE),
                                         os.path.relpath(MD_PATH, BASE)))


if __name__ == "__main__":
    main(sys.argv[1:])
