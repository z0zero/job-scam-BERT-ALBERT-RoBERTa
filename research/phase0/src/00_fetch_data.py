"""Step 00 - fetch EMSCAD (Kaggle release) and establish data provenance.

    python src/00_fetch_data.py            download what is missing, verify, compare copies
    python src/00_fetch_data.py --force    re-download every copy even if cached
    python src/00_fetch_data.py --offline  only verify the local file (no network, no JSON rewrite)

The primary copy is the public Hugging Face mirror named in the task.  The
script then fetches further copies (the Kaggle release itself, other Hugging
Face repositories and GitHub repositories), hashes each one and records
whether it is byte-identical to the primary copy, or, if not, whether the
parsed row-level content is identical.  Any mismatch of the primary copy with
the pinned size, sha256, shape or fraud count aborts with a non-zero exit
status, and a freshly downloaded primary copy that fails the checksum is never
installed as data/fake_job_postings.csv.

Outputs
    data/fake_job_postings.csv            (never committed)
    data/mirrors/<source id>/...          (never committed)
    artifacts/fetch_log.jsonl             (timestamps of each fetch; never committed)
    results/data_provenance.json          (committed; contains no timestamps)
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import shutil
import ssl
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import common as C

USER_AGENT = "phase0-data-fetch/1.0 (python-urllib)"
TIMEOUT = 300
HF = "https://huggingface.co"
GH_RAW = "https://raw.githubusercontent.com"
KAGGLE_REF = "shivamb/real-or-fake-fake-jobposting-prediction"

SOURCES = [
    dict(id="hf_victor", separate_upload=True, role="primary", kind="csv", host="Hugging Face",
         repo="victor/real-or-fake-fake-jobposting-prediction",
         url=f"{HF}/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
         independence="Third-party upload of the Kaggle file (2022). Primary copy used by the harness."),
    dict(id="kaggle_shivamb_v1", separate_upload=True, role="upstream_release", kind="zip", host="Kaggle",
         repo=KAGGLE_REF, member="fake_job_postings.csv",
         url=f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}",
         independence="The Kaggle release itself (owner shivamb, version 1, 2020-02-29), downloaded "
                      "from Kaggle without credentials as a zip archive. This is the file every other "
                      "copy claims to mirror."),
    dict(id="hf_haoxianc", separate_upload=True, role="mirror", kind="csv", host="Hugging Face",
         repo="haoxianc/shivamb_real-or-fake-fake-jobposting-prediction",
         url=f"{HF}/datasets/haoxianc/shivamb_real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
         independence="Separate uploader with its own dataset card (tag kaggle-mirror); uploaded "
                      "independently of hf_victor."),
    dict(id="hf_haja17", separate_upload=False, role="mirror", kind="csv", host="Hugging Face",
         repo="haja17/real-or-fake-fake-jobposting-prediction",
         url=f"{HF}/datasets/haja17/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
         independence="Probably a duplicate of hf_victor (identical README and .gitattributes sizes); "
                      "counted as a copy, NOT as independent evidence."),
    dict(id="hf_nehalvatss", separate_upload=False, role="mirror", kind="csv", host="Hugging Face",
         repo="nehalvatss/real-or-fake-fake-jobposting-prediction",
         url=f"{HF}/datasets/nehalvatss/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
         independence="Probably a duplicate of hf_victor; NOT independent evidence."),
    dict(id="hf_adilsharma2007", separate_upload=False, role="mirror", kind="csv", host="Hugging Face",
         repo="ADILSHARMA2007/real-or-fake-fake-jobposting-prediction",
         url=f"{HF}/datasets/ADILSHARMA2007/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
         independence="Probably a duplicate of hf_victor; NOT independent evidence."),
    dict(id="gh_anshupriya2694", separate_upload=True, role="mirror", kind="csv", host="GitHub",
         repo="Anshupriya2694/Fake-Job-Posting-Prediction",
         url=f"{GH_RAW}/Anshupriya2694/Fake-Job-Posting-Prediction/master/data/fake_job_postings.csv",
         independence="Project repository created 2020-06-16, two years before hf_victor existed; a "
                      "separate copy of the Kaggle download on a different host. Branch URL (the commit "
                      "could not be pinned: the GitHub API is not enabled for third-party repositories "
                      "in the session that built this harness)."),
    dict(id="gh_isabelanyc", separate_upload=True, role="mirror", kind="csv", host="GitHub",
         repo="isabelanyc/Fake-Job-Posting-Prediction",
         url=f"{GH_RAW}/isabelanyc/Fake-Job-Posting-Prediction/main/data/fake_job_postings.csv",
         independence="Project repository created 2021-05-24 (not a fork); separate copy on a different "
                      "host. Branch URL."),
    dict(id="gh_aehabv", separate_upload=True, role="mirror", kind="csv", host="GitHub",
         repo="aehabv/Indeed-fake-job-posting-prediction",
         url=f"{GH_RAW}/aehabv/Indeed-fake-job-posting-prediction/main/data/fake_job_postings.csv",
         independence="Project repository created 2023-05-12 (not a fork). Stored with LF line endings "
                      "(the release uses CRLF), so it is NOT byte-identical; it is compared at row level. "
                      "Branch URL."),
]

ORIGINAL_SOURCE_URL = "https://emscad.samos.aegean.gr/"

# Attempts made by hand on 2026-12-17 from the cloud session that built this
# harness.  They depend on that session's network, so the script does not
# repeat them (except the probe of the original page, see probe_original).
NOT_OBTAINED = [
    dict(source="University of the Aegean EMSCAD page (original publisher)",
         url="http://emscad.samos.aegean.gr/",
         outcome="HTTP answers 301 to https://emscad.samos.aegean.gr/. The HTTPS endpoint presents a "
                 "certificate with subject CN=*.aegean.gr, which does not cover the two-level host name "
                 "emscad.samos.aegean.gr, so certificate verification fails. TLS verification was not "
                 "disabled, so neither the page nor the original file nor any checksum was read. The "
                 "script re-probes this URL on every online run (see original_source_probe)."),
    dict(source="Internet Archive Wayback Machine snapshot of the EMSCAD page",
         url="https://web.archive.org/web/20180117185518/http://emscad.samos.aegean.gr:80/",
         outcome="The availability API (archive.org/wayback/available) reports a snapshot dated "
                 "2018-01-17, but every connection to web.archive.org (CDX API and the snapshot itself, "
                 "five attempts) was reset inside the session's egress tunnel, and the session's web "
                 "fetch tool refuses that host. The snapshot was not read."),
    dict(source="Zenodo", url="https://zenodo.org/api/records?q=EMSCAD",
         outcome="HTTP 403 from Zenodo ('restricted due to unusual traffic from your network'), on two "
                 "attempts. Not retried. No Zenodo deposit of EMSCAD is known to the authors of this "
                 "harness either."),
    dict(source="Pinned commits of the GitHub copies",
         url="https://api.github.com/repos/<owner>/<repo>/commits",
         outcome="raw.githubusercontent.com is reachable (three copies were hashed), but the GitHub API "
                 "answers 403 for third-party repositories in this session, so the three GitHub copies "
                 "are referenced by branch name, not by commit."),
    dict(source="Derived Hugging Face datasets (james-burton/fake_job_postings2, "
                "multabench/core-text-cls-fake-job-posting)",
         url="https://huggingface.co/datasets/james-burton/fake_job_postings2",
         outcome="Parquet re-packagings with changed columns/splits; not compared because the pinned "
                 "environment has no parquet reader and they are not copies of the release file."),
]


def http_get(url: str, headers: dict | None = None, with_headers: bool = False):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        body = response.read()
        return (body, response.headers) if with_headers else body


def log_fetch(entry: dict) -> None:
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    entry = dict(entry, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    with open(C.ARTIFACTS_DIR / "fetch_log.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def local_path(source: dict) -> Path:
    if source["role"] == "primary":
        return C.DATA_FILE
    name = "archive.zip" if source["kind"] == "zip" else "fake_job_postings.csv"
    return C.DATA_DIR / "mirrors" / source["id"] / name


def fetch(source: dict, force: bool) -> Path:
    path = local_path(source)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {source['id']}: {source['url']}", flush=True)
    payload = http_get(source["url"])
    digest = hashlib.sha256(payload).hexdigest()
    log_fetch(dict(id=source["id"], url=source["url"], bytes=len(payload), sha256=digest))
    if source["role"] == "primary" and (len(payload) != C.EXPECTED_BYTES or digest != C.EXPECTED_SHA256):
        # fail loudly and do not install a file that is not the pinned release
        raise C.DataIntegrityError(
            f"download from {source['url']}: {len(payload)} bytes, sha256 {digest}; expected "
            f"{C.EXPECTED_BYTES} bytes, sha256 {C.EXPECTED_SHA256}. Nothing was written to {path}.")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return path


def csv_path_of(source: dict, path: Path) -> tuple[Path, dict]:
    """Return the CSV to hash; for zip sources extract the member next to the archive."""
    if source["kind"] != "zip":
        return path, {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        info = archive.getinfo(source["member"])
        target = path.parent / source["member"]
        with archive.open(info) as member, open(target, "wb") as out:
            shutil.copyfileobj(member, out)
    extra = dict(archive_bytes=path.stat().st_size, archive_sha256=C.sha256_file(path),
                 archive_members=names, member=source["member"],
                 member_crc32=f"{info.CRC:08x}",
                 member_timestamp_in_archive="%04d-%02d-%02dT%02d:%02d:%02d" % info.date_time)
    return target, extra


def row_level_identical(path_a: Path, path_b: Path) -> dict:
    """Parse both files as strings and compare cell by cell; describe the byte-level difference."""
    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    a, b = read(path_a), read(path_b)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return dict(identical=False, reason=f"shape/columns differ: {a.shape} vs {b.shape}")
    differing = int((a.values != b.values).sum())
    raw_a, raw_b = path_a.read_bytes(), path_b.read_bytes()
    return dict(
        identical=differing == 0, differing_cells=differing, cells_compared=int(a.size),
        crlf_line_ends=dict(primary=raw_a.count(b"\r\n"), copy=raw_b.count(b"\r\n")),
        byte_identical_after_crlf_to_lf=raw_a.replace(b"\r\n", b"\n") == raw_b.replace(b"\r\n", b"\n"),
    )


def hf_published_sha256(repo: str) -> dict:
    """sha256 that Hugging Face itself reports for the LFS object (host-side checksum)."""
    try:
        tree = json.loads(http_get(f"{HF}/api/datasets/{repo}/tree/main?recursive=true"))
        info = json.loads(http_get(f"{HF}/api/datasets/{repo}"))
        for item in tree:
            if item.get("path") == "fake_job_postings.csv":
                return dict(available=True, sha256=(item.get("lfs") or {}).get("oid"), bytes=item.get("size"),
                            repo_revision=info.get("sha"), repo_created=info.get("createdAt"))
        return dict(available=False, reason="file not listed")
    except Exception as error:  # noqa: BLE001 - recorded, not hidden
        return dict(available=False, reason=type(error).__name__)


def kaggle_storage_checksum(archive_path: Path) -> dict:
    """MD5 that Kaggle's storage back end (Google Cloud Storage) reports for the archive.

    A one-byte range request returns the ``x-goog-hash`` headers of the whole
    stored object.  This is a checksum published by the host that serves the
    Kaggle release, for the zip archive (not for the CSV inside it, and not by
    the original EMSCAD authors).
    """
    try:
        _, headers = http_get(f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}",
                              headers={"Range": "bytes=0-0"}, with_headers=True)
        hashes = dict(part.strip().split("=", 1) for value in (headers.get_all("x-goog-hash") or [])
                      for part in value.split(","))
        if "md5" not in hashes:
            return dict(available=False, reason="no x-goog-hash md5 header")
        published = base64.b64decode(hashes["md5"]).hex()
        digest = hashlib.md5(archive_path.read_bytes()).hexdigest()  # noqa: S324 - integrity check only
        generation = headers.get("x-goog-generation")
        stored = (datetime.datetime.fromtimestamp(int(generation) / 1e6, datetime.timezone.utc)
                  .isoformat(timespec="seconds") if generation else None)
        return dict(available=True, object="archive.zip (Google Cloud Storage object behind the Kaggle download)",
                    published_md5=published, downloaded_archive_md5=digest, match=published == digest,
                    published_crc32c_base64=hashes.get("crc32c"),
                    stored_object_bytes=headers.get("x-goog-stored-content-length"),
                    object_generation=generation, object_generation_utc=stored,
                    object_last_modified=headers.get("last-modified"))
    except Exception as error:  # noqa: BLE001
        return dict(available=False, reason=type(error).__name__)


def kaggle_metadata() -> dict:
    """Stable fields of Kaggle's public metadata (Kaggle publishes no checksum)."""
    try:
        view = json.loads(http_get(f"https://www.kaggle.com/api/v1/datasets/view/{KAGGLE_REF}"))
        files = json.loads(http_get(f"https://www.kaggle.com/api/v1/datasets/list/{KAGGLE_REF}"))
        return dict(
            available=True, ref=view.get("ref"), title=view.get("title"), owner=view.get("ownerName"),
            license=view.get("licenseName"), total_bytes=view.get("totalBytes"),
            current_version=view.get("currentVersionNumber"), last_updated=view.get("lastUpdated"),
            versions=[dict(version=v.get("versionNumber"), created=v.get("creationDate"),
                           notes=v.get("versionNotes")) for v in view.get("versions", [])],
            files=[dict(name=f.get("name"), total_bytes=f.get("totalBytes"), created=f.get("creationDate"))
                   for f in files.get("datasetFiles", [])],
            checksum_field_in_metadata=False,
        )
    except Exception as error:  # noqa: BLE001
        return dict(available=False, reason=type(error).__name__)


def probe_original() -> dict:
    """One verified-TLS request to the original publisher's page."""
    try:
        body = http_get(ORIGINAL_SOURCE_URL)
        return dict(url=ORIGINAL_SOURCE_URL, reachable=True, bytes=len(body),
                    note="Page reachable; inspect it by hand for a downloadable file or checksum.")
    except urllib.error.URLError as error:
        reason = error.reason
        kind = "tls_certificate_error" if isinstance(reason, ssl.SSLError) else type(reason).__name__
        return dict(url=ORIGINAL_SOURCE_URL, reachable=False, failure=kind)
    except Exception as error:  # noqa: BLE001
        return dict(url=ORIGINAL_SOURCE_URL, reachable=False, failure=type(error).__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="re-download every copy")
    parser.add_argument("--offline", action="store_true", help="verify the local file only")
    args = parser.parse_args()

    if args.offline:
        info = C.verify_dataset_file()
        info.update(C.verify_dataset_frame(pd.read_csv(C.DATA_FILE)))
        print("[ok] local dataset verified (offline):", info)
        return 0

    # ---- primary copy: must match the pinned release exactly
    primary = SOURCES[0]
    primary_path = fetch(primary, args.force)
    file_info = C.verify_dataset_file(primary_path)
    frame_info = C.verify_dataset_frame(pd.read_csv(primary_path))
    print("[ok] primary copy verified:", file_info, frame_info)

    # ---- further copies
    records = []
    for source in SOURCES:
        record = {k: source[k] for k in ("id", "role", "host", "repo", "url", "separate_upload", "independence")}
        try:
            path = fetch(source, args.force and source["role"] != "primary")
            csv_path, extra = csv_path_of(source, path)
            record.update(extra)
            record["bytes"] = csv_path.stat().st_size
            record["sha256"] = C.sha256_file(csv_path)
            record["byte_identical_to_primary"] = record["sha256"] == file_info["sha256"]
            if not record["byte_identical_to_primary"]:
                record["row_level_comparison"] = row_level_identical(primary_path, csv_path)
            record["status"] = "ok"
            if source["kind"] == "zip":
                record["host_published_archive_checksum"] = kaggle_storage_checksum(path)
        except Exception as error:  # noqa: BLE001 - a missing mirror is recorded, not fatal
            record["status"] = "fetch_failed"
            record["failure"] = type(error).__name__
            print(f"[warn] {source['id']}: {type(error).__name__}: {error}", file=sys.stderr)
        if source["host"] == "Hugging Face":
            record["host_published_sha256"] = hf_published_sha256(source["repo"])
        records.append(record)
        print(f"[copy] {record['id']}: {record.get('sha256')} identical={record.get('byte_identical_to_primary')}")

    ok = [r for r in records if r["status"] == "ok"]
    identical = [r for r in ok if r["byte_identical_to_primary"]]
    row_identical = [r for r in ok if not r["byte_identical_to_primary"]
                     and r.get("row_level_comparison", {}).get("identical")]
    different = [r for r in ok if not r["byte_identical_to_primary"]
                 and not r.get("row_level_comparison", {}).get("identical")]
    kaggle = next(r for r in records if r["id"] == "kaggle_shivamb_v1")
    kaggle_match = bool(kaggle.get("byte_identical_to_primary"))
    archive_check = kaggle.get("host_published_archive_checksum", {})
    hosts = sorted({r["host"] for r in identical + row_identical})
    summary = dict(
        copies_hashed=len(ok),
        copies_byte_identical=len(identical),
        copies_row_level_identical_only=[r["id"] for r in row_identical],
        copies_with_different_content=[r["id"] for r in different],
        copies_failed=[r["id"] for r in records if r["status"] != "ok"],
        hosts_with_a_matching_copy=hosts,
        copies_judged_separate_uploads=[r["id"] for r in identical + row_identical if r["separate_upload"]],
        note_on_independence=(
            "Every copy descends from the same Kaggle upload. 'Separate upload' means that a different "
            "person downloaded the Kaggle file and re-published it on their own (a separate custody chain); "
            "copies that look like re-uploads of hf_victor are not counted. Agreement across separate "
            "uploads shows that the Kaggle file has not changed since 2020 and was not altered in transit; "
            "it says nothing about fidelity to the original EMSCAD file."),
        matches_kaggle_release_download=kaggle_match,
        kaggle_archive_md5_matches_md5_published_by_kaggle_storage=archive_check.get("match"),
        checksum_published_by_original_source_obtained=False,
        checksum_of_csv_in_kaggle_public_metadata=False,
        original_aegean_file_obtained=False,
        verified_against_original_emscad_file=False,
        statement=(
            f"The CSV (sha256 {file_info['sha256']}) is byte-identical to the file inside the archive that "
            "Kaggle serves for shivamb/real-or-fake-fake-jobposting-prediction (version 1, 2020-02-29) and to "
            f"{len(identical) - 2} further hashed copies (hosts: {', '.join(h for h in hosts if h != 'Kaggle')}); "
            f"{len(row_identical)} more copy/copies ({', '.join(r['id'] for r in row_identical) or 'none'}) "
            "differ only in line endings (LF instead of CRLF) and match cell by cell. The only checksums published by a host are (a) the MD5 that Kaggle's storage back end "
            "reports for the zip archive, which the downloaded archive matches, and (b) the sha256 that "
            "Hugging Face reports for each mirrored file. Kaggle's dataset metadata carries no checksum of "
            "the CSV (only its byte size, which matches). No checksum published by the original source "
            "(University of the Aegean) could be obtained, and the original file could not be downloaded, "
            "so the Kaggle release was NOT compared with the original EMSCAD file. The checksum is therefore "
            "'identical to the Kaggle release as served today, and consistent across "
            f"{len(identical) + len(row_identical)} copies on {len(hosts)} hosts "
            f"({sum(r['separate_upload'] for r in identical + row_identical)} of them separate uploads)', "
            "NOT 'verified against the original'."
        ) if kaggle_match else (
            "The Kaggle release could not be compared in this run; the checksum is only consistent across "
            f"the {len(identical) + len(row_identical)} copies listed as identical, NOT verified against "
            "the Kaggle release or the original."
        ),
    )

    C.write_json(C.RESULTS_DIR / "data_provenance.json", dict(
        dataset="EMSCAD, Kaggle release 'Real / Fake Job Posting Prediction' (fake_job_postings.csv)",
        pinned=dict(sha256=C.EXPECTED_SHA256, bytes=C.EXPECTED_BYTES, rows=C.EXPECTED_SHAPE[0],
                    columns=C.EXPECTED_SHAPE[1], fraudulent=C.EXPECTED_FRAUD,
                    column_names=C.EXPECTED_COLUMNS),
        verified_local_file=dict(path="data/fake_job_postings.csv", **file_info, **frame_info),
        copies=records,
        relation_to_original=(
            "The pinned file is the Kaggle release (uploaded by a third party, Shivam Bansal, on 2020-02-29, "
            "licence CC0 as declared on Kaggle), not the file distributed by the EMSCAD authors (Laboratory "
            "of Information and Communication Systems Security, University of the Aegean). What links the "
            "two here is only the description: 17,880 postings, 866 fraudulent, the same field names. "
            "Whether the Kaggle uploader changed the content (for example markup removal or dropped "
            "columns) could not be checked, because the original file was not obtainable from this session."),
        kaggle_metadata=kaggle_metadata(),
        original_source_probe=probe_original(),
        not_obtained_manual_attempts_2026_12_17=NOT_OBTAINED,
        summary=summary,
    ))
    print("[ok] wrote results/data_provenance.json")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
