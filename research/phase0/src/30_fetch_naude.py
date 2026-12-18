"""R5 step 30 - fetch the public fraud-type labels of Naude, Adebayo & Nanda (2023).

Source: Naude, M., Adebayo, K. J. & Nanda, R. (2023). "A machine learning
approach to detecting fraudulent job types". AI & Society.
https://doi.org/10.1007/s00146-022-01469-0 (CC BY article).
Code and data: https://github.com/fjtrepo/fraudulentjobtypes, pinned at
commit 566f4c3d7f07beb0b59507c9792f96fe86c3aca4.

The repository has NO licence file.  Its CSV is therefore cloned into
``data/naude/`` (git-ignored) and is never copied into ``results/``; only
checksums, the commit and aggregate counts are written to
``results/naude_provenance.json``.

    python src/30_fetch_naude.py              # clone if missing, verify
    python src/30_fetch_naude.py --force      # delete data/naude and clone again
    python src/30_fetch_naude.py --offline    # never touch the network; verify the local copy

The script exits with a non-zero status if the commit or the CSV checksum
does not match the pinned values.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

import pandas as pd  # noqa: E402

REPO_URL = "https://github.com/fjtrepo/fraudulentjobtypes.git"
PINNED_COMMIT = "566f4c3d7f07beb0b59507c9792f96fe86c3aca4"
CSV_NAME = "emscad_types_anon_upsampled_1.csv"
CSV_SHA256 = "d63a0a3a821819943ce455249c7fe300a62ff39608468532dce59a0db3b8cf04"
CSV_BYTES = 7_362_269
NAUDE_DIR = C.DATA_DIR / "naude"
CSV_PATH = NAUDE_DIR / CSV_NAME
ARTICLE_DOI = "10.1007/s00146-022-01469-0"
LICENCE_NAMES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "LICENCE.md", "COPYING")


def git(*args, cwd=None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=300)
    return out.stdout.strip()


def verify_csv(path: Path = CSV_PATH) -> dict:
    """Check size and sha256 of the released CSV; raise on any mismatch."""
    if not path.exists():
        raise C.DataIntegrityError(f"{path} is missing; run `python src/30_fetch_naude.py`")
    size = path.stat().st_size
    digest = C.sha256_file(path)
    if size != CSV_BYTES or digest != CSV_SHA256:
        raise C.DataIntegrityError(f"{path}: size {size} sha256 {digest} != pinned {CSV_BYTES} / {CSV_SHA256}")
    return {"bytes": size, "sha256": digest}


def load_naude() -> pd.DataFrame:
    """Load the verified Naude CSV (checksum checked on every call)."""
    verify_csv(CSV_PATH)
    return pd.read_csv(CSV_PATH)


def clone() -> None:
    if NAUDE_DIR.exists():
        shutil.rmtree(NAUDE_DIR)
    NAUDE_DIR.parent.mkdir(parents=True, exist_ok=True)
    git("clone", "--quiet", REPO_URL, str(NAUDE_DIR))
    git("checkout", "--quiet", PINNED_COMMIT, cwd=NAUDE_DIR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    if args.force and not args.offline:
        clone()
    elif not (NAUDE_DIR / ".git").exists():
        if args.offline:
            raise SystemExit(f"{NAUDE_DIR} missing and --offline given")
        clone()
    head = git("rev-parse", "HEAD", cwd=NAUDE_DIR)
    if head != PINNED_COMMIT:
        if args.offline:
            raise SystemExit(f"local clone is at {head}, not the pinned {PINNED_COMMIT}")
        git("fetch", "--quiet", "origin", cwd=NAUDE_DIR)
        git("checkout", "--quiet", PINNED_COMMIT, cwd=NAUDE_DIR)
        head = git("rev-parse", "HEAD", cwd=NAUDE_DIR)
    if head != PINNED_COMMIT:
        raise SystemExit(f"could not check out {PINNED_COMMIT}")
    csv_check = verify_csv()

    tracked = sorted(git("ls-files", cwd=NAUDE_DIR).splitlines())
    files = {}
    for name in tracked:
        added = git("log", "--diff-filter=A", "--format=%H %ad", "--date=short", "--", name, cwd=NAUDE_DIR)
        files[name] = {"bytes": (NAUDE_DIR / name).stat().st_size, "sha256": C.sha256_file(NAUDE_DIR / name),
                       "added_in_commit": added.splitlines()[-1] if added else None}
    frame = load_naude()
    log = git("log", "--format=%H %ad %s", "--date=short", cwd=NAUDE_DIR).splitlines()
    payload = {
        "source": {
            "article": "Naude, Adebayo & Nanda (2023), AI & Society",
            "doi": ARTICLE_DOI,
            "repository": REPO_URL,
            "pinned_commit": PINNED_COMMIT,
            "history_at_pinned_commit": log,
        },
        "files_at_pinned_commit": files,
        "licence_file_present": any(name in tracked for name in LICENCE_NAMES),
        "redistribution_policy": ("no licence file: the CSV stays in data/naude/ (git-ignored); "
                                  "results/ holds code, checksums and aggregate statistics only"),
        "csv": {
            "name": CSV_NAME,
            **csv_check,
            "rows": int(frame.shape[0]),
            "columns": list(frame.columns),
            "type_counts": {str(k): int(v) for k, v in frame["type"].value_counts().sort_index().items()},
            "fraudulent_by_type": {str(k): int(v) for k, v in frame.groupby("type")["fraudulent"].sum().items()},
            "has_job_id_column": "job_id" in frame.columns,
            "has_location_column": "location" in frame.columns,
        },
    }
    C.write_json(C.RESULTS_DIR / "naude_provenance.json", payload)
    print(f"Naude CSV verified: {csv_check['sha256']} ({csv_check['bytes']} bytes), commit {head}")
    print("type counts:", payload["csv"]["type_counts"], "licence file:", payload["licence_file_present"])


if __name__ == "__main__":
    main()
