"""Task R3, step 29: compare every reviewer-computed claim with the reproduced probes.

Reads the probe outputs ``results/rp20_cues.json`` ... ``results/rp26_external.json``
and the claim registry ``src/rp_claims.py``; writes ``results/reviewer_probes.json``
and ``results/reviewer_probes.md`` (one row per claim).

Status rules
------------
* REPRODUCED: every claimed value is matched within tolerance (see
  ``rp_claims`` docstring: counts exact; other values within half a unit of the
  last printed digit, one unit for model-based values; explicit tolerances
  where the reviewer wrote "about").
* REPRODUCED-DIFFERENT: the definition could be recovered and the probe was run,
  but at least one value falls outside tolerance.
* SENSITIVE: the record does not fix the definition, and documented
  alternative readings (other reviewers' regex sets, other seed sets) give
  materially different values; the range is reported.  Also used when every
  value outside tolerance lies inside the range obtained by repeating a random
  choice the reviewer did not record (the CONTROL subsample of attack 3.1),
  or, for claims whose deterministic parts were shown to reproduce exactly
  and whose remaining values depend only on that unrecorded draw, when some
  values fall just outside the range of the five draws run here (the
  ``status_note`` says which).  An exact match under one
  reading does not remove this status when another documented reading of the
  same words differs; likewise a value that matches under draw 0 is SENSITIVE
  when the range over the other draws leaves the tolerance (rule added by the
  R4 replication; it moved RP39 from REPRODUCED to SENSITIVE).
* NOT-REPRODUCIBLE: inputs or scripts are lost, the number is a human judgement
  on a sample, or it is a web-state observation.

No git, no network, no model training beyond what the probe scripts already
stored.  Run: ``python src/29_reviewer_probes_report.py``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rp_common as R  # noqa: E402
from rp_claims import CLAIMS, EXCLUDED  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

RESULT_FILES = {"rp20": "rp20_cues.json", "rp21": "rp21_structure.json", "rp22": "rp22_purge.json",
                "rp23": "rp23_mitigation.json", "rp24": "rp24_interventions.json",
                "rp25": "rp25_conformal.json", "rp26": "rp26_external.json"}
STATUSES = ("REPRODUCED", "REPRODUCED-DIFFERENT", "SENSITIVE", "NOT-REPRODUCIBLE", "PENDING")


class Missing(Exception):
    pass


class Results(dict):
    def __missing__(self, key):
        raise Missing(key)


def load_results() -> Results:
    out = Results()
    for k, f in RESULT_FILES.items():
        p = RESULTS / f
        if p.exists():
            out[k] = json.loads(p.read_text())
    return out


def tolerance(item) -> float:
    if item["tol"] is not None:
        return float(item["tol"])
    if item["kind"] == "count":
        return 0.0
    unit = 10.0 ** (-(item["dec"] or 0))
    return unit if item["model"] else 0.5 * unit


def as_tuple(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v,)


def fmt(v, dec, extra=1):
    """Claimed values are printed at their own precision (extra=0); reproduced ones with one more digit."""
    if isinstance(v, (tuple, list)):
        return "-".join(fmt(x, dec, extra) for x in v) if len(v) == 2 else ", ".join(fmt(x, dec, extra) for x in v)
    if v is None:
        return "n/a"
    if isinstance(v, float) and float(v).is_integer() and (dec in (None, 0)) and extra == 0:
        return f"{int(v):,}"
    if isinstance(v, float) and dec is not None:
        d = dec + extra if dec < 4 else dec
        return f"{v:,.{d}f}" if abs(v) >= 1000 else f"{v:.{d}f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def evaluate_item(item, r):
    try:
        got = item["get"](r)
    except (Missing, KeyError) as e:   # KeyError: a probe part failed (e.g. a network fetch); R4 fix
        return dict(label=item["label"], claimed=item["claimed"], reproduced=None, pending=f"missing: {e}")
    claimed, gotv = as_tuple(item["claimed"]), as_tuple(got)
    tol = tolerance(item)
    gotv = tuple(float(x) if x is not None else None for x in gotv)
    match = len(claimed) == len(gotv) and all(g is not None and abs(g - c) <= tol + 1e-9 for c, g in zip(claimed, gotv))
    rep = got if isinstance(got, (int, float)) else list(gotv)
    if isinstance(rep, float) and float(rep).is_integer() and item["kind"] == "count":
        rep = int(rep)
    out = dict(label=item["label"], claimed=list(claimed) if len(claimed) > 1 else claimed[0], reproduced=rep,
               tolerance=tol, model_based=item["model"], match=bool(match), dec=item["dec"])
    if item.get("alt") is not None:
        try:
            lo, hi = item["alt"](r)
        except (Missing, KeyError) as e:
            out["pending"] = str(e)
            return out
        out["alt_range"] = [float(lo), float(hi)]
        out["match_alt"] = bool(len(claimed) == 1 and lo - tol - 1e-9 <= claimed[0] <= hi + tol + 1e-9)
    return out


def evaluate(claim, r):
    row = {k: claim.get(k) for k in ("id", "quote", "definition_stated", "definition_sufficient", "recovered")}
    row["source"] = claim["source"]
    if claim.get("note"):
        row["note"] = claim["note"]
    if "not_reproducible" in claim:
        row.update(status="NOT-REPRODUCIBLE", reason=claim["not_reproducible"], items=[])
        return row
    items = [evaluate_item(it, r) for it in claim.get("items", [])]
    row["items"] = items
    variants = []
    for name, get in claim.get("variants", []):
        try:
            variants.append(dict(reading=name, value=list(as_tuple(get(r)))))
        except (Missing, KeyError) as e:
            variants.append(dict(reading=name, value=None, pending=f"missing: {e}"))
    if variants:
        row["variants"] = variants
        row["variant_claimed"] = list(claim["variant_claimed"])
        row["variant_unit"] = claim["variant_unit"]
        row["variant_dec"] = claim.get("variant_dec", 0)
    if any("pending" in it for it in items) or any("pending" in v for v in variants):
        row["status"] = "PENDING"
        return row
    ok = all(it["match"] for it in items)
    if variants:
        vc = tuple(claim["variant_claimed"])
        vt = claim.get("variant_tol", (0,) * len(vc))
        exact = [v for v in variants if all(abs(a - b) <= t + 1e-9 for a, b, t in zip(v["value"], vc, vt))]
        lo = [min(v["value"][j] for v in variants) for j in range(len(vc))]
        hi = [max(v["value"][j] for v in variants) for j in range(len(vc))]
        row["variant_range"] = [lo, hi]
        row["variant_exact_match"] = [v["reading"] for v in exact]
        row["status"] = "SENSITIVE"
        if not ok:
            row["status_note"] = "fixed items also differ"
        return row
    # R4 fix (replication_report.md): a value that matches only under the primary reading / draw 0 is
    # not REPRODUCED when the documented alternatives (other draws of an unrecorded random choice)
    # fall outside tolerance; before this fix RP39 was called REPRODUCED on draw 0 alone.
    draw_spread = [it["label"] for it in items if it.get("alt_range") is not None and len(as_tuple(it["claimed"])) == 1
                   and not all(abs(v - as_tuple(it["claimed"])[0]) <= it["tolerance"] + 1e-9 for v in it["alt_range"])]
    if ok and draw_spread:
        row["status"] = "SENSITIVE"
        row["status_note"] = ("matches under the primary reading (draw 0), but the range over the documented "
                              f"alternatives (draws of an unrecorded random subsample) leaves the tolerance for: {draw_spread}")
    elif ok:
        row["status"] = "REPRODUCED"
    elif all(it["match"] or it.get("match_alt") for it in items):
        row["status"] = "SENSITIVE"
        row["status_note"] = ("values outside tolerance lie within the range over repeated draws of a random "
                              "choice the reviewer did not record")
    elif claim.get("draw_dependent") and all(it["match"] or "alt_range" in it for it in items):
        inside = [it["label"] for it in items if not it["match"] and it.get("match_alt")]
        outside = [it["label"] for it in items if not it["match"] and not it.get("match_alt")]
        row["status"] = "SENSITIVE"
        row["status_note"] = ("the deterministic parts reproduce exactly; the remaining values depend on a random "
                              "subsample the reviewer did not record. Inside the range of the five draws run here: "
                              f"{inside or 'none'}; just outside it: {outside or 'none'}")
    else:
        row["status"] = "REPRODUCED-DIFFERENT"
    return row


def claimed_str(row):
    parts = [f"{it['label']}: {fmt(it['claimed'], it.get('dec'), 0)}" for it in row.get("items", [])]
    if "variant_claimed" in row:
        parts.append(f"{row['variant_unit']}: (" + ", ".join(fmt(x, None, 0) for x in row["variant_claimed"]) + ")")
    return "; ".join(parts)


def reproduced_str(row):
    parts = []
    for it in row.get("items", []):
        if it.get("reproduced") is None:
            parts.append(f"{it['label']}: pending")
            continue
        mark = "" if it.get("match") else " (differs)"
        if it.get("alt_range") and not it.get("match"):
            mark += f" [range over draws {fmt(tuple(it['alt_range']), it.get('dec'))}]"
        parts.append(f"{it['label']}: {fmt(it['reproduced'], it.get('dec'))}{mark}")
    for v in row.get("variants", []):
        vd = row.get("variant_dec", 0)
        val = "(" + ", ".join(fmt(x, vd) for x in v["value"]) + ")" if v["value"] is not None else "pending"
        parts.append(f"{v['reading']}: {val}")
    return "; ".join(parts)


def md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def source_str(src):
    if src["candidate"] is None:
        return src["candidate_name"]
    return f"C{src['candidate']} {src['attack_type']} ({src['candidate_name']})"


def regex_section(r) -> list[str]:
    out = ["## Regex lists used (verbatim)", "",
           "Every regex a probe used is also stored in the probe's JSON output. Patterns are applied case-insensitively "
           "to the text built as stated (`join_lower`: five text fields joined with spaces and lower-cased; "
           "`join_lower_ws`: the same with whitespace collapsed; see `src/20_probe_cues.py`).", ""]
    if "rp20" in r:
        for name, s in r["rp20"]["regex_sets"].items():
            out += [f"### `{name}` ({md_escape(s.get('origin', ''))}; text: `{s.get('text_construction')}`)", "",
                    "| family | pattern | fraud | legit |", "| --- | --- | ---: | ---: |"]
            for fam, pat in s.get("patterns", {}).items():
                pp = s.get("per_pattern", {}).get(fam, {})
                out.append(f"| {md_escape(fam)} | `{md_escape(pat)}` | {pp.get('fraud', '')} | {pp.get('legit', '')} |")
            out.append("")
        cp = r["rp20"]["clusters_py"]
        out += ["### `clusters_py` (attack 6.1, cluster-level cue and fee negation)", "",
                f"* soft lexicon: `{md_escape(cp['soft_lexicon'])}`", f"* fee: `{md_escape(cp['fee_any'])}`",
                f"* negated fee: `{md_escape(cp['fee_negated'])}`"]
        for k in ("hard_lexicon", "hard_cues"):
            if k in cp:
                out.append(f"* {k}: `{md_escape(cp[k])}`")
        ag = r["rp20"]["aug_py_generic_regex"]
        out += ["", "### `aug_py` generic regex (attack 6.1)", "", f"* `{md_escape(ag['pattern'])}`", ""]
    if "rp26" in r:
        m = r["rp26"]["mafindo"]
        out += ["### Mafindo (attack 4.1, scripts a1-a3)", "", f"* job title regex: `{md_escape(m['title_regex'])}`",
                f"* strict title regex: `{md_escape(m['title_regex_strict'])}`", "",
                "| rate | field | pattern | count | % of 254 |", "| --- | --- | --- | ---: | ---: |"]
        for k, v in m["rates"].items():
            out.append(f"| {k} | {v.get('field')} | `{md_escape(v.get('pattern'))}` | {v.get('count')} | {v.get('pct'):.1f} |")
        d = r["rp26"]["djinni"]
        pats = {k: v for k, v in d.items() if k.endswith("_regex") or k == "patterns"}
        if pats:
            out += ["", "### Djinni sample (attack 0.1)", ""]
            for k, v in pats.items():
                for kk, vv in (v.items() if isinstance(v, dict) else [(k, v)]):
                    out.append(f"* {kk}: `{md_escape(vv)}`")
        out.append("")
    return out


def main() -> None:
    r = load_results()
    rows = [evaluate(c, r) for c in CLAIMS]
    counts = {s: sum(1 for x in rows if x["status"] == s) for s in STATUSES}
    payload = dict(
        task="R3: reproduction of numbers computed by the v1 reviewers",
        source_records="docs/research/job-scam-novelty/v2/data/v1-review-records.json",
        status_rules=__doc__.split("Status rules")[1].split("No git")[0].strip(),
        result_files={k: RESULT_FILES[k] for k in RESULT_FILES if k in r},
        missing_result_files=[RESULT_FILES[k] for k in RESULT_FILES if k not in r],
        counts=counts, claims=rows, excluded=EXCLUDED)
    R.write_result("reviewer_probes.json", payload)

    md = ["# Reviewer probe reproduction (task R3)", "",
          "This file checks every number that a v1 adversarial reviewer computed on EMSCAD or on other data. "
          "The source is `docs/research/job-scam-novelty/v2/data/v1-review-records.json`. Each number was "
          "recomputed by the scripts `src/20_probe_cues.py` to `src/26_probe_external.py`. The reviewers' own "
          "scratch files were used only to recover definitions, never as results. Numbers that the reviewers "
          "quoted from papers are not checked here; see the list of excluded items at the end.", "",
          "Vocabulary: a *lexical similarity cluster* is a single-linkage component of word 1-2 gram TF-IDF "
          "cosine >= t (the reviewers called these \"campaigns\"). The purge contrast measures *sensitivity to "
          "near-duplicate removal*. It does not measure memorisation, and no causal reading is implied.", "",
          f"Status counts: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v), "",
          "Tolerance: counts must match exactly. Other values must match within half a unit of the last printed "
          "digit, or one unit for values that come from a fitted model. Items where the reviewer wrote \"about\" "
          "have the explicit tolerance given in `src/rp_claims.py`.", "",
          "| id | source | claim (abridged) | definition in record sufficient? | claimed | reproduced | status |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for x in rows:
        quote = x["quote"] if len(x["quote"]) < 260 else x["quote"][:257] + "..."
        rep = x.get("reason") if x["status"] == "NOT-REPRODUCIBLE" else reproduced_str(x)
        md.append(f"| {x['id']} | {md_escape(source_str(x['source']))} | {md_escape(quote)} | "
                  f"{x.get('definition_sufficient')} | {md_escape(claimed_str(x))} | {md_escape(rep)} | **{x['status']}** |")
    md += ["", "## How each definition was recovered", "", "| id | definition stated in record | definition used here |",
           "| --- | --- | --- |"]
    for x in rows:
        md.append(f"| {x['id']} | {md_escape(x.get('definition_stated') or '')} | "
                  f"{md_escape(x.get('recovered') or x.get('reason') or '')} |")
    md += ["", "## Differences and sensitivities", ""]
    for x in rows:
        if x["status"] in ("REPRODUCED-DIFFERENT", "SENSITIVE", "PENDING"):
            md.append(f"* **{x['id']}** ({x['status']}): {md_escape(reproduced_str(x))}")
            for key in ("status_note", "note"):
                if x.get(key):
                    md.append(f"  * {md_escape(x[key])}")
            if x.get("variant_range"):
                vd = x.get("variant_dec", 0)
                rng_txt = ", ".join(f"{fmt(lo, vd, 0)} to {fmt(hi, vd, 0)}" for lo, hi in zip(*x["variant_range"]))
                md.append(f"  * per element, range over the documented readings: ({rng_txt}); claimed "
                          f"({', '.join(fmt(c, None, 0) for c in x['variant_claimed'])}); "
                          f"matched within tolerance under: {', '.join(x['variant_exact_match']) or 'none'}")
    md += [""] + regex_section(r)
    md += ["## Excluded from this check", ""]
    for e in EXCLUDED:
        md.append(f"* **{e['kind']}**: {e['examples']}")
    md += ["", "Regenerate with `python src/29_reviewer_probes_report.py` after steps 20-26."]
    path = RESULTS / "reviewer_probes.md"
    path.write_text("\n".join(md) + "\n")
    if path.stat().st_size > 400_000:
        raise RuntimeError(f"{path} exceeds 400 KB")
    R.log("status counts", counts)
    for x in rows:
        if x["status"] != "REPRODUCED":
            R.log(x["id"], x["status"], reproduced_str(x)[:200])


if __name__ == "__main__":
    main()
