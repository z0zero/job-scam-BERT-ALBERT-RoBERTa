import argparse
import csv
import json
import os
import platform
import re
import statistics
import textwrap
import time
from pathlib import Path
from typing import Callable, TypeVar


T = TypeVar("T")

SAMPLE_HEADER = re.compile(
    r"Test\s+(?P<number>\d+).*?Expected Result:\s*"
    r"(?P<label>Legitimate Job|Potential Scam)\s*\r?\n"
    r"\s*-{20,}\s*\r?\n",
    flags=re.IGNORECASE,
)


def parse_test_samples(source: str) -> list[dict[str, str]]:
    matches = list(SAMPLE_HEADER.finditer(source))
    samples = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else None
        body = textwrap.dedent(source[match.end():end]).strip()
        body = re.sub(r"\r?\n\s*-{20,}\s*$", "", body).strip()
        label = match.group("label")
        normalized_label = (
            "Legitimate Job"
            if label.lower() == "legitimate job"
            else "Potential Scam"
        )
        samples.append(
            {
                "name": f"test_{match.group('number')}",
                "expected_label": normalized_label,
                "text": body,
            }
        )
    return samples


def summarize_timings(durations_seconds: list[float]) -> dict[str, float]:
    if not durations_seconds:
        raise ValueError("At least one timing measurement is required.")

    values_ms = [value * 1000.0 for value in durations_seconds]
    p95_ms = (
        statistics.quantiles(values_ms, n=100, method="inclusive")[94]
        if len(values_ms) > 1
        else values_ms[0]
    )
    return {
        "count": len(values_ms),
        "mean_ms": statistics.mean(values_ms),
        "median_ms": statistics.median(values_ms),
        "stdev_ms": statistics.stdev(values_ms)
        if len(values_ms) > 1
        else 0.0,
        "p95_ms": p95_ms,
        "min_ms": min(values_ms),
        "max_ms": max(values_ms),
    }


def measure_stage(
    operation: Callable[[], T],
    warmups: int,
    repeats: int,
) -> tuple[list[float], list[T]]:
    if warmups < 0:
        raise ValueError("warmups must be zero or greater")
    if repeats < 1:
        raise ValueError("repeats must be at least one")

    for _ in range(warmups):
        operation()

    durations = []
    outputs = []
    for _ in range(repeats):
        started_at = time.perf_counter()
        outputs.append(operation())
        durations.append(round(time.perf_counter() - started_at, 12))
    return durations, outputs


def _rss_mb(process) -> float:
    return process.memory_info().rss / (1024 * 1024)


def _peak_working_set_mb(process) -> float | None:
    peak_bytes = getattr(process.memory_info(), "peak_wset", None)
    return peak_bytes / (1024 * 1024) if peak_bytes is not None else None


def run_benchmark(
    sample_path: Path,
    output_dir: Path,
    warmups: int,
    repeats: int,
) -> dict:
    import psutil
    import torch
    import transformers

    from src.models.classifier import ScamClassifier
    from src.models.heuristics import check_red_flags
    from src.models.preprocessor import clean_text

    samples = parse_test_samples(sample_path.read_text(encoding="utf-8"))
    if not samples:
        raise ValueError(f"No benchmark samples found in {sample_path}")

    process = psutil.Process()
    baseline_rss_mb = _rss_mb(process)
    classifier = ScamClassifier()
    model_load_started = time.perf_counter()
    classifier.load_model()
    model_load_seconds = time.perf_counter() - model_load_started
    after_load_rss_mb = _rss_mb(process)

    rows = []
    combined_durations = {
        "model_inference": [],
        "local_analysis_pipeline": [],
    }

    for sample in samples:
        cleaned_text = clean_text(sample["text"])

        model_durations, model_outputs = measure_stage(
            lambda: classifier.classify_text(cleaned_text),
            warmups=warmups,
            repeats=repeats,
        )

        def local_pipeline():
            normalized_text = clean_text(sample["text"])
            label, confidence = classifier.classify_text(normalized_text)
            red_flags = check_red_flags(sample["text"])
            return {
                "label": label,
                "confidence": confidence,
                "red_flags": red_flags,
            }

        pipeline_durations, pipeline_outputs = measure_stage(
            local_pipeline,
            warmups=warmups,
            repeats=repeats,
        )

        model_label, model_confidence = model_outputs[-1]
        pipeline_output = pipeline_outputs[-1]
        stage_outputs = {
            "model_inference": {
                "label": model_label,
                "confidence": model_confidence,
                "red_flag_count": None,
                "durations": model_durations,
            },
            "local_analysis_pipeline": {
                "label": pipeline_output["label"],
                "confidence": pipeline_output["confidence"],
                "red_flag_count": len(pipeline_output["red_flags"]),
                "durations": pipeline_durations,
            },
        }

        for stage, stage_output in stage_outputs.items():
            combined_durations[stage].extend(stage_output["durations"])
            rows.append(
                {
                    "sample": sample["name"],
                    "stage": stage,
                    "word_count": len(sample["text"].split()),
                    "expected_label": sample["expected_label"],
                    "observed_label": stage_output["label"],
                    "confidence": stage_output["confidence"],
                    "red_flag_count": stage_output["red_flag_count"],
                    **summarize_timings(stage_output["durations"]),
                }
            )

    aggregate = {
        stage: summarize_timings(durations)
        for stage, durations in combined_durations.items()
    }
    after_benchmark_rss_mb = _rss_mb(process)

    report = {
        "methodology": {
            "sample_source": str(sample_path.resolve()),
            "sample_count": len(samples),
            "warmups_per_sample_per_stage": warmups,
            "measured_repeats_per_sample_per_stage": repeats,
            "stages": {
                "model_inference": "tokenization and model classification",
                "local_analysis_pipeline": (
                    "clean_text, tokenization, model classification, and "
                    "red-flag heuristics"
                ),
            },
            "excluded": [
                "Streamlit rendering",
                "network transfer",
                "Supabase authentication",
                "history persistence",
                "OCR",
            ],
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor()
            or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
            "logical_cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "device": str(classifier.device),
        },
        "model": {
            "name": classifier.meta.get("model_name"),
            "hf_model_id": classifier.meta.get("hf_model_id"),
            "selected_seed": classifier.meta.get("selected_seed"),
            "selected_threshold": classifier.meta.get("selected_threshold"),
            "model_load_seconds": model_load_seconds,
        },
        "memory": {
            "baseline_rss_mb": baseline_rss_mb,
            "after_model_load_rss_mb": after_load_rss_mb,
            "after_benchmark_rss_mb": after_benchmark_rss_mb,
            "model_load_rss_increase_mb": after_load_rss_mb
            - baseline_rss_mb,
            "peak_working_set_mb": _peak_working_set_mb(process),
        },
        "aggregate_timings": aggregate,
        "sample_timings": rows,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "local_pipeline_benchmark.json"
    csv_path = output_dir / "local_pipeline_benchmark.csv"
    json_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return report


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Benchmark the local job-scam analysis pipeline."
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=repo_root / "test_data.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "artifacts" / "summary",
    )
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()

    report = run_benchmark(
        sample_path=args.samples,
        output_dir=args.output_dir,
        warmups=args.warmups,
        repeats=args.repeats,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
