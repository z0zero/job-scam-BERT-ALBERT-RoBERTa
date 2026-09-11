"""Validate required sections and code markers in research_pipeline.ipynb.

This script intentionally does not execute notebook cells. It checks that the
paper-oriented comparative study workflow is present after refactoring.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


NOTEBOOK_PATH = Path("research_pipeline.ipynb")

REQUIRED_MARKERS = [
    "EXPERIMENT_SEEDS",
    "MODEL_REGISTRY",
    "BASELINE_REGISTRY",
    "RUN_MODE",
    "BASELINES_TO_RUN",
    "TRANSFORMERS_TO_RUN",
    "FORCE_RETRAIN",
    "EVALUATE_TRAIN_EACH_EPOCH",
    "bootstrap_colab_environment",
    "requirements-colab.txt",
    "CANONICAL_TRANSFORMERS_VERSION",
    "CANONICAL_PYTORCH_VERSION",
    "CANONICAL_CUDA_VERSION",
    "CANONICAL_GPU_NAME",
    "EXPERIMENT_DEPENDENCY_PINS",
    "MODEL_REVISIONS",
    "WARMUP_STEPS",
    "WARMUP_SEMANTICS",
    "get_environment_info",
    "verify_experiment_environment",
    "transformer_run_matches_current_environment",
    "nvidia_driver_version",
    "write_json",
    "load_emscad_dataset",
    "prepare_text_columns",
    "clean_text",
    "create_stratified_split",
    "get_all_model_labels",
    "model_group_for",
    "is_transformer_model",
    "JobPostingDataset",
    "compute_binary_metrics",
    "build_threshold_candidates",
    "find_best_threshold",
    "EarlyStoppingCallback",
    "early_stopping_patience",
    "score_threshold_quantiles",
    "latency_sample_size",
    "latency_repeats",
    "compute_directory_size_mb",
    "summarize_latency_seconds",
    "WeightedTrainer",
    "restore_model_from_checkpoint",
    "train_and_evaluate",
    "build_baseline_pipeline",
    "score_baseline_model",
    "train_and_evaluate_baseline",
    "train_and_evaluate_any_model",
    "TFIDF_LogReg",
    "TFIDF_LinearSVM",
    "save_run_artifacts",
    "fraud_score",
    "score_type",
    "aggregate_completed_runs",
    "paired_bootstrap_test",
    "plot_roc_pr_curves",
    "plot_learning_curves",
    "build_error_analysis",
    "build_error_summary_by_model",
    "error_summary_by_model.csv",
    "build_subgroup_metrics",
    "build_deployment_readiness_table",
    "deployment_readiness.csv",
    "thresholds_by_model.csv",
    "export_best_model",
]

REQUIRED_HEADINGS = [
    "## 1. Setup and Configuration",
    "## 2. Environment and Reproducibility Log",
    "## 3. Data Loading and Provenance",
    "## 4. EDA and Data Profile Export",
    "## 5. Text Preprocessing",
    "## 6. Repeated Stratified Split Generation",
    "## 7. Dataset Class",
    "## 8. Metrics Helpers",
    "## 9. Weighted Trainer and Training Runner",
    "## 10. Execute Resumable Experiments",
    "## 11. Aggregate Evaluation",
    "## 12. Statistical Testing",
    "## 13. Learning Curve Visualization",
    "## 14. ROC and PR Curve Visualization",
    "## 15. Error Analysis and Subgroup Analysis",
    "## 16. Paper Tables and Figures",
    "## 17. Export Best Model",
    "## 18. Colab Drive Backup",
]


def load_notebook(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Notebook not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    notebook = load_notebook(NOTEBOOK_PATH)
    cells = notebook.get("cells", [])
    source = "\n".join("".join(cell.get("source", [])) for cell in cells)
    code_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in cells
        if cell.get("cell_type") == "code"
    )

    missing_markers = [marker for marker in REQUIRED_MARKERS if marker not in source]
    missing_headings = [heading for heading in REQUIRED_HEADINGS if heading not in source]

    active_api_errors = []
    if "warmup_ratio" in code_source:
        active_api_errors.append("warmup_ratio remains in active notebook code")

    if missing_markers or missing_headings or active_api_errors:
        if missing_markers:
            print("Missing required code markers:")
            for marker in missing_markers:
                print(f"- {marker}")
        if missing_headings:
            print("Missing required headings:")
            for heading in missing_headings:
                print(f"- {heading}")
        if active_api_errors:
            print("Invalid active API usage:")
            for error in active_api_errors:
                print(f"- {error}")
        return 1

    print(f"Notebook validation passed: {NOTEBOOK_PATH} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
