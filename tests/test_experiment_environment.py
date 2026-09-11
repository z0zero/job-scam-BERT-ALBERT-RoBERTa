import ast
import json
import tempfile
import unittest
from pathlib import Path

from transformers import TrainingArguments

from src.models.experiment_config import (
    CANONICAL_CUDA_VERSION,
    CANONICAL_GPU_NAME,
    CANONICAL_PYTORCH_VERSION,
    CANONICAL_PYTHON_VERSION,
    CANONICAL_TRANSFORMERS_VERSION,
    EXPERIMENT_DEPENDENCY_PINS,
    MODEL_REGISTRY,
    MODEL_REVISIONS,
    WARMUP_SEMANTICS,
    WARMUP_STEPS,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPOSITORY_ROOT / "research_pipeline.ipynb"
COLAB_REQUIREMENTS_PATH = REPOSITORY_ROOT / "requirements-colab.txt"


def notebook_code_source() -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    )


class ExperimentEnvironmentTests(unittest.TestCase):
    def test_canonical_colab_lock_contains_only_approved_experiment_pins(self):
        pins = {}
        for raw_line in COLAB_REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            name, version = line.split("==", maxsplit=1)
            pins[name] = version

        self.assertEqual(pins, EXPERIMENT_DEPENDENCY_PINS)
        self.assertNotIn("torch", pins)

    def test_canonical_model_revisions_cover_all_transformer_loads(self):
        self.assertEqual(
            MODEL_REGISTRY,
            {
                "BERT": "bert-base-uncased",
                "ALBERT": "albert-base-v2",
                "RoBERTa": "roberta-base",
            },
        )
        self.assertEqual(
            MODEL_REVISIONS,
            {
                "BERT": "86b5e0934494bd15c9632b12f734a8a67f723594",
                "ALBERT": "8e2f239c5f8a2c0f253781ca60135db913e5c80c",
                "RoBERTa": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
            },
        )

        tree = ast.parse(notebook_code_source())
        loader_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "from_pretrained":
                continue
            if not isinstance(node.func.value, ast.Name):
                continue
            if node.func.value.id in {
                "AutoTokenizer",
                "AutoModelForSequenceClassification",
            }:
                loader_calls.append(node)

        self.assertEqual(len(loader_calls), 2)
        for call in loader_calls:
            revision_keywords = [
                keyword
                for keyword in call.keywords
                if keyword.arg == "revision"
            ]
            self.assertEqual(len(revision_keywords), 1)
            self.assertEqual(
                ast.unparse(revision_keywords[0].value),
                "hf_model_revision",
            )

    def test_warmup_configuration_preserves_ten_percent_semantics(self):
        self.assertEqual(WARMUP_STEPS, 0.1)
        self.assertEqual(WARMUP_SEMANTICS, "10% of total training steps")

        with tempfile.TemporaryDirectory() as temp_dir:
            arguments = TrainingArguments(
                output_dir=temp_dir,
                warmup_steps=WARMUP_STEPS,
            )
        self.assertEqual(arguments.get_warmup_steps(1000), 100)

        code_source = notebook_code_source()
        self.assertNotIn("warmup_ratio", code_source)
        self.assertIn('"warmup_steps": CONFIG["warmup_steps"]', code_source)

    def test_runtime_metadata_schema_and_runtime_requirements_are_declared(self):
        code_source = notebook_code_source()
        required_markers = [
            "verify_experiment_environment",
            "transformer_run_matches_current_environment",
            "python_version",
            "platform",
            "torch_version",
            "cuda_version",
            "gpu_name",
            "nvidia_driver_version",
            "transformers_version",
            "tokenizers_version",
            "accelerate_version",
            "huggingface_hub_version",
            "safetensors_version",
            "numpy_version",
            "pandas_version",
            "scipy_version",
            "scikit_learn_version",
            "sentencepiece_version",
            "protobuf_version",
            "hf_model_revision",
            "warmup_steps",
            "warmup_semantics",
        ]
        for marker in required_markers:
            self.assertIn(marker, code_source)

        self.assertIn(
            "if transformer_run_matches_current_environment(current_run_dir, model_label, seed):",
            code_source,
        )
        self.assertIn(
            "if model_label in MODEL_REGISTRY and not transformer_run_matches_current_environment(current_run_dir, model_label, seed):",
            code_source,
        )

        self.assertEqual(CANONICAL_TRANSFORMERS_VERSION, "5.16.1")
        self.assertEqual(CANONICAL_PYTORCH_VERSION, "2.11.0+cu128")
        self.assertEqual(CANONICAL_CUDA_VERSION, "12.8")
        self.assertEqual(CANONICAL_GPU_NAME, "Tesla T4")
        self.assertEqual(CANONICAL_PYTHON_VERSION, (3, 13))


if __name__ == "__main__":
    unittest.main()
