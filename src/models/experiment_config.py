"""Canonical configuration for the Colab Transformer comparison experiment."""

from __future__ import annotations


CANONICAL_TRANSFORMERS_VERSION = "5.16.1"
CANONICAL_PYTORCH_VERSION = "2.11.0+cu128"
CANONICAL_CUDA_VERSION = "12.8"
CANONICAL_PYTHON_VERSION = (3, 13)
CANONICAL_GPU_NAME = "Tesla T4"

WARMUP_STEPS = 0.1
WARMUP_SEMANTICS = "10% of total training steps"

EXPERIMENT_DEPENDENCY_PINS = {
    "transformers": CANONICAL_TRANSFORMERS_VERSION,
    "tokenizers": "0.23.1",
    "accelerate": "1.14.0",
    "huggingface-hub": "1.29.0",
    "safetensors": "0.8.0",
    "numpy": "2.1.3",
    "pandas": "2.2.3",
    "scipy": "1.16.3",
    "scikit-learn": "1.6.1",
    "sentencepiece": "0.2.2",
    "protobuf": "5.29.6",
}

MODEL_SPECS = {
    "BERT": {
        "model_id": "bert-base-uncased",
        "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
    },
    "ALBERT": {
        "model_id": "albert-base-v2",
        "revision": "8e2f239c5f8a2c0f253781ca60135db913e5c80c",
    },
    "RoBERTa": {
        "model_id": "roberta-base",
        "revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    },
}

MODEL_REGISTRY = {
    label: spec["model_id"] for label, spec in MODEL_SPECS.items()
}
MODEL_REVISIONS = {
    label: spec["revision"] for label, spec in MODEL_SPECS.items()
}
