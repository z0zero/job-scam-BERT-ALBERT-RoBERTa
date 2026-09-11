"""Checkpoint restoration through Transformers' canonical loading path.

This workaround is intentionally localized to the pinned Transformers 5.16.1
runtime and should be revisited if the Trainer restore implementation changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedModel


def restore_model_from_checkpoint(
    model: "PreTrainedModel",
    checkpoint_dir: str | Path,
) -> None:
    """Restore ``model`` from a Trainer checkpoint without raw-key conversion.

    Transformers' ``Trainer._load_best_model`` uses ``load_state_dict``
    directly.  Some checkpoints use legacy parameter names that the
    canonical ``from_pretrained`` loader converts first.  Loading a temporary
    model canonically and copying its complete state into the trained model
    keeps Trainer's existing model object and device/wrapper references while
    ensuring that every parameter comes from the selected checkpoint.
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_path}"
        )

    restored_model, loading_info = model.__class__.from_pretrained(
        str(checkpoint_path),
        config=model.config,
        output_loading_info=True,
    )
    loading_issues = {
        key: loading_info.get(key, [])
        for key in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
        if loading_info.get(key)
    }
    if loading_issues:
        raise RuntimeError(
            "Canonical checkpoint loading reported incompatibilities: "
            f"{loading_issues}"
        )

    current_state_dict = model.state_dict()
    restored_state_dict = restored_model.state_dict()
    if set(current_state_dict) != set(restored_state_dict):
        raise RuntimeError(
            "Canonical checkpoint state-dict keys do not match the trained "
            f"model: current_only={sorted(set(current_state_dict) - set(restored_state_dict))}, "
            f"checkpoint_only={sorted(set(restored_state_dict) - set(current_state_dict))}"
        )

    load_result = model.load_state_dict(restored_state_dict, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Restored checkpoint was not copied completely: "
            f"missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )
