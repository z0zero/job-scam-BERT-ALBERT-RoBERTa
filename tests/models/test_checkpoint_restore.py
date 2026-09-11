import tempfile
import unittest
from pathlib import Path

import torch
from transformers import (
    AlbertConfig,
    AlbertForSequenceClassification,
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    RobertaConfig,
    RobertaForSequenceClassification,
)

from src.models.checkpoint_restore import restore_model_from_checkpoint


class CheckpointRestoreTests(unittest.TestCase):
    def test_restore_matches_canonical_loader_for_legacy_layer_norm_checkpoint(self):
        config = BertConfig(
            vocab_size=31,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=2,
        )
        checkpoint_model = BertForSequenceClassification(config)

        with torch.no_grad():
            for parameter in checkpoint_model.parameters():
                parameter.fill_(0.25)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir) / "checkpoint-1"
            checkpoint_dir.mkdir()
            checkpoint_model.config.save_pretrained(checkpoint_dir)

            legacy_state_dict = {
                key.replace(".LayerNorm.weight", ".LayerNorm.gamma").replace(
                    ".LayerNorm.bias", ".LayerNorm.beta"
                ): value.clone()
                for key, value in checkpoint_model.state_dict().items()
            }
            torch.save(legacy_state_dict, checkpoint_dir / "pytorch_model.bin")

            expected_model, loading_info = BertForSequenceClassification.from_pretrained(
                str(checkpoint_dir),
                output_loading_info=True,
            )
            current_model = BertForSequenceClassification(config)
            with torch.no_grad():
                for parameter in current_model.parameters():
                    parameter.fill_(0.75)

            self.assertFalse(loading_info["missing_keys"])
            self.assertFalse(loading_info["unexpected_keys"])
            self.assertFalse(loading_info["mismatched_keys"])
            self.assertIn("classifier.weight", expected_model.state_dict())
            self.assertIn("classifier.bias", expected_model.state_dict())

            raw_model = BertForSequenceClassification(config)
            with torch.no_grad():
                for parameter in raw_model.parameters():
                    parameter.fill_(0.75)
            raw_load_result = raw_model.load_state_dict(
                legacy_state_dict,
                strict=False,
            )
            self.assertTrue(raw_load_result.missing_keys)
            self.assertTrue(raw_load_result.unexpected_keys)
            self.assertFalse(
                torch.equal(
                    raw_model.state_dict()["bert.embeddings.LayerNorm.weight"],
                    expected_model.state_dict()["bert.embeddings.LayerNorm.weight"],
                )
            )

            restore_model_from_checkpoint(current_model, checkpoint_dir)

            self.assertEqual(
                set(current_model.state_dict()),
                set(expected_model.state_dict()),
            )
            self.assertTrue(
                all(
                    torch.equal(current_model.state_dict()[key], expected_model.state_dict()[key])
                    for key in expected_model.state_dict()
                )
            )
            layer_norm_keys = [
                key for key in expected_model.state_dict() if ".LayerNorm." in key
            ]
            self.assertTrue(layer_norm_keys)
            self.assertTrue(
                all(
                    torch.equal(current_model.state_dict()[key], expected_model.state_dict()[key])
                    for key in layer_norm_keys
                )
            )

    def test_restore_supports_albert_and_roberta_legacy_checkpoints(self):
        model_specs = [
            (
                AlbertForSequenceClassification,
                AlbertConfig(
                    vocab_size=31,
                    embedding_size=16,
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=32,
                    num_labels=2,
                ),
            ),
            (
                RobertaForSequenceClassification,
                RobertaConfig(
                    vocab_size=31,
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=32,
                    num_labels=2,
                ),
            ),
        ]

        for model_class, config in model_specs:
            with self.subTest(model=model_class.__name__):
                checkpoint_model = model_class(config)
                with torch.no_grad():
                    for parameter in checkpoint_model.parameters():
                        parameter.fill_(0.25)

                with tempfile.TemporaryDirectory() as temp_dir:
                    checkpoint_dir = Path(temp_dir) / "checkpoint-1"
                    checkpoint_dir.mkdir()
                    checkpoint_model.config.save_pretrained(checkpoint_dir)
                    legacy_state_dict = {
                        key.replace(".LayerNorm.weight", ".LayerNorm.gamma").replace(
                            ".LayerNorm.bias", ".LayerNorm.beta"
                        ): value.clone()
                        for key, value in checkpoint_model.state_dict().items()
                    }
                    torch.save(legacy_state_dict, checkpoint_dir / "pytorch_model.bin")

                    expected_model, loading_info = model_class.from_pretrained(
                        str(checkpoint_dir),
                        output_loading_info=True,
                    )
                    current_model = model_class(config)
                    with torch.no_grad():
                        for parameter in current_model.parameters():
                            parameter.fill_(0.75)

                    self.assertFalse(loading_info["missing_keys"])
                    self.assertFalse(loading_info["unexpected_keys"])
                    self.assertFalse(loading_info["mismatched_keys"])

                    restore_model_from_checkpoint(current_model, checkpoint_dir)

                    self.assertEqual(
                        set(current_model.state_dict()),
                        set(expected_model.state_dict()),
                    )
                    self.assertTrue(
                        all(
                            torch.equal(
                                current_model.state_dict()[key],
                                expected_model.state_dict()[key],
                            )
                            for key in expected_model.state_dict()
                        )
                    )

    def test_missing_classification_head_is_reported_as_initialization_not_restore_failure(self):
        config = BertConfig(
            vocab_size=31,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=2,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            base_model_dir = Path(temp_dir) / "base-model"
            BertModel(config).save_pretrained(base_model_dir)

            _, loading_info = BertForSequenceClassification.from_pretrained(
                str(base_model_dir),
                output_loading_info=True,
            )

            self.assertIn("classifier.weight", loading_info["missing_keys"])
            self.assertIn("classifier.bias", loading_info["missing_keys"])
            self.assertNotIn(
                "bert.embeddings.LayerNorm.weight",
                loading_info["missing_keys"],
            )


if __name__ == "__main__":
    unittest.main()
