"""Tests for TIPSv2 Text Encoder."""

import os

import numpy as np
import pytest
from absl.testing import parameterized
from keras import ops

from keras_hub.src.models.tipsv2.tipsv2_text_encoder import TIPSv2TextEncoder
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


class TIPSv2TextEncoderTest(TestCase):
    def setUp(self):
        self.hidden_dim = 32
        self.init_kwargs = {
            "vocabulary_size": 100,
            "embedding_dim": self.hidden_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": 2,
            "num_heads": 4,
            "intermediate_dim": 64,
            "max_sequence_length": 16,
        }
        self.input_data = {
            "token_ids": ops.ones((2, 6), dtype="int32"),
            "padding_mask": ops.ones((2, 6), dtype="int32"),
        }

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=TIPSv2TextEncoder,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, self.hidden_dim),
        )

    def test_output_values(self):
        encoder = TIPSv2TextEncoder(**self.init_kwargs)
        outputs = ops.convert_to_numpy(encoder(self.input_data))
        # Output shape: (batch, hidden_dim).
        self.assertEqual(outputs.shape, (2, self.hidden_dim))
        # All values should be finite.
        self.assertTrue(np.all(np.isfinite(outputs)))

    def test_masking_effect(self):
        """Shorter sequences should produce different embeddings."""
        encoder = TIPSv2TextEncoder(**self.init_kwargs)

        # Same tokens, different padding.
        input1 = {
            "token_ids": np.array([[1, 2, 3, 4, 0, 0]], dtype="int32"),
            "padding_mask": np.array([[1, 1, 1, 1, 0, 0]], dtype="int32"),
        }
        input2 = {
            "token_ids": np.array([[1, 2, 0, 0, 0, 0]], dtype="int32"),
            "padding_mask": np.array([[1, 1, 0, 0, 0, 0]], dtype="int32"),
        }
        out1 = ops.convert_to_numpy(encoder(input1))
        out2 = ops.convert_to_numpy(encoder(input2))
        # Different padding lengths should produce different embeddings.
        self.assertFalse(np.allclose(out1, out2, atol=1e-5))

    def test_single_token(self):
        """Single valid token should still produce finite output."""
        encoder = TIPSv2TextEncoder(**self.init_kwargs)
        inputs = {
            "token_ids": np.array([[1, 0, 0, 0, 0, 0]], dtype="int32"),
            "padding_mask": np.array([[1, 0, 0, 0, 0, 0]], dtype="int32"),
        }
        out = ops.convert_to_numpy(encoder(inputs))
        self.assertTrue(np.all(np.isfinite(out)))

    @parameterized.named_parameters(
        ("float32", "float32"),
        ("float16", "float16"),
    )
    def test_all_padding_row_is_finite(self, dtype):
        encoder = TIPSv2TextEncoder(**self.init_kwargs, dtype=dtype)
        token_ids = np.array([[1, 2, 3, 0, 0, 0], [0] * 6], dtype="int32")
        padding_mask = np.array([[1, 1, 1, 0, 0, 0], [0] * 6], dtype="int32")
        batched = ops.convert_to_numpy(
            encoder({"token_ids": token_ids, "padding_mask": padding_mask})
        )
        self.assertTrue(np.all(np.isfinite(batched)))

        # The padded row does not leak into the valid row.
        alone = ops.convert_to_numpy(
            encoder(
                {"token_ids": token_ids[:1], "padding_mask": padding_mask[:1]}
            )
        )
        if dtype == "float16":
            atol = 1e-2
        else:
            # float32 A100 worst case over 25 seeds: 0 on jax and tf, 4.8e-7
            # on torch.
            atol = 1e-3 if running_on_gpu() else 1e-5
        self.assertAllClose(batched[:1], alone, atol=atol, rtol=0)

    def test_no_scaling(self):
        """Test with scale_sqrt_depth=False."""
        init_kwargs = {**self.init_kwargs, "scale_sqrt_depth": False}
        encoder = TIPSv2TextEncoder(**init_kwargs)
        out = ops.convert_to_numpy(encoder(self.input_data))
        self.assertEqual(out.shape, (2, self.hidden_dim))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_get_config_roundtrip(self):
        encoder = TIPSv2TextEncoder(**self.init_kwargs)
        config = encoder.get_config()

        self.assertEqual(config["vocabulary_size"], 100)
        self.assertEqual(config["embedding_dim"], self.hidden_dim)
        self.assertEqual(config["hidden_dim"], self.hidden_dim)
        self.assertEqual(config["num_layers"], 2)
        self.assertEqual(config["num_heads"], 4)
        self.assertEqual(config["intermediate_dim"], 64)
        self.assertEqual(config["max_sequence_length"], 16)
        self.assertTrue(config["scale_sqrt_depth"])

        # Roundtrip.
        restored = TIPSv2TextEncoder.from_config(config)
        out = ops.convert_to_numpy(restored(self.input_data))
        self.assertEqual(out.shape, (2, self.hidden_dim))

    def test_from_preset_different_max_sequence_length(self):
        encoder = TIPSv2TextEncoder(**self.init_kwargs)
        self.assertEqual(len(encoder.non_trainable_weights), 0)

        preset_dir = os.path.join(self.get_temp_dir(), "tipsv2_text_preset")
        encoder.save_to_preset(preset_dir)
        reloaded = TIPSv2TextEncoder.from_preset(
            preset_dir, max_sequence_length=32
        )
        long_inputs = {
            "token_ids": np.ones((1, 24), dtype="int32"),
            "padding_mask": np.ones((1, 24), dtype="int32"),
        }
        out = ops.convert_to_numpy(reloaded(long_inputs))
        self.assertEqual(out.shape, (1, self.hidden_dim))
        self.assertTrue(np.all(np.isfinite(out)))

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=TIPSv2TextEncoder,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
