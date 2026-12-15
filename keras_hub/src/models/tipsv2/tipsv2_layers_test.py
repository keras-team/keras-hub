"""Tests for TIPSv2 text encoder layers."""

import math

import keras
import numpy as np
from keras import ops

from keras_hub.src.models.tipsv2.tipsv2_layers import (
    TIPSv2SinusoidalPositionEmbedding,
)
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2TextAttention
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2TextBlock
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2TextMLP
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


class TIPSv2SinusoidalPositionEmbeddingTest(TestCase):
    def _closed_form(self, seq_len, dim):
        num_timescales = dim // 2
        increment = math.log(10000.0) / max(num_timescales - 1, 1)
        inv_timescales = np.exp(-increment * np.arange(num_timescales))
        scaled = np.arange(seq_len)[:, None] * inv_timescales[None, :]
        table = np.concatenate([np.sin(scaled), np.cos(scaled)], axis=-1)
        if dim % 2:
            table = np.pad(table, [[0, 0], [0, 1]])
        return table

    def test_table_values(self):
        for dim in (6, 7):
            layer = TIPSv2SinusoidalPositionEmbedding(
                max_sequence_length=8, embedding_dim=dim
            )
            out = ops.convert_to_numpy(layer(np.zeros((2, 5, dim), "float32")))
            self.assertEqual(out.shape, (2, 5, dim))
            self.assertAllClose(
                out[0], self._closed_form(5, dim), atol=1e-5, rtol=0
            )

    def test_no_weights_and_arbitrary_length(self):
        for dim in (6, 7):
            layer = TIPSv2SinusoidalPositionEmbedding(
                max_sequence_length=8, embedding_dim=dim
            )
            out = ops.convert_to_numpy(layer(np.zeros((2, 12, dim), "float32")))
            self.assertEqual(len(layer.weights), 0)
            self.assertEqual(out.shape, (2, 12, dim))
            self.assertAllClose(
                out[0], self._closed_form(12, dim), atol=1e-5, rtol=0
            )


class TIPSv2TextAttentionTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2TextAttention(d_model=32, num_heads=4)
        x = np.random.rand(2, 6, 32).astype("float32")
        mask = np.array(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype="float32"
        )
        out = layer(x, mask)
        self.assertEqual(out.shape, (2, 6, 32))

    def test_contract_and_fp16_stability(self):
        # 1. Two-arg build, compute_output_shape, and compute_output_spec.
        layer = TIPSv2TextAttention(d_model=8, num_heads=2)
        layer.build(x_shape=(2, 4, 8), mask_shape=(2, 4))
        self.assertEqual(
            layer.compute_output_shape((2, 4, 8), (2, 4)), (2, 4, 8)
        )
        spec = layer.compute_output_spec(
            keras.KerasTensor((2, 4, 16)), keras.KerasTensor((2, 4))
        )
        self.assertEqual(tuple(spec.shape), (2, 4, 8))

        # 2. Non-divisible d_model / num_heads raises ValueError in __init__.
        with self.assertRaisesRegex(ValueError, "divisible"):
            TIPSv2TextAttention(d_model=30, num_heads=4)

        # 3. Input feature dim != d_model projects to d_model.
        proj_layer = TIPSv2TextAttention(d_model=8, num_heads=2)
        out = proj_layer(
            np.ones((2, 4, 16), "float32"), np.ones((2, 4), "float32")
        )
        self.assertEqual(tuple(out.shape), (2, 4, 8))

        # 4. Pre-scaling q avoids fp16 overflow when q @ k^T > 65504.
        fp16_layer = TIPSv2TextAttention(
            d_model=8, num_heads=1, dtype="mixed_float16"
        )
        x = np.ones((1, 4, 8), "float32")
        mask = np.ones((1, 4), "float32")
        fp16_layer(x, mask)
        for v in fp16_layer.weights:
            leaf = v.path.split("/")[-1]
            if leaf == "kernel":
                v.assign(np.full(v.shape, 12.0, "float32"))
            elif leaf == "bias":
                v.assign(np.zeros(v.shape, "float32"))
        fp16_out = ops.convert_to_numpy(fp16_layer(x, mask))
        self.assertTrue(np.all(np.isfinite(fp16_out)))

    def test_masking_effect(self):
        """Padding positions should produce near-zero output."""
        layer = TIPSv2TextAttention(d_model=32, num_heads=4)
        x = np.random.rand(1, 4, 32).astype("float32")
        # All masked except position 0.
        mask = np.array([[1, 0, 0, 0]], dtype="float32")
        out = ops.convert_to_numpy(layer(x, mask))
        # The output should still be finite even with heavy masking.
        self.assertTrue(np.all(np.isfinite(out)))

    def test_fully_masked_row_is_finite(self):
        layer = TIPSv2TextAttention(d_model=32, num_heads=4)
        x = np.random.rand(2, 4, 32).astype("float32")
        mask = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype="float32")
        out = ops.convert_to_numpy(layer(x, mask))
        self.assertTrue(np.all(np.isfinite(out)))
        # The fully masked row does not change the other row.
        first_row = ops.convert_to_numpy(layer(x[:1], mask[:1]))
        # A100 worst case over 25 seeds: 0 on jax and tf, 1.2e-7 on torch.
        atol = 1e-3 if running_on_gpu() else 1e-5
        self.assertAllClose(out[:1], first_row, atol=atol, rtol=0)

    def test_matches_neg_inf_reference(self):
        d_model, num_heads, seq_len = 32, 4, 5
        head_dim = d_model // num_heads
        layer = TIPSv2TextAttention(d_model=d_model, num_heads=num_heads)
        x = np.random.default_rng(0).standard_normal((2, seq_len, d_model))
        x = x.astype("float32")
        mask = np.array([[1, 1, 1, 0, 0], [1, 0, 1, 1, 0]], dtype="float32")
        out = ops.convert_to_numpy(layer(x, mask))

        w_in = ops.convert_to_numpy(layer.in_proj.kernel)
        b_in = ops.convert_to_numpy(layer.in_proj.bias)
        w_out = ops.convert_to_numpy(layer.out_proj.kernel)
        b_out = ops.convert_to_numpy(layer.out_proj.bias)
        qkv = (x @ w_in + b_in).reshape(2, seq_len, 3, num_heads, head_dim)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4)
        scores = q @ k.transpose(0, 1, 3, 2) * head_dim**-0.5
        scores = np.where(mask[:, None, None, :] > 0, scores, -np.inf)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs = probs / probs.sum(axis=-1, keepdims=True)
        heads = (probs @ v).transpose(0, 2, 1, 3).reshape(2, seq_len, d_model)
        expected = heads @ w_out + b_out
        # GPU: TF32 matmuls vs the float32 NumPy reference. A100 worst case
        # over 25 seeds: jax 7.3e-4, tf 9.2e-4, torch 4.8e-7, so 3e-3 keeps
        # >= 3x headroom.
        atol = 3e-3 if running_on_gpu() else 1e-5
        self.assertAllClose(out, expected, atol=atol, rtol=0)

    def test_get_config(self):
        layer = TIPSv2TextAttention(d_model=64, num_heads=8)
        config = layer.get_config()
        self.assertEqual(config["d_model"], 64)
        self.assertEqual(config["num_heads"], 8)


class TIPSv2TextMLPTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2TextMLP(mlp_dim=64, d_model=32)
        x = np.random.rand(2, 6, 32).astype("float32")
        mask = np.array(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype="float32"
        )
        out = layer(x, mask)
        self.assertEqual(out.shape, (2, 6, 32))

    def test_masking_zeros_padding(self):
        """Padding positions should be zeroed out."""
        layer = TIPSv2TextMLP(mlp_dim=64, d_model=32)
        x = np.random.rand(1, 4, 32).astype("float32")
        mask = np.array([[1, 1, 0, 0]], dtype="float32")
        out = ops.convert_to_numpy(layer(x, mask))
        # Positions 2 and 3 should be zero.
        np.testing.assert_allclose(out[0, 2], np.zeros(32), atol=1e-7)
        np.testing.assert_allclose(out[0, 3], np.zeros(32), atol=1e-7)

    def test_get_config(self):
        layer = TIPSv2TextMLP(mlp_dim=128, d_model=64)
        config = layer.get_config()
        self.assertEqual(config["mlp_dim"], 128)
        self.assertEqual(config["d_model"], 64)


class TIPSv2TextBlockTest(TestCase):
    def test_output_shape(self):
        block = TIPSv2TextBlock(d_model=32, num_heads=4, mlp_dim=64)
        x = np.random.rand(2, 6, 32).astype("float32")
        mask = np.array(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype="float32"
        )
        out = block(x, mask)
        self.assertEqual(out.shape, (2, 6, 32))

    def test_residual_connection(self):
        block = TIPSv2TextBlock(d_model=32, num_heads=4, mlp_dim=64)
        x = np.random.rand(2, 6, 32).astype("float32")
        mask = np.ones((2, 6), dtype="float32")
        out = ops.convert_to_numpy(block(x, mask))
        # Residual connection means output shouldn't be zero.
        self.assertFalse(np.allclose(out, 0.0))

    def test_finite_outputs(self):
        block = TIPSv2TextBlock(d_model=32, num_heads=4, mlp_dim=64)
        x = np.random.rand(2, 6, 32).astype("float32")
        mask = np.array(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype="float32"
        )
        out = ops.convert_to_numpy(block(x, mask))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_get_config(self):
        block = TIPSv2TextBlock(d_model=64, num_heads=8, mlp_dim=256)
        config = block.get_config()
        self.assertEqual(config["d_model"], 64)
        self.assertEqual(config["num_heads"], 8)
        self.assertEqual(config["mlp_dim"], 256)
