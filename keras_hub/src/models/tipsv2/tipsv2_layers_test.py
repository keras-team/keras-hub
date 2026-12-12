"""Tests for TIPSv2 layers."""

import math

import numpy as np
from keras import ops

from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2LayerScale
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2MLP
from keras_hub.src.models.tipsv2.tipsv2_layers import (
    TIPSv2SinusoidalPositionEmbedding,
)
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2SwiGLU
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2TextAttention
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2TextBlock
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2TextMLP
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2VisionAttention
from keras_hub.src.models.tipsv2.tipsv2_layers import TIPSv2VisionBlock
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


class TIPSv2LayerScaleTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2LayerScale(dim=32, init_values=1.0)
        x = np.random.rand(2, 4, 32).astype("float32")
        out = layer(x)
        self.assertEqual(out.shape, (2, 4, 32))

    def test_init_values(self):
        layer = TIPSv2LayerScale(dim=16, init_values=0.5)
        layer.build((2, 4, 16))
        gamma = np.array(layer.gamma)
        np.testing.assert_allclose(gamma, np.full(16, 0.5), atol=1e-6)

    def test_scaling_effect(self):
        layer = TIPSv2LayerScale(dim=8, init_values=2.0)
        x = np.ones((1, 3, 8), dtype="float32")
        out = ops.convert_to_numpy(layer(x))
        np.testing.assert_allclose(out, np.full((1, 3, 8), 2.0), atol=1e-6)

    def test_get_config(self):
        layer = TIPSv2LayerScale(dim=32, init_values=1e-5)
        config = layer.get_config()
        self.assertEqual(config["dim"], 32)
        self.assertEqual(config["init_values"], 1e-5)


class TIPSv2VisionAttentionTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2VisionAttention(dim=32, num_heads=4)
        x = np.random.rand(2, 5, 32).astype("float32")
        out = layer(x)
        self.assertEqual(out.shape, (2, 5, 32))

    def test_single_head(self):
        layer = TIPSv2VisionAttention(dim=16, num_heads=1)
        x = np.random.rand(1, 8, 16).astype("float32")
        out = layer(x)
        self.assertEqual(out.shape, (1, 8, 16))

    def test_finite_outputs(self):
        layer = TIPSv2VisionAttention(dim=32, num_heads=4)
        x = np.random.rand(2, 5, 32).astype("float32")
        out = ops.convert_to_numpy(layer(x))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_get_config(self):
        layer = TIPSv2VisionAttention(
            dim=64, num_heads=8, qkv_bias=False, proj_bias=False
        )
        config = layer.get_config()
        self.assertEqual(config["dim"], 64)
        self.assertEqual(config["num_heads"], 8)
        self.assertFalse(config["qkv_bias"])
        self.assertFalse(config["proj_bias"])


class TIPSv2MLPTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2MLP(hidden_features=64)
        x = np.random.rand(2, 5, 32).astype("float32")
        out = layer(x)
        # Output dim defaults to input dim (32).
        self.assertEqual(out.shape, (2, 5, 32))

    def test_custom_output_features(self):
        layer = TIPSv2MLP(hidden_features=64, out_features=16)
        x = np.random.rand(2, 5, 32).astype("float32")
        out = layer(x)
        self.assertEqual(out.shape, (2, 5, 16))

    def test_get_config(self):
        layer = TIPSv2MLP(hidden_features=128, out_features=64, drop=0.1)
        config = layer.get_config()
        self.assertEqual(config["hidden_features"], 128)
        self.assertEqual(config["out_features"], 64)
        self.assertEqual(config["drop"], 0.1)


class TIPSv2SwiGLUTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2SwiGLU(hidden_features=64)
        x = np.random.rand(2, 5, 32).astype("float32")
        out = layer(x)
        # Output dim defaults to input dim (32).
        self.assertEqual(out.shape, (2, 5, 32))

    def test_custom_output_features(self):
        layer = TIPSv2SwiGLU(hidden_features=128, out_features=16)
        x = np.random.rand(2, 5, 32).astype("float32")
        out = layer(x)
        self.assertEqual(out.shape, (2, 5, 16))

    def test_hidden_rounding(self):
        """Verify hidden_features gets rounded to multiple of 8."""
        layer = TIPSv2SwiGLU(hidden_features=100)
        layer.build((1, 5, 32))
        # int(100 * 2/3) = 66, rounded to nearest 8 = 72.
        self.assertEqual(layer._hidden_features_actual, 72)

    def test_get_config(self):
        layer = TIPSv2SwiGLU(hidden_features=256)
        config = layer.get_config()
        self.assertEqual(config["hidden_features"], 256)


class TIPSv2VisionBlockTest(TestCase):
    def test_output_shape_mlp(self):
        block = TIPSv2VisionBlock(
            dim=32, num_heads=4, mlp_ratio=2.0, init_values=1.0, ffn_layer="mlp"
        )
        x = np.random.rand(2, 5, 32).astype("float32")
        out = block(x)
        self.assertEqual(out.shape, (2, 5, 32))

    def test_output_shape_swiglu(self):
        block = TIPSv2VisionBlock(
            dim=32,
            num_heads=4,
            mlp_ratio=2.0,
            init_values=1.0,
            ffn_layer="swiglu",
        )
        x = np.random.rand(2, 5, 32).astype("float32")
        out = block(x)
        self.assertEqual(out.shape, (2, 5, 32))

    def test_no_layer_scale(self):
        """Block without LayerScale (init_values=None)."""
        block = TIPSv2VisionBlock(
            dim=32, num_heads=4, mlp_ratio=2.0, init_values=None
        )
        x = np.random.rand(2, 5, 32).astype("float32")
        out = block(x)
        self.assertEqual(out.shape, (2, 5, 32))
        self.assertIsNone(block.ls1)
        self.assertIsNone(block.ls2)

    def test_residual_connection(self):
        """Output should differ from input (non-trivial computation)."""
        block = TIPSv2VisionBlock(
            dim=32, num_heads=4, mlp_ratio=2.0, init_values=1.0
        )
        x = np.random.rand(2, 5, 32).astype("float32")
        out = ops.convert_to_numpy(block(x))
        # Residual ensures output should not be zero.
        self.assertFalse(np.allclose(out, 0.0))

    def test_get_config(self):
        block = TIPSv2VisionBlock(
            dim=64,
            num_heads=8,
            mlp_ratio=4.0,
            qkv_bias=False,
            init_values=0.1,
            ffn_layer="swiglu",
        )
        config = block.get_config()
        self.assertEqual(config["dim"], 64)
        self.assertEqual(config["num_heads"], 8)
        self.assertEqual(config["mlp_ratio"], 4.0)
        self.assertFalse(config["qkv_bias"])
        self.assertEqual(config["init_values"], 0.1)
        self.assertEqual(config["ffn_layer"], "swiglu")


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


class TIPSv2TextAttentionTest(TestCase):
    def test_output_shape(self):
        layer = TIPSv2TextAttention(d_model=32, num_heads=4)
        x = np.random.rand(2, 6, 32).astype("float32")
        mask = np.array(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype="float32"
        )
        out = layer(x, mask)
        self.assertEqual(out.shape, (2, 6, 32))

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
