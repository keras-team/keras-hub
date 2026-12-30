import keras
import numpy as np
from keras import ops
from keras import random

from keras_hub.src.layers.modeling.rotary_embedding import RotaryEmbedding
from keras_hub.src.tests.test_case import TestCase


class RotaryEmbeddingTest(TestCase):
    def test_layer_behaviors(self):
        self.run_layer_test(
            cls=RotaryEmbedding,
            init_kwargs={
                "max_wavelength": 1000,
                "scaling_factor": 2.0,
                "sequence_axis": 1,
                "feature_axis": -1,
            },
            input_data=random.uniform(shape=(2, 4, 6)),
            expected_output_shape=(2, 4, 6),
        )

    def test_layer_behaviors_4d(self):
        self.run_layer_test(
            cls=RotaryEmbedding,
            init_kwargs={
                "max_wavelength": 1000,
            },
            input_data=random.uniform(shape=(2, 8, 4, 6)),
            expected_output_shape=(2, 8, 4, 6),
        )

    def test_dynamic_layer_output_shape(self):
        embedding_layer = RotaryEmbedding()
        hidden_size = 32
        inputs = keras.Input(shape=(None, hidden_size))
        outputs = embedding_layer(inputs)

        # When using dynamic positional encoding shapes, the output is expected
        # to be the same as the input shape in all dimensions but may be None.
        expected_output_shape = (None, None, hidden_size)
        self.assertEqual(expected_output_shape, outputs.shape)

    # do multi dimension before sequence length
    def test_multi_dimension_layer_output_shape(self):
        embedding_layer = RotaryEmbedding()
        seq_length = 100
        hidden_size = 32
        inputs = keras.Input(shape=(None, seq_length, hidden_size))
        outputs = embedding_layer(inputs)

        # When using multiple dimensions before sequence length, the output is
        # expected to be the same as the input shape in all dimensions.
        expected_output_shape = (None, None, seq_length, hidden_size)
        self.assertEqual(expected_output_shape, outputs.shape)

    def test_output_correct_values(self):
        embedding_layer = RotaryEmbedding()
        model = keras.Sequential(
            [
                keras.Input(shape=(4, 6)),
                embedding_layer,
            ]
        )
        input = ops.ones(shape=[1, 4, 6])
        output = model(input)

        # comapre position encoding values for position 0 and 3
        expected_0 = [1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000]
        expected_3 = [-1.1311, 0.8515, 0.9935, -0.8489, 1.1291, 1.0064]
        self.assertAllClose(output[0, 0, :], expected_0, atol=0.01, rtol=0.01)
        self.assertAllClose(output[0, 3, :], expected_3, atol=0.01, rtol=0.01)

    def test_start_index(self):
        batch_size, seq_length, feature_size = 2, 3, 4
        layer = RotaryEmbedding(seq_length)
        data = random.uniform(shape=(batch_size, seq_length, feature_size))
        full_output = layer(data)
        sequential_output = ops.zeros((batch_size, seq_length, feature_size))
        for i in range(seq_length):
            parial_output = layer(data[:, i : i + 1, :], start_index=i)
            sequential_output = ops.slice_update(
                sequential_output, (0, i, 0), parial_output
            )
        self.assertAllClose(full_output, sequential_output)

    def test_permuted_axes(self):
        batch_size, seq_length, feature_size = 2, 3, 4
        data = random.uniform(shape=(batch_size, seq_length, feature_size))
        layer = RotaryEmbedding(seq_length)
        outputs = layer(data)
        permuted_data = ops.transpose(data, (0, 2, 1))
        permuted_layer = RotaryEmbedding(
            seq_length, sequence_axis=-1, feature_axis=-2
        )
        permuted_outputs = permuted_layer(permuted_data)
        self.assertAllClose(outputs, ops.transpose(permuted_outputs, (0, 2, 1)))

    def test_float16_dtype(self):
        embedding_layer = RotaryEmbedding(dtype="float16")
        seq_length = 100
        hidden_size = 32
        inputs = keras.Input(shape=(seq_length, hidden_size))
        outputs = embedding_layer(inputs)

        # output dtype for this layer should be float16.
        self.assertEqual(outputs.dtype, "float16")

    def test_positions_1d_array(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(size=(1, 2, 1, 16)).astype(np.float32)
        positions = ops.cast([0, 0], "float32")

        # Reference values computed using flax. Here's the code to generate
        # these numbers:
        # def _apply_flax_rope(
        #     inputs: jax.Array,    # [B, L]
        #     positions: jax.Array, # [B, L]
        #     head_dim: int,
        #     max_wavelength: int = 10_000.0,
        # ) -> jax.Array:
        #     """Applies RoPE."""
        #     fraction = 2 * jnp.arange(0, head_dim // 2) / head_dim
        #     timescale = max_wavelength**fraction

        #     sinusoid_inp = (
        #         positions[..., jnp.newaxis]
        #         / timescale[jnp.newaxis, jnp.newaxis, :]
        #     )
        #     sinusoid_inp = sinusoid_inp[..., jnp.newaxis, :]
        #     sin = jnp.sin(sinusoid_inp)
        #     cos = jnp.cos(sinusoid_inp)

        #     first_half, second_half = jnp.split(inputs, 2, axis=-1)
        #     first_part = first_half * cos - second_half * sin
        #     second_part = second_half * cos + first_half * sin
        #     out = jnp.concatenate([first_part, second_part], axis=-1)
        #     return out.astype(inputs.dtype)
        # fmt: off
        expected = np.array(
            [[[[0.12573022, -0.13210486, 0.64042264, 0.10490011,
                -0.5356694, 0.36159506, 1.304, 0.94708097,
                -0.70373523, -1.2654215, -0.62327445, 0.04132598,
                -2.3250308, -0.21879166, -1.245911, -0.7322674]],
              [[-0.544259, -0.31630015, 0.41163054, 1.0425134,
                -0.12853466, 1.3664634, -0.6651947, 0.35151008,
                0.90347016, 0.0940123, -0.7434993, -0.9217254,
                -0.45772582, 0.22019513, -1.0096182, -0.20917557]]]],
            dtype=np.float32
        )  # noqa
        # fmt: on

        layer = RotaryEmbedding()
        output = layer(x, positions=positions)

        np.testing.assert_allclose(expected, ops.convert_to_numpy(output))

    def test_positions_2d_array(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(size=(2, 2, 1, 16)).astype(np.float32)
        positions = ops.cast([[0, 0], [0, 1]], "float32")

        # fmt: off
        expected = np.array(
            [
                [
                    [[0.12573022, -0.13210486, 0.64042264, 0.10490011,
                     -0.5356694, 0.36159506, 1.304, 0.94708097,
                    -0.70373523, -1.2654215, -0.62327445, 0.04132598,
                    -2.3250308, -0.21879166, -1.245911, -0.7322674]],
                    [[-0.544259, -0.31630015, 0.41163054, 1.0425134,
                      -0.12853466, 1.3664634, -0.6651947, 0.35151008,
                      0.90347016, 0.0940123, -0.7434993, -0.9217254,
                     -0.45772582, 0.22019513, -1.0096182, -0.20917557]
                ]
            ],
                [
                    [[-0.159225017, 0.540845573, 0.214659125, 0.355372697,
                      -0.653828621, -0.129613638, 0.783975482, 1.49343109,
                      -1.25906551, 1.51392376, 1.34587538, 0.781311393,
                      0.264455616, -0.313922822, 1.45802069, 1.96025836]],
                    [[0.611709595, 1.03343689, 0.47380957, -1.18679309,
                      -8.96309502e-05, 0.660170913, -1.29010022, 0.395278841,
                      1.74827969, 1.07050526, -1.14252377, -0.699575782,
                      -0.436457992, -1.1677202, 1.73807859, -0.495785743]
                ]
            ]
        ],
            dtype=np.float32
        )  # noqa
        # fmt: on

        layer = RotaryEmbedding()
        output = layer(x, positions=positions)

        self.assertAllClose(output, expected, rtol=1e-5, atol=1e-5)

    def test_rope_scaling(self):
        # Reference values computed from Huggingface llama implementation
        # With `scaling_factor` = 2.0
        # from transformers.models.llama.modeling_llama import (
        #     LlamaLinearScalingRotaryEmbedding,apply_rotary_pos_emb
        # )
        # import torch
        # torch.set_printoptions(precision=9)
        # rotary_emb = LlamaLinearScalingRotaryEmbedding(
        #     dim=4, max_position_embeddings=3, scaling_factor=2.0
        # )
        # query = torch.ones((1, 2, 3, 4)) # [bsz, num_heads, seq_len, head_dim]
        # cos, sin = rotary_emb(
        #     query, torch.unsqueeze(torch.arange(3, dtype=torch.int32), 0)
        # )
        # query, _ = apply_rotary_pos_emb(query, query, cos, sin)
        # print(query.transpose(1, 2))
        expected = [
            [
                [
                    [1.000000000, 1.000000000, 1.000000000, 1.000000000],
                    [1.000000000, 1.000000000, 1.000000000, 1.000000000],
                ],
                [
                    [0.398157001, 0.994987488, 1.357008100, 1.004987478],
                    [0.398157001, 0.994987488, 1.357008100, 1.004987478],
                ],
                [
                    [-0.301168621, 0.989950180, 1.381773233, 1.009949803],
                    [-0.301168621, 0.989950180, 1.381773233, 1.009949803],
                ],
            ]
        ]

        layer = RotaryEmbedding(scaling_factor=2.0)
        self.assertAllClose(
            layer(ops.ones((1, 3, 2, 4))),
            ops.convert_to_tensor(expected),
        )

    def test_yarn_rope_scaling(self):
        # Reference values computed from the Huggingface mistral
        # implementation, running `MistralRotaryEmbedding` and
        # `apply_rotary_pos_emb` over `torch.ones((1, 2, 3, 8))` at positions
        # `arange(3)`, with the YaRN parameters set below (`rope_theta` is
        # `max_wavelength` and `factor` is `scaling_factor`).
        row0 = [1.069314718] * 8
        row1 = [
            -0.322044015,
            0.753861070,
            0.995704532,
            1.052274466,
            1.477550507,
            1.310939193,
            1.138174176,
            1.086087704,
        ]
        row2 = [
            -1.417317033,
            0.386358202,
            0.917670548,
            1.034970999,
            0.527333140,
            1.462051630,
            1.201977015,
            1.102589130,
        ]
        expected = [[[row0, row0], [row1, row1], [row2, row2]]]

        layer = RotaryEmbedding(
            max_wavelength=100.0,
            rope_type="yarn",
            scaling_factor=2.0,
            beta_fast=32.0,
            beta_slow=1.0,
            original_max_position_embeddings=64,
        )
        self.assertAllClose(
            layer(ops.ones((1, 3, 2, 8))),
            ops.convert_to_tensor(expected),
        )

    def test_yarn_attention_factor(self):
        # At position 0, `cos=1` and `sin=0`, so the output is `factor * x`.
        inputs = ops.ones((1, 2, 2, 8))
        default_layer = RotaryEmbedding(
            max_wavelength=100.0, rope_type="yarn", scaling_factor=2.0
        )
        default_factor = 1.0 + 0.1 * np.log(2.0)
        self.assertAllClose(
            default_layer(inputs)[:, 0], default_factor * np.ones((1, 2, 8))
        )
        explicit_layer = RotaryEmbedding(
            max_wavelength=100.0,
            rope_type="yarn",
            scaling_factor=2.0,
            attention_factor=1.5,
        )
        self.assertAllClose(
            explicit_layer(inputs)[:, 0], 1.5 * np.ones((1, 2, 8))
        )

    def test_yarn_beyond_original_context(self):
        # Positions past `original_max_position_embeddings` must keep
        # advancing, which is the case YaRN exists for.
        layer = RotaryEmbedding(
            max_wavelength=10000.0,
            rope_type="yarn",
            scaling_factor=2.0,
            original_max_position_embeddings=4,
            truncate=True,
        )
        output = ops.convert_to_numpy(layer(ops.ones((1, 8, 2, 4))))
        self.assertNotAllClose(output[:, 4], output[:, 7])

    def test_rope_scaling_with_kv_cache(self):
        # Reference values computed from Huggingface llama implementation
        # With `scaling_factor` = 5.0
        # from transformers.models.llama.modeling_llama import (
        #     LlamaLinearScalingRotaryEmbedding,apply_rotary_pos_emb
        # )
        # import torch
        # torch.set_printoptions(precision=9)
        # rotary_emb = LlamaLinearScalingRotaryEmbedding(
        #     dim=4, max_position_embeddings=3, scaling_factor=5.0
        # )

        # query = torch.ones((1, 2, 1, 4)) # [bsz, num_heads, seq_len, head_dim]
        # cos, sin = rotary_emb(
        #     query, torch.unsqueeze(torch.arange(12, 13, dtype=torch.int32), 0)
        # )
        # query, _ = apply_rotary_pos_emb(query, query, cos, sin)
        # query.transpose(1, 2)
        expected = [
            [
                [
                    [-1.412856817, 0.975714266, -0.061930716, 1.023709655],
                    [-1.412856817, 0.975714266, -0.061930716, 1.023709655],
                ]
            ]
        ]

        layer = RotaryEmbedding(scaling_factor=5.0)
        self.assertAllClose(
            layer(ops.ones((1, 1, 2, 4)), start_index=12),
            ops.convert_to_tensor(expected),
        )

    def _dynamic_ntk_reference(self, inputs, base, factor, original_max):
        # NumPy port of `_compute_dynamic_ntk_parameters` and
        # `apply_rotary_pos_emb` from Huggingface transformers, for inputs of
        # shape `(batch, seq_len, num_heads, dim)` at positions `arange(seq)`.
        seq_len, dim = inputs.shape[1], inputs.shape[-1]
        length = max(seq_len, original_max)
        base = base * ((factor * length / original_max) - (factor - 1)) ** (
            dim / (dim - 2)
        )
        inv_freq = 1.0 / (base ** (np.arange(0, dim, 2) / dim))
        freqs = np.outer(np.arange(seq_len), inv_freq)
        emb = np.concatenate([freqs, freqs], axis=-1)[None, :, None, :]
        x1, x2 = np.split(inputs, 2, axis=-1)
        rotated = np.concatenate([-x2, x1], axis=-1)
        return inputs * np.cos(emb) + rotated * np.sin(emb)

    def test_dynamic_rope_scaling_within_original_context(self):
        # Dynamic NTK scaling leaves sequences that fit in the original
        # context untouched.
        inputs = np.random.uniform(size=(1, 8, 2, 8)).astype("float32")
        layer = RotaryEmbedding(
            max_wavelength=100.0,
            rope_type="dynamic",
            scaling_factor=4.0,
            original_max_position_embeddings=16,
        )
        self.assertAllClose(
            layer(inputs), RotaryEmbedding(max_wavelength=100.0)(inputs)
        )

    def test_dynamic_rope_scaling_beyond_original_context(self):
        inputs = np.random.uniform(size=(1, 24, 2, 8)).astype("float32")
        layer = RotaryEmbedding(
            max_wavelength=100.0,
            rope_type="dynamic",
            scaling_factor=4.0,
            original_max_position_embeddings=16,
        )
        expected = self._dynamic_ntk_reference(
            inputs, base=100.0, factor=4.0, original_max=16
        )
        self.assertAllClose(layer(inputs), expected, atol=1e-5)

    def test_dynamic_rope_scaling_with_kv_cache(self):
        # A cached decoding step at `start_index` sees a sequence of length
        # `start_index + 1`, so it matches the last row of a full pass.
        inputs = np.random.uniform(size=(1, 24, 2, 8)).astype("float32")
        layer = RotaryEmbedding(
            max_wavelength=100.0,
            rope_type="dynamic",
            scaling_factor=4.0,
            original_max_position_embeddings=16,
        )
        full = layer(inputs)
        step = layer(inputs[:, -1:], start_index=23)
        self.assertAllClose(step, full[:, -1:], atol=1e-5)

    def test_dynamic_rope_scaling_with_denominator_dim_of_two(self):
        # `denominator_dim - 2` is zero, so the layer clamps it to 1. The
        # scaled base must stay finite: 100 * (4 * 24 / 16 - 3) ** 2 = 900.
        layer = RotaryEmbedding(
            max_wavelength=100.0,
            rope_type="dynamic",
            scaling_factor=4.0,
            original_max_position_embeddings=16,
            denominator_dim=2,
        )
        self.assertAllClose(
            layer._get_dynamic_inverse_freq(8, seq_len=24),
            1.0 / 900.0 ** np.arange(4),
        )
