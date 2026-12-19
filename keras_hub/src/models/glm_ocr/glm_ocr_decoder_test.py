import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.glm_ocr.glm_ocr_decoder import (
    GlmOcrTransformerDecoder,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu

try:
    import torch
    from transformers.models.glm_ocr.configuration_glm_ocr import (
        GlmOcrTextConfig,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrTextDecoderLayer,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrTextRotaryEmbedding,
    )
except ImportError:
    torch = None


def _atol():
    # GPUs run float32 matmuls in TF32. The shared Qwen3-VL layers drift by up
    # to 2.7e-3 on A100.
    return 5e-3 if running_on_gpu() else 1e-5


def _copy_weights(dst, src):
    attn = dst._self_attention_layer
    for local, hf, heads in (
        (attn._query_dense, src.self_attn.q_proj, attn.num_query_heads),
        (attn._key_dense, src.self_attn.k_proj, attn.num_key_value_heads),
        (attn._value_dense, src.self_attn.v_proj, attn.num_key_value_heads),
    ):
        local.kernel.assign(hf.weight.T.reshape(-1, heads, attn.head_dim))
    attn._output_dense.kernel.assign(
        src.self_attn.o_proj.weight.T.reshape(
            attn.num_query_heads, attn.head_dim, -1
        )
    )
    for local, hf in (
        (dst._self_attention_layernorm, src.input_layernorm),
        (dst._feedforward_layernorm, src.post_attention_layernorm),
        (dst._post_self_attn_layernorm, src.post_self_attn_layernorm),
        (dst._post_mlp_layernorm, src.post_mlp_layernorm),
    ):
        local.scale.assign(hf.weight)

    gate, up = src.mlp.gate_up_proj.weight.chunk(2, dim=0)
    dst._feedforward_gate_dense.kernel.assign(gate.T)
    dst._feedforward_intermediate_dense.kernel.assign(up.T)
    dst._feedforward_output_dense.kernel.assign(src.mlp.down_proj.weight.T)


class GlmOcrDecoderTest(TestCase):
    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_parity_and_cached_decoding(self):
        config = GlmOcrTextConfig(
            hidden_size=24,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000,
                "mrope_section": [2, 3, 3],
            },
            attn_implementation="eager",
        )
        decoder = GlmOcrTransformerDecoder(
            32, 16, 4, 2, mrope_section=(2, 3, 3)
        )
        decoder.build((None, None, 24))
        rng = np.random.default_rng(173)
        x = rng.normal(size=(2, 6, 24)).astype("float32")
        positions = np.array(
            [
                [
                    [0, 240, 240, 240, 4, 5],
                    [0, 91, 91, 92, 4, 5],
                    [0, 310, 311, 310, 4, 5],
                ],
                [
                    [0, 180, 180, 3, 4, 5],
                    [0, 51, 52, 3, 4, 5],
                    [0, 270, 270, 3, 4, 5],
                ],
            ],
            dtype="int32",
        )
        valid = np.array([[True] * 6, [True] * 5 + [False]])
        mask = np.tril(np.ones((6, 6), dtype=bool))[None] & valid[:, None, :]
        hf = GlmOcrTextDecoderLayer(config, layer_idx=0).eval()
        with torch.no_grad():
            for parameter in hf.parameters():
                if parameter.ndim == 1:
                    values = rng.uniform(0.75, 1.25, size=parameter.shape)
                else:
                    values = rng.normal(0, 0.2, size=parameter.shape)
                parameter.copy_(torch.tensor(values))
            _copy_weights(decoder, hf)
            hf_x = torch.tensor(x)
            tables = GlmOcrTextRotaryEmbedding(config)(
                hf_x, torch.tensor(positions.transpose(1, 0, 2))
            )
            expected = hf(
                hf_x,
                position_embeddings=tables,
                attention_mask=torch.tensor(
                    np.where(mask[:, None], 0, -np.inf), dtype=torch.float32
                ),
            )

        actual = decoder(x, decoder_padding_mask=valid, position_ids=positions)
        self.assertAllClose(actual, expected, atol=_atol(), rtol=0)

        cache = ops.zeros((2, 2, 6, 2, 16))
        prefill, cache = decoder(
            x[:, :4],
            decoder_attention_mask=mask[:, :4],
            position_ids=positions[:, :, :4],
            self_attention_cache=cache,
            self_attention_cache_update_index=0,
        )
        outputs = [prefill]
        for index in (4, 5):
            output, cache = decoder(
                x[:, index : index + 1],
                decoder_attention_mask=mask[:, index : index + 1],
                self_attention_cache=cache,
                self_attention_cache_update_index=index,
            )
            outputs.append(output)
        self.assertAllClose(
            ops.concatenate(outputs, axis=1), actual, atol=_atol(), rtol=0
        )

    def test_layer_basics(self):
        x = np.random.default_rng(42).normal(size=(2, 4, 24)).astype("float32")
        self.run_layer_test(
            cls=GlmOcrTransformerDecoder,
            init_kwargs=dict(
                intermediate_dim=32,
                head_dim=16,
                num_query_heads=4,
                num_key_value_heads=2,
                mrope_section=(2, 3, 3),
            ),
            input_data=x,
            expected_output_shape=x.shape,
            expected_num_trainable_weights=11,
        )

    def test_cache_matches_no_cache(self):
        decoder = GlmOcrTransformerDecoder(
            32, 16, 4, 2, mrope_section=(2, 3, 3)
        )
        x = np.random.default_rng(42).normal(size=(2, 6, 24)).astype("float32")
        positions = np.random.default_rng(239).integers(0, 40, (2, 3, 6))
        positions = np.sort(positions, axis=-1).astype("int32")
        full = decoder(x, position_ids=positions)
        cache = np.zeros((2, 2, 6, 2, 16), dtype="float32")
        # Prefill 4 tokens, then decode the rest one by one.
        output, cache = decoder(
            x[:, :4],
            position_ids=positions[:, :, :4],
            self_attention_cache=cache,
            self_attention_cache_update_index=0,
        )
        outputs = [output]
        for i in (4, 5):
            output, cache = decoder(
                x[:, i : i + 1],
                position_ids=positions[:, :, i : i + 1],
                self_attention_cache=cache,
                self_attention_cache_update_index=i,
            )
            outputs.append(output)
        self.assertAllClose(
            ops.concatenate(outputs, axis=1), full, atol=_atol()
        )

    def test_padding_mask(self):
        decoder = GlmOcrTransformerDecoder(
            32, 16, 4, 2, mrope_section=(2, 3, 3)
        )
        x = np.random.default_rng(42).normal(size=(2, 6, 24)).astype("float32")
        mask = np.ones((2, 6), dtype="int32")
        mask[1, 4:] = 0
        out = ops.convert_to_numpy(decoder(x, decoder_padding_mask=mask))
        # Changing masked-out inputs leaves earlier outputs unchanged.
        changed = x.copy()
        changed[1, 4:] += 3.0
        other = ops.convert_to_numpy(
            decoder(changed, decoder_padding_mask=mask)
        )
        self.assertAllClose(out[1, :4], other[1, :4], atol=1e-5)

    def test_dropout_only_on_attention_probabilities(self):
        decoder = GlmOcrTransformerDecoder(
            32, 16, 4, 2, mrope_section=(2, 3, 3), dropout=0.5
        )
        x = np.random.default_rng(42).normal(size=(2, 6, 24)).astype("float32")
        expected = decoder(x)
        actual = decoder(x, training=True)
        # Only the attention holds a dropout seed.
        seeds = [v.path for v in decoder.variables if "seed" in v.path]
        self.assertLen(seeds, 1)
        self.assertIn("/self_attention/", seeds[0])
        self.assertNotAllClose(actual, expected)

    def test_text_positions(self):
        decoder = GlmOcrTransformerDecoder(
            32, 16, 4, 2, mrope_section=(2, 3, 3)
        )
        x = np.random.default_rng(42).normal(size=(2, 4, 24)).astype("float32")
        positions = np.broadcast_to(np.arange(4, dtype="int32"), (2, 3, 4))
        self.assertAllClose(
            decoder(x, position_ids=positions), decoder(x), atol=1e-5
        )

    def test_bfloat16(self):
        decoder = GlmOcrTransformerDecoder(
            32,
            16,
            4,
            2,
            mrope_section=(2, 3, 3),
            dtype="bfloat16",
            kernel_initializer="ones",
        )
        x = ops.ones((1, 2, 24), dtype="bfloat16")
        output = decoder(x)
        self.assertEqual(
            keras.backend.standardize_dtype(output.dtype), "bfloat16"
        )
        self.assertAllClose(output, np.full((1, 2, 24), 3.0), atol=1e-5)
        attention = decoder._self_attention_layer
        for table in attention._rotary_embedding.compute_embeddings(
            sequence_length=2
        ):
            self.assertEqual(
                keras.backend.standardize_dtype(table.dtype), "float32"
            )
