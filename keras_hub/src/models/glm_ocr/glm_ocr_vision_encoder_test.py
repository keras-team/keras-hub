from unittest.mock import patch

import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionAttention,
)
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionBlock,
)
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionEncoder,
)
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionPatchMerger,
)
from keras_hub.src.models.qwen3_vl import qwen3_vl_vision_encoder
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionFrameMask,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionRotary,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu

try:
    import torch
    from transformers.models.glm_ocr.configuration_glm_ocr import (
        GlmOcrVisionConfig,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrVisionBlock as HFGlmOcrVisionBlock,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrVisionModel as HFGlmOcrVisionModel,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrVisionPatchMerger as HFGlmOcrVisionPatchMerger,
    )
except ImportError:
    torch = None


def _atol():
    # GPUs run float32 matmuls in TF32. The shared Qwen3-VL layers drift by up
    # to 2.7e-3 on A100.
    return 5e-3 if running_on_gpu() else 1e-5


def _block_inputs():
    x = np.random.default_rng(239).normal(size=(1, 7, 16)).astype("float32")
    row = np.array([[0, 0, 1, 0, 0, 1, 1]], dtype="int32")
    col = np.array([[0, 1, 0, 0, 1, 0, 1]], dtype="int32")
    cos, sin = Qwen3VLVisionRotary(8)(row, col)
    frame_id = ops.convert_to_tensor([[0, 0, 0, 1, 1, 1, 1]], dtype="int32")
    return ops.convert_to_tensor(x), cos, sin, frame_id


class GlmOcrVisionBlockTest(TestCase):
    def test_serialization(self):
        self.run_serialization_test(
            GlmOcrVisionBlock(16, 2, 24, layer_norm_epsilon=0.01)
        )
        self.run_serialization_test(
            GlmOcrVisionAttention(16, 2, layer_norm_epsilon=0.01)
        )

    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_parity(self):
        config = GlmOcrVisionConfig(
            hidden_size=16,
            num_heads=2,
            intermediate_size=24,
            hidden_act="silu",
            attention_bias=True,
            attn_implementation="eager",
        )
        torch.manual_seed(239)
        hf_block = HFGlmOcrVisionBlock(config).eval()
        block = GlmOcrVisionBlock(16, 2, 24)
        x, cos, sin, frame_id = _block_inputs()
        block.build(x.shape)
        with torch.no_grad():
            for local, reference in (
                (block.norm1, hf_block.norm1),
                (block.norm2, hf_block.norm2),
                (block.attn.q_norm, hf_block.attn.q_norm),
                (block.attn.k_norm, hf_block.attn.k_norm),
            ):
                reference.weight.uniform_(0.5, 1.5)
                local.scale.assign(reference.weight)

            for local, reference in (
                (block.attn.qkv, hf_block.attn.qkv),
                (block.attn.proj, hf_block.attn.proj),
                (block.mlp.gate_proj, hf_block.mlp.gate_proj),
                (block.mlp.up_proj, hf_block.mlp.up_proj),
                (block.mlp.down_proj, hf_block.mlp.down_proj),
            ):
                reference.weight.mul_(2)
                local.kernel.assign(reference.weight.T)
                local.bias.assign(reference.bias)

            expected = hf_block(
                torch.as_tensor(ops.convert_to_numpy(x[0])),
                cu_seqlens=torch.tensor([0, 3, 7], dtype=torch.int32),
                position_embeddings=(
                    torch.as_tensor(ops.convert_to_numpy(cos[0])),
                    torch.as_tensor(ops.convert_to_numpy(sin[0])),
                ),
            )
        mask = Qwen3VLVisionFrameMask()(frame_id)
        actual = ops.convert_to_numpy(block(x, cos, sin, frame_id, mask)[0])
        expected = expected.cpu()
        self.assertAllClose(actual, expected, atol=_atol())

    def test_chunked_attention(self):
        block = GlmOcrVisionBlock(16, 2, 24)
        x, cos, sin, frame_id = _block_inputs()
        frame_mask = Qwen3VLVisionFrameMask()
        expected = block(x, cos, sin, frame_id, frame_mask(frame_id))
        with patch.object(qwen3_vl_vision_encoder, "_QUERY_CHUNK", 2):
            empty_mask = frame_mask(frame_id)
            self.assertEqual(empty_mask.shape, (1, 1, 0, 0))
            actual = block(x, cos, sin, frame_id, empty_mask)
        self.assertAllClose(actual, expected, atol=_atol())

    def test_bfloat16(self):
        block = GlmOcrVisionBlock(
            16, 2, 24, layer_norm_epsilon=0.01, dtype="mixed_bfloat16"
        )
        x, cos, sin, frame_id = _block_inputs()
        block.build(x.shape)
        norm = block.attn.q_norm
        norm.scale.assign(np.linspace(0.5, 1.5, 8, dtype="float32"))
        head = ops.cast(x[..., :8], "bfloat16")
        head_float = ops.cast(head, "float32")
        variance = ops.mean(ops.square(head_float), axis=-1, keepdims=True)
        expected = ops.cast(
            head_float * ops.rsqrt(variance + 0.01), "bfloat16"
        ) * ops.cast(norm.scale, "bfloat16")
        self.assertAllClose(norm(head), expected, atol=1e-5)

        self.assertEqual(keras.backend.standardize_dtype(cos.dtype), "float32")
        self.assertEqual(keras.backend.standardize_dtype(sin.dtype), "float32")

        output = block(x, cos, sin, frame_id)
        self.assertDTypeEqual(output, "bfloat16")
        output = ops.convert_to_numpy(ops.cast(output, "float32"))
        self.assertTrue(np.all(np.isfinite(output)))


def _copy_dense(layer, reference):
    layer.kernel.assign(reference.weight.T)
    if reference.bias is not None:
        layer.bias.assign(reference.bias)


def _copy_mlp(layer, reference):
    for name in ("gate_proj", "up_proj", "down_proj"):
        _copy_dense(getattr(layer, name), getattr(reference, name))


def _copy_merger(layer, downsample, reference):
    layer.downsample.kernel.assign(downsample.weight.permute(2, 3, 1, 0))
    layer.downsample.bias.assign(downsample.bias)
    _copy_dense(layer.proj, reference.proj)
    layer.post_projection_norm.gamma.assign(
        reference.post_projection_norm.weight
    )
    layer.post_projection_norm.beta.assign(reference.post_projection_norm.bias)
    _copy_mlp(layer.mlp, reference)


def _copy_vision_weights(encoder, reference):
    conv = reference.patch_embed.proj
    encoder.patch_embed.proj.kernel.assign(conv.weight.permute(2, 3, 4, 1, 0))
    encoder.patch_embed.proj.bias.assign(conv.bias)
    for layer, ref in zip(encoder.blocks, reference.blocks):
        layer.norm1.scale.assign(ref.norm1.weight)
        layer.norm2.scale.assign(ref.norm2.weight)
        layer.attn.q_norm.scale.assign(ref.attn.q_norm.weight)
        layer.attn.k_norm.scale.assign(ref.attn.k_norm.weight)
        _copy_dense(layer.attn.qkv, ref.attn.qkv)
        _copy_dense(layer.attn.proj, ref.attn.proj)
        _copy_mlp(layer.mlp, ref.mlp)
    encoder.post_layernorm.scale.assign(reference.post_layernorm.weight)
    _copy_merger(encoder.merger, reference.downsample, reference.merger)


class GlmOcrVisionPatchMergerTest(TestCase):
    def test_basics(self):
        self.run_layer_test(
            cls=GlmOcrVisionPatchMerger,
            init_kwargs={
                "hidden_size": 8,
                "out_hidden_size": 6,
                "intermediate_size": 18,
                "spatial_merge_size": 2,
            },
            input_data=ops.ones((2, 12, 8)),
            expected_output_shape=(2, 3, 6),
            expected_num_trainable_weights=8,
        )

        merger = GlmOcrVisionPatchMerger(8, 6, 18, 2)
        self.assertEqual(merger(keras.Input((None, 8))).shape, (None, None, 6))

    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_parity(self):
        torch.manual_seed(239)
        downsample = torch.nn.Conv2d(8, 6, 2, stride=2).eval()
        reference = HFGlmOcrVisionPatchMerger(6, 18, "silu").eval()
        windows = torch.randn(6, 2, 2, 8)
        inputs = windows.reshape(2, 12, 8)
        merger = GlmOcrVisionPatchMerger(8, 6, 18, 2)
        merger.build(inputs.shape)
        with torch.no_grad():
            _copy_merger(merger, downsample, reference)
            downsampled = downsample(windows.permute(0, 3, 1, 2))
            expected = reference(downsampled.reshape(2, 3, 6))
        self.assertAllClose(merger(inputs), expected, atol=_atol())


_ENCODER_KWARGS = {
    "depth": 2,
    "hidden_size": 32,
    "num_heads": 4,
    "intermediate_size": 48,
    "out_hidden_size": 16,
    "patch_size": 2,
    "layer_norm_epsilon": 1e-4,
    "rope_max_wavelength": 256.0,
}
_IMAGE_GRID = [[1, 2, 4], [1, 6, 2], [1, 4, 6]]


def _pixels(num_patches):
    rng = np.random.default_rng(239)
    return rng.normal(size=(1, num_patches, 2, 2, 2, 3)).astype("float32")


class GlmOcrVisionEncoderTest(TestCase):
    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_parity(self):
        kwargs = _ENCODER_KWARGS
        config = GlmOcrVisionConfig(
            depth=kwargs["depth"],
            hidden_size=kwargs["hidden_size"],
            num_heads=kwargs["num_heads"],
            intermediate_size=kwargs["intermediate_size"],
            out_hidden_size=kwargs["out_hidden_size"],
            patch_size=kwargs["patch_size"],
            rms_norm_eps=kwargs["layer_norm_epsilon"],
            rope_parameters={
                "rope_type": "axial",
                "rope_theta": kwargs["rope_max_wavelength"],
            },
            hidden_act="silu",
            attention_bias=True,
            attn_implementation="eager",
        )
        torch.manual_seed(239)
        reference = HFGlmOcrVisionModel(config).eval()
        encoder = GlmOcrVisionEncoder(**kwargs)
        patches = torch.randn(44, 3, 2, 2, 2)
        grid = torch.tensor(_IMAGE_GRID)
        with torch.no_grad():
            for param in reference.parameters():
                if param.ndim >= 2:
                    param.mul_(8)
            reference.merger.down_proj.weight.mul_(8)
            reference.post_layernorm.weight.uniform_(0.5, 1.5)
            expected = reference(
                patches.flatten(1), grid_thw=grid
            ).pooler_output

            _copy_vision_weights(encoder, reference)

        self.assertEqual(
            encoder.count_params(),
            sum(p.numel() for p in reference.parameters()),
        )
        self.assertGreater(expected.abs().max().item(), 1.0)
        actual = encoder(
            {
                "pixel_values": patches.permute(0, 2, 3, 4, 1)[None],
                "image_grid_thw": grid[None],
            }
        )
        self.assertAllClose(actual[0], expected, atol=_atol())

    def test_padded_batch_and_functional_trace(self):
        encoder = GlmOcrVisionEncoder(**_ENCODER_KWARGS)
        inputs = {
            "pixel_values": keras.Input((None, 2, 2, 2, 3)),
            "image_grid_thw": keras.Input((None, 3), dtype="int32"),
        }
        features = encoder(inputs)
        traced = keras.Model(inputs, features)
        rng = np.random.default_rng(239)
        patches = rng.normal(size=(2, 24, 2, 2, 2, 3)).astype("float32")
        patches[0, 20:] = 0
        grid = np.array(
            [_IMAGE_GRID[:2], [_IMAGE_GRID[2], [0, 0, 0]]], dtype="int32"
        )
        actual = traced({"pixel_values": patches, "image_grid_thw": grid})
        for i, (num_patches, num_images) in enumerate(((20, 2), (24, 1))):
            expected = encoder(
                {
                    "pixel_values": patches[i : i + 1, :num_patches],
                    "image_grid_thw": grid[i : i + 1, :num_images],
                }
            )
            self.assertGreater(
                np.max(np.abs(ops.convert_to_numpy(expected))), 0
            )
            self.assertAllClose(
                actual[i : i + 1, : num_patches // 4], expected, atol=_atol()
            )

    def test_empty_patches(self):
        encoder = GlmOcrVisionEncoder(**_ENCODER_KWARGS)
        output = encoder(
            {
                "pixel_values": np.zeros((2, 0, 2, 2, 2, 3), dtype="float32"),
                "image_grid_thw": np.zeros((2, 0, 3), dtype="int32"),
            }
        )
        self.assertEqual(output.shape, (2, 0, 16))

    def test_single_frame_matches_repeated_frames(self):
        encoder = GlmOcrVisionEncoder(**_ENCODER_KWARGS)
        grid = np.array([[[1, 4, 4]]], dtype="int32")
        still = _pixels(16)[:, :, :1]
        repeated = np.repeat(still, 2, axis=2)
        expected = encoder({"pixel_values": repeated, "image_grid_thw": grid})
        actual = encoder({"pixel_values": still, "image_grid_thw": grid})
        self.assertAllClose(actual, expected, atol=_atol())

    def test_frames_do_not_attend_across_each_other(self):
        encoder = GlmOcrVisionEncoder(**_ENCODER_KWARGS)
        grid = np.array([[[2, 4, 4]]], dtype="int32")
        pixels = _pixels(32)
        changed = pixels.copy()
        changed[:, 16:] += 1.0
        base = encoder({"pixel_values": pixels, "image_grid_thw": grid})
        other = encoder({"pixel_values": changed, "image_grid_thw": grid})
        self.assertAllClose(base[:, :4], other[:, :4], atol=_atol())
        self.assertNotAllClose(base[:, 4:], other[:, 4:])

    def test_predict_with_varying_patch_counts(self):
        encoder = GlmOcrVisionEncoder(**_ENCODER_KWARGS)
        for grid in ([[1, 4, 4]], [[1, 4, 4], [1, 2, 4]], [[2, 4, 6]]):
            grid = np.array([grid], dtype="int32")
            inputs = {
                "pixel_values": _pixels(int(np.prod(grid, axis=-1).sum())),
                "image_grid_thw": grid,
            }
            self.assertAllClose(
                encoder.predict(inputs, verbose=0),
                encoder(inputs),
                atol=_atol(),
            )

    def test_invalid_head_size(self):
        for num_heads in (3, 8):
            with self.assertRaisesRegex(
                ValueError, "whole number divisible by 4"
            ):
                GlmOcrVisionEncoder(
                    **{
                        **_ENCODER_KWARGS,
                        "hidden_size": 16,
                        "num_heads": num_heads,
                    }
                )

    def test_config_round_trip(self):
        policy = keras.dtype_policies.get("mixed_bfloat16")
        previous_policy = keras.config.dtype_policy()
        try:
            keras.config.set_dtype_policy(policy)
            encoder = GlmOcrVisionEncoder(**_ENCODER_KWARGS)
        finally:
            keras.config.set_dtype_policy(previous_policy)

        self.run_serialization_test(encoder)
        config = encoder.get_config()
        for name, value in _ENCODER_KWARGS.items():
            self.assertEqual(config[name], value)
        self.assertEqual(encoder.dtype_policy.name, "mixed_bfloat16")
        self.assertEqual(encoder.merger.compute_dtype, "bfloat16")
        self.assertEqual(encoder.get_layer("rotary").compute_dtype, "float32")
        self.assertEqual(
            encoder.get_layer("token_layout").compute_dtype, "float32"
        )

    @pytest.mark.large
    def test_saved_model(self):
        policy = keras.dtype_policies.get("mixed_bfloat16")
        self.run_model_saving_test(
            cls=GlmOcrVisionEncoder,
            init_kwargs={**_ENCODER_KWARGS, "dtype": policy},
            input_data={
                "pixel_values": _pixels(8),
                "image_grid_thw": np.array([_IMAGE_GRID[:1]], dtype="int32"),
            },
            atol=1e-5,
        )
