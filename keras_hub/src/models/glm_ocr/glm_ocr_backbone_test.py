import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.glm_ocr.glm_ocr_decoder_test import _copy_weights
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionEncoder,
)
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder_test import (
    _copy_vision_weights,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu

try:
    import torch
    from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrConfig
    from transformers.models.glm_ocr.configuration_glm_ocr import (
        GlmOcrTextConfig,
    )
    from transformers.models.glm_ocr.configuration_glm_ocr import (
        GlmOcrVisionConfig,
    )
    from transformers.models.glm_ocr.modeling_glm_ocr import (
        GlmOcrForConditionalGeneration,
    )
except ImportError:
    torch = None


def _atol():
    # GPUs run float32 matmuls in TF32. The shared Qwen3-VL layers drift by up
    # to 2.7e-3 on A100.
    return 5e-3 if running_on_gpu() else 1e-5


_TEXT_KWARGS = {
    "vocabulary_size": 32,
    "num_layers": 2,
    "num_query_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "hidden_dim": 16,
    "intermediate_dim": 32,
    "mrope_section": (2, 3, 3),
}
_VISION_KWARGS = {
    "depth": 2,
    "hidden_size": 32,
    "num_heads": 4,
    "intermediate_size": 48,
    "out_hidden_size": 16,
    "patch_size": 2,
    "layer_norm_epsilon": 0.01,
}


class GlmOcrBackboneTest(TestCase):
    def setUp(self):
        super().setUp()
        self.text_inputs = {
            "token_ids": np.array(
                [[1, 31, 31, 31, 31, 2, 3], [4, 5, 31, 31, 6, 0, 0]],
                dtype="int32",
            ),
            "padding_mask": np.array(
                [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]],
                dtype="int32",
            ),
        }
        self.init_kwargs = {
            **_TEXT_KWARGS,
            "vision_encoder": GlmOcrVisionEncoder(**_VISION_KWARGS),
        }
        patches = np.random.default_rng(239).normal(size=(2, 16, 2, 2, 2, 3))
        patches = patches.astype("float32")
        patches[1, 8:] = 0
        self.input_data = {
            **self.text_inputs,
            "pixel_values": patches,
            "image_grid_thw": np.array([[[1, 4, 4]], [[1, 2, 4]]], "int32"),
            # Padded feature rows go to masked text positions.
            "vision_indices": np.array([[1, 2, 3, 4], [2, 3, 5, 6]], "int32"),
        }

    def test_text_backbone_basics(self):
        self.run_backbone_test(
            cls=GlmOcrBackbone,
            init_kwargs=_TEXT_KWARGS,
            input_data=self.text_inputs,
            expected_output_shape=(2, 7, 16),
        )

    def test_multimodal_backbone_basics(self):
        self.run_backbone_test(
            cls=GlmOcrBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, 7, 16),
            # The vision position layers always run in float32.
            # `test_mixed_bfloat16_forward` covers mixed precision.
            run_mixed_precision_check=False,
            variable_length_data=[
                {
                    **self.input_data,
                    **{
                        key: np.pad(value, ((0, 0), (0, 1)))
                        for key, value in self.text_inputs.items()
                    },
                }
            ],
        )

    def test_mixed_bfloat16_forward(self):
        previous = keras.mixed_precision.global_policy()
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
        try:
            for vision_dtype, vision_compute_dtype in [
                ("float32", "float32"),
                ("mixed_bfloat16", "bfloat16"),
            ]:
                vision_encoder = GlmOcrVisionEncoder(
                    **_VISION_KWARGS, dtype=vision_dtype
                )
                self.assertEqual(
                    vision_encoder.compute_dtype, vision_compute_dtype
                )
                backbone = GlmOcrBackbone(
                    **_TEXT_KWARGS, vision_encoder=vision_encoder
                )
                self.assertEqual(backbone.compute_dtype, "bfloat16")
                output = backbone(self.input_data)
                self.assertDTypeEqual(output, "bfloat16")
                output = ops.convert_to_numpy(ops.cast(output, "float32"))
                self.assertTrue(np.all(np.isfinite(output)))
        finally:
            keras.mixed_precision.set_global_policy(previous)

    def test_empty_batch(self):
        model = GlmOcrBackbone(**_TEXT_KWARGS)
        output = model({k: v[:0] for k, v in self.text_inputs.items()})
        self.assertEqual(tuple(output.shape), (0, 7, 16))

    def test_position_ids_change_output(self):
        model = GlmOcrBackbone(**_TEXT_KWARGS)
        # Default weights are small enough to make attention near uniform.
        rng = np.random.RandomState(0)
        model.set_weights([rng.randn(*w.shape) for w in model.get_weights()])
        position_ids = np.tile(np.arange(7, dtype="int32")[:, None], (2, 1, 3))
        shifted = position_ids.copy()
        shifted[:, :, 1] *= 2
        base = model({**self.text_inputs, "position_ids": position_ids})
        out = model({**self.text_inputs, "position_ids": shifted})
        base, out = ops.convert_to_numpy(base), ops.convert_to_numpy(out)
        self.assertGreater(np.abs(base - out).max(), 1e-6)

    def test_single_frame_pixels_match_repeated_frames(self):
        model = GlmOcrBackbone(**self.init_kwargs)
        still = dict(self.input_data)
        still["pixel_values"] = self.input_data["pixel_values"][:, :, :1]
        repeated = dict(self.input_data)
        repeated["pixel_values"] = np.repeat(still["pixel_values"], 2, axis=2)
        # A still frame sums the patch kernel over time before the matmul.
        self.assertAllClose(model(still), model(repeated), atol=_atol())

    def test_num_parameters(self):
        model = GlmOcrBackbone(**self.init_kwargs)
        self.assertEqual(model.count_params(), 30880)

    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_parity(self):
        config = GlmOcrConfig(
            image_token_id=31,
            text_config=GlmOcrTextConfig(
                vocab_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                hidden_size=16,
                intermediate_size=32,
                pad_token_id=0,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                },
            ),
            vision_config=GlmOcrVisionConfig(
                depth=2,
                hidden_size=32,
                num_heads=4,
                intermediate_size=48,
                out_hidden_size=16,
                patch_size=2,
                rms_norm_eps=0.01,
                hidden_act="silu",
                attention_bias=True,
            ),
            attn_implementation="eager",
        )
        torch.manual_seed(239)
        hf_model = GlmOcrForConditionalGeneration(config).eval()
        reference = hf_model.model
        model = GlmOcrBackbone(**self.init_kwargs)
        token_ids = torch.tensor(
            self.text_inputs["token_ids"], dtype=torch.long
        )
        mask = torch.tensor(self.text_inputs["padding_mask"])
        grid = torch.tensor(self.input_data["image_grid_thw"][:, 0])
        patches = torch.tensor(self.input_data["pixel_values"])
        patches = torch.cat((patches[0], patches[1, :8]))
        patches = patches.permute(0, 4, 1, 2, 3).flatten(1)
        position_ids, _ = reference.get_rope_index(
            token_ids,
            mm_token_type_ids=(token_ids == 31).int(),
            image_grid_thw=grid,
            attention_mask=mask,
        )

        with torch.no_grad():
            _copy_vision_weights(model.vision_encoder, reference.visual)
            text = reference.language_model
            model.token_embedding.embeddings.assign(text.embed_tokens.weight)
            for layer, hf_layer in zip(model.transformer_layers, text.layers):
                _copy_weights(layer, hf_layer)
            model.layer_norm.scale.assign(text.norm.weight)
            expected = reference(
                input_ids=token_ids,
                attention_mask=mask,
                position_ids=position_ids,
                pixel_values=patches,
                image_grid_thw=grid,
                use_cache=False,
            ).last_hidden_state

        self.assertEqual(
            model.count_params(),
            sum(weight.numel() for weight in hf_model.parameters()),
        )
        actual = model(
            {**self.input_data, "position_ids": position_ids.permute(1, 2, 0)}
        )
        valid = self.text_inputs["padding_mask"].astype(bool)
        actual = ops.convert_to_numpy(actual)[valid]
        expected = ops.convert_to_numpy(expected)[valid]
        self.assertAllClose(actual, expected, atol=_atol(), rtol=0)

    def test_text_only_call_on_multimodal_backbone(self):
        model = GlmOcrBackbone(**self.init_kwargs)
        text_model = GlmOcrBackbone(**_TEXT_KWARGS)
        for layer in text_model.layers:
            if layer.weights:
                layer.set_weights(model.get_layer(layer.name).get_weights())
        self.assertAllClose(
            model(self.text_inputs), text_model(self.text_inputs), atol=1e-5
        )

    def test_bfloat16_preset_reloads_in_float32(self):
        model = GlmOcrBackbone(
            **_TEXT_KWARGS,
            vision_encoder=GlmOcrVisionEncoder(
                **_VISION_KWARGS, dtype="bfloat16"
            ),
            dtype="bfloat16",
        )
        preset_dir = self.get_temp_dir()
        model.save_to_preset(preset_dir)
        revived = GlmOcrBackbone.from_preset(preset_dir, dtype="float32")
        self.assertEqual(revived.compute_dtype, "float32")
        self.assertEqual(revived.vision_encoder.compute_dtype, "float32")
        expected = GlmOcrBackbone(**self.init_kwargs)
        expected.set_weights(model.get_weights())
        self.assertAllClose(
            revived(self.input_data), expected(self.input_data), atol=1e-5
        )

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=GlmOcrBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            atol=1e-5,
        )
