import copy
import os
from unittest.mock import patch

import keras
import numpy as np
import pytest
from absl.testing import parameterized
from keras import ops

from keras_hub.src.models.gemma4.gemma4_audio_converter import (
    Gemma4AudioConverter,
)
from keras_hub.src.models.gemma4.gemma4_audio_encoder import Gemma4AudioEncoder
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.models.gemma4.gemma4_causal_lm import Gemma4CausalLM
from keras_hub.src.models.gemma4.gemma4_causal_lm_preprocessor import (
    Gemma4CausalLMPreprocessor,
)
from keras_hub.src.models.gemma4.gemma4_image_converter import (
    Gemma4ImageConverter,
)
from keras_hub.src.models.gemma4.gemma4_vision_encoder import (
    Gemma4VisionEncoder,
)
from keras_hub.src.tests.mocks.mock_attention import assert_fused_attention_used
from keras_hub.src.tests.mocks.mock_attention import patch_dot_product_attention
from keras_hub.src.tests.mocks.mock_gemma4_tokenizer import MockGemma4Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import fused_attention_op_available
from keras_hub.src.utils.keras_utils import gpu_supports_fused_attention_op
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.tensor_utils import tf


@pytest.mark.requires_tf
class Gemma4CausalLMTest(TestCase, parameterized.TestCase):
    def setUp(self):
        self.tokenizer = MockGemma4Tokenizer()

        # === Text model ===
        self.text_preprocessor = Gemma4CausalLMPreprocessor(
            image_converter=None,
            tokenizer=self.tokenizer,
            sequence_length=20,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )

        text_backbone_init_kwargs = {
            "vocabulary_size": (
                self.text_preprocessor.tokenizer.vocabulary_size()
            ),
            "image_size": 16,
            "num_layers": 6,
            "num_query_heads": 2,
            "num_key_value_heads": 1,
            "hidden_dim": 8,
            "intermediate_dim": 16,
            "head_dim": 4,
            "use_sliding_window_attention": True,
            "sliding_window_size": 16,
            "attention_logit_soft_cap": None,
            "final_logit_soft_cap": None,
            "vision_encoder": None,
        }

        self.text_backbone = Gemma4Backbone(**text_backbone_init_kwargs)
        self.text_init_kwargs = {
            "preprocessor": self.text_preprocessor,
            "backbone": self.text_backbone,
        }
        self.text_train_data = (
            {
                "prompts": ["the quick brown fox", "the quick brown fox"],
                "responses": ["the earth is round", "the earth is round"],
            },
        )
        self.text_input_data = self.text_preprocessor(*self.text_train_data)[0]

        # === Multimodal model (Vision + Audio + Text) ===

        self.image_converter = Gemma4ImageConverter(
            image_size=(16, 16),
            patch_size=4,
        )
        self.mock_audio_converter = Gemma4AudioConverter(
            num_mels=8,
            num_fft_bins=8,
            frame_length=8,
            max_audio_length=1,
            stride=2,
            sampling_rate=100,
        )
        self.preprocessor = Gemma4CausalLMPreprocessor(
            image_converter=self.image_converter,
            audio_converter=self.mock_audio_converter,
            tokenizer=self.tokenizer,
            sequence_length=20,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=4,
            audio_input_feat_size=8,
        )

        vision_encoder = Gemma4VisionEncoder(
            image_size=16,
            patch_size=4,
            pool_size=2,
            num_layers=2,
            num_heads=2,
            head_dim=4,
            num_key_value_heads=2,
            hidden_dim=8,
            intermediate_dim=16,
            output_dim=8,
        )
        mock_audio_encoder = Gemma4AudioEncoder(
            input_feat_size=8,
            hidden_size=8,
            num_heads=2,
            num_layers=2,
            output_dim=8,
        )
        backbone_init_kwargs = copy.deepcopy(text_backbone_init_kwargs)
        backbone_init_kwargs["vision_encoder"] = vision_encoder
        backbone_init_kwargs["audio_encoder"] = mock_audio_encoder
        self.backbone = Gemma4Backbone(**backbone_init_kwargs)
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }

        self.train_data = (
            {
                "prompts": tf.constant(
                    [
                        "the quick brown fox <|image> <|audio|>",
                        "the quick brown fox <|audio|>",
                    ]
                ),
                "responses": tf.constant(
                    ["the earth is round", "the earth is round"]
                ),
                "pixel_values": tf.constant(
                    np.ones([2, 2, 16, 3 * 4 * 4], dtype="float32")
                ),
                "pixel_position_ids": tf.constant(
                    np.ones([2, 2, 16, 2], dtype="int32")
                ),
                "audio_mel": tf.constant(
                    np.ones((2, 1, 50, 8), dtype="float32")
                ),
                "audio_mel_mask": tf.constant(
                    np.ones((2, 1, 50), dtype="int32")
                ),
            },
        )
        self.input_data = self.preprocessor(*self.train_data)[0]

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_causal_lm_basics(self, modality_type):
        if modality_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            train_data = self.train_data
        else:
            init_kwargs = self.text_init_kwargs
            train_data = self.text_train_data

        self.run_task_test(
            cls=Gemma4CausalLM,
            init_kwargs=init_kwargs,
            train_data=train_data,
            expected_output_shape=(2, 20, self.tokenizer.vocabulary_size()),
        )

    @parameterized.named_parameters(
        ("backbone_and_task_cap", True), ("task_cap_only", False)
    )
    def test_final_logit_soft_cap_applied_once(self, backbone_has_cap):
        cap = 2.0
        # The model's matmul runs under TF32 on GPU.
        tol = 5e-3 if running_on_gpu() else 1e-5
        backbone_kwargs = copy.deepcopy(self.text_backbone.get_config())
        backbone_kwargs["final_logit_soft_cap"] = (
            cap if backbone_has_cap else None
        )
        backbone = Gemma4Backbone.from_config(backbone_kwargs)
        # The deprecated `final_logit_cap` is passed positionally, as callers
        # written before the deprecation may do.
        if backbone_has_cap:
            # Official presets store the cap in both `config.json` and
            # `task.json`. It must still only be applied once.
            causal_lm = Gemma4CausalLM(None, backbone, cap)
        else:
            # Older models may set the cap only on the task. It is moved to
            # the backbone, so it is applied once and saved there.
            with self.assertWarnsRegex(UserWarning, "final_logit_cap"):
                causal_lm = Gemma4CausalLM(None, backbone, cap)
        self.assertNotIn("final_logit_cap", causal_lm.get_config())
        self.assertEqual(backbone.get_config()["final_logit_soft_cap"], cap)

        # Scale embeddings so raw logits reliably exceed `cap`, keeping the
        # single-cap vs double-cap separation well above 0.1 across all seeds.
        backbone.token_embedding.embeddings.assign(
            backbone.token_embedding.embeddings * 2.0
        )
        embeddings = ops.convert_to_numpy(backbone.token_embedding.embeddings)

        def capped_once(hidden_states):
            raw = ops.convert_to_numpy(hidden_states) @ embeddings.T
            once = cap * np.tanh(raw / cap)
            twice = cap * np.tanh(np.tanh(raw / cap))
            # Make sure raw logits are large enough to tell the two apart.
            self.assertGreater(np.max(np.abs(once - twice)), 0.1)
            return once

        # Functional model, used by `fit()`, `predict()` and `evaluate()`.
        input_data = self.text_input_data
        logits = causal_lm(input_data)
        self.assertAllClose(
            logits, capped_once(backbone(input_data)), atol=tol, rtol=tol
        )

        # Cached forward pass, used by `generate()`.
        token_ids = input_data["token_ids"]
        batch_size, max_length = ops.shape(token_ids)
        cache = ops.zeros(
            (
                batch_size,
                backbone.num_layers,
                2,
                max_length,
                backbone.num_key_value_heads,
                backbone.head_dim,
            )
        )
        logits, hidden_states, _ = causal_lm.call_with_cache(
            token_ids=token_ids,
            cache=cache,
            cache_update_index=0,
            padding_mask=input_data["padding_mask"],
        )
        self.assertAllClose(
            logits, capped_once(hidden_states), atol=tol, rtol=tol
        )

    def test_final_logit_cap_mismatch_raises(self):
        backbone_kwargs = copy.deepcopy(self.text_backbone.get_config())
        backbone_kwargs["final_logit_soft_cap"] = 2.0
        backbone = Gemma4Backbone.from_config(backbone_kwargs)
        with self.assertRaisesRegex(ValueError, "from_preset"):
            Gemma4CausalLM(
                preprocessor=None, backbone=backbone, final_logit_cap=30.0
            )

    def test_text_flash_attention_call(self):
        if (
            keras.config.backend() != "jax"
            or not fused_attention_op_available()
            or not gpu_supports_fused_attention_op()
        ):
            self.skipTest("`flash_attention` testing requires the JAX backend.")

        with patch_dot_product_attention() as mock_func:
            causal_lm = Gemma4CausalLM(**self.text_init_kwargs)
            causal_lm.generate("the quick brown fox")
            assert_fused_attention_used(mock_func)

    def test_text_early_stopping(self):
        causal_lm = Gemma4CausalLM(**self.text_init_kwargs)
        call_with_cache = causal_lm.call_with_cache

        def wrapper(*args, **kwargs):
            """Modify output logits to always favour end_token_id."""
            logits, hidden_states, cache = call_with_cache(*args, **kwargs)
            index = self.text_preprocessor.tokenizer.end_token_id
            update = ops.ones_like(logits)[:, :, index] * 1.0e9
            update = ops.expand_dims(update, axis=-1)
            logits = ops.slice_update(logits, (0, 0, index), update)
            return logits, hidden_states, cache

        with patch.object(causal_lm, "call_with_cache", wraps=wrapper):
            prompt = ["the quick brown fox", "the quick"]
            output = causal_lm.generate(prompt)
            self.assertEqual(prompt, output)

    def test_text_multitoken_stopping(self):
        causal_lm = Gemma4CausalLM(**self.text_init_kwargs)
        call_with_cache = causal_lm.call_with_cache

        def wrapper(*args, **kwargs):
            """Modify output logits to always favour end_token_id."""
            logits, hidden_states, cache = call_with_cache(*args, **kwargs)
            index = self.text_preprocessor.tokenizer.end_token_id
            update = ops.ones_like(logits)[:, :, index] * 1.0e9
            update = ops.expand_dims(update, axis=-1)
            logits = ops.slice_update(logits, (0, 0, index), update)
            return logits, hidden_states, cache

        with patch.object(causal_lm, "call_with_cache", wraps=wrapper):
            prompt = ["the quick brown fox", "the quick"]
            output = causal_lm.generate(prompt, stop_token_ids=(3,))
            self.assertEqual(prompt, output)

    def test_text_generate_compilation(self):
        causal_lm = Gemma4CausalLM(**self.text_init_kwargs)
        # Assert we do not recompile with successive calls.
        causal_lm.generate("the quick brown fox")
        first_fn = causal_lm.generate_function
        causal_lm.generate("the quick brown fox")
        second_fn = causal_lm.generate_function
        self.assertEqual(first_fn, second_fn)
        # Assert we do recompile after compile is called.
        causal_lm.compile(sampler="greedy")
        self.assertIsNone(causal_lm.generate_function)

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_saved_model(self, modality_type):
        if modality_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            input_data = self.input_data
        else:
            init_kwargs = self.text_init_kwargs
            input_data = self.text_input_data

        model = Gemma4CausalLM(**init_kwargs)
        model_output = model(input_data)

        path = os.path.join(self.get_temp_dir(), "model.weights.h5")
        model.save_weights(path)

        restored_model = Gemma4CausalLM(**init_kwargs)
        # Call restored model to build it!
        _ = restored_model(input_data)

        restored_model.load_weights(path)

        # Check weights.
        self.assertEqual(len(model.weights), len(restored_model.weights))
        weights = model.get_weights()
        restored_weights = restored_model.get_weights()
        for w1, w2 in zip(weights, restored_weights):
            self.assertAllClose(w1, w2, atol=1e-5, rtol=1e-5)

        # Check output.
        restored_output = restored_model(input_data)
        self.assertAllClose(model_output, restored_output, atol=1e-5, rtol=1e-5)

    def test_litert_export(self):
        """Test LiteRT export for Gemma4CausalLM with small text model."""
        model = Gemma4CausalLM(**self.text_init_kwargs)

        input_data = self.text_input_data.copy()
        if "padding_mask" in input_data:
            input_data["padding_mask"] = ops.cast(
                input_data["padding_mask"], "int32"
            )

        expected_output_shape = (
            2,
            20,
            self.text_preprocessor.tokenizer.vocabulary_size(),
        )

        self.run_litert_export_test(
            model=model,
            input_data=input_data,
            expected_output_shape=expected_output_shape,
            comparison_mode="statistical",
            output_thresholds={"*": {"max": 1e-2, "mean": 1e-4}},
        )

    @pytest.mark.large
    def test_litert_export_multimodal(self):
        """Test LiteRT export for multimodal Gemma4CausalLM."""
        model = Gemma4CausalLM(**self.init_kwargs)

        input_data = self.input_data.copy()
        if "padding_mask" in input_data:
            input_data["padding_mask"] = ops.cast(
                input_data["padding_mask"], "int32"
            )

        expected_output_shape = (
            2,
            20,
            self.preprocessor.tokenizer.vocabulary_size(),
        )

        self.run_litert_export_test(
            model=model,
            input_data=input_data,
            expected_output_shape=expected_output_shape,
            comparison_mode="statistical",
            output_thresholds={"*": {"max": 1e-2, "mean": 1e-4}},
        )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in Gemma4CausalLM.presets:
            self.run_preset_test(
                cls=Gemma4CausalLM,
                preset=preset,
                input_data=self.text_input_data,
            )
