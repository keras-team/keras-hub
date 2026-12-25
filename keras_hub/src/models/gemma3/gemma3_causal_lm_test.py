import copy
import os

import keras
import numpy as np
import pytest
from absl.testing import parameterized
from keras import ops

from keras_hub.src.models.gemma3.gemma3_backbone import Gemma3Backbone
from keras_hub.src.models.gemma3.gemma3_causal_lm import Gemma3CausalLM
from keras_hub.src.models.gemma3.gemma3_causal_lm_preprocessor import (
    Gemma3CausalLMPreprocessor,
)
from keras_hub.src.models.gemma3.gemma3_image_converter import (
    Gemma3ImageConverter,
)
from keras_hub.src.models.gemma3.gemma3_tokenizer import Gemma3Tokenizer
from keras_hub.src.models.gemma3.gemma3_vision_encoder import (
    Gemma3VisionEncoder,
)
from keras_hub.src.tests.mocks.mock_attention import assert_fused_attention_used
from keras_hub.src.tests.mocks.mock_attention import patch_dot_product_attention
from keras_hub.src.tests.mocks.mock_gemma3_tokenizer import MockGemma3Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import fused_attention_op_available
from keras_hub.src.utils.keras_utils import gpu_supports_fused_attention_op
from keras_hub.src.utils.tensor_utils import tf


@pytest.mark.requires_tf
class Gemma3CausalLMTest(TestCase, parameterized.TestCase):
    def setUp(self):
        self.tokenizer = MockGemma3Tokenizer()

        # === Text model ===
        self.text_preprocessor = Gemma3CausalLMPreprocessor(
            image_converter=None,
            tokenizer=self.tokenizer,
            sequence_length=20,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )

        text_backbone_init_kwargs = {
            # vocabulary
            "vocabulary_size": (
                self.text_preprocessor.tokenizer.vocabulary_size()
            ),
            # image
            "image_size": 16,
            # model
            "num_layers": 6,
            "num_query_heads": 2,
            "num_key_value_heads": 1,
            "hidden_dim": 8,
            "intermediate_dim": 16,
            "head_dim": 4,
            # other model args
            "query_head_dim_normalize": True,
            "use_query_key_norm": True,
            "use_post_ffw_norm": True,
            "use_post_attention_norm": True,
            "final_logit_soft_cap": None,
            "attention_logit_soft_cap": None,
            "use_sliding_window_attention": True,
            "sliding_window_size": 1024,
            "vision_encoder": None,
        }

        self.text_backbone = Gemma3Backbone(**text_backbone_init_kwargs)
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

        # === Vision + Text model
        self.image_converter = Gemma3ImageConverter(
            image_size=(16, 16),
        )
        self.preprocessor = Gemma3CausalLMPreprocessor(
            image_converter=self.image_converter,
            tokenizer=self.tokenizer,
            sequence_length=20,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=4,
        )

        vision_encoder = Gemma3VisionEncoder(
            image_size=16,
            patch_size=4,
            pool_size=2,
            num_layers=2,
            num_heads=2,
            hidden_dim=8,
            intermediate_dim=16,
            output_dim=8,
        )
        backbone_init_kwargs = copy.deepcopy(text_backbone_init_kwargs)
        backbone_init_kwargs["vision_encoder"] = vision_encoder
        self.backbone = Gemma3Backbone(**backbone_init_kwargs)
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }

        self.train_data = (
            {
                "prompts": tf.constant(
                    [
                        "the quick brown fox <start_of_image>",
                        "the quick brown fox",
                    ]
                ),
                "responses": tf.constant(
                    ["the earth is round", "the earth is round"]
                ),
                "images": tf.ragged.constant([[np.ones((8, 8, 3))], []]),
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
        elif modality_type == "text_only":
            init_kwargs = self.text_init_kwargs
            train_data = self.text_train_data

        self.run_task_test(
            cls=Gemma3CausalLM,
            init_kwargs=init_kwargs,
            train_data=train_data,
            expected_output_shape=(2, 20, 17),
        )

    def test_text_flash_attention_call(self):
        if (
            keras.config.backend() != "jax"
            or not fused_attention_op_available()
            or not gpu_supports_fused_attention_op()
        ):
            self.skipTest("`flash_attention` testing requires the JAX backend.")

        with patch_dot_product_attention() as mock_func:
            causal_lm = Gemma3CausalLM(**self.text_init_kwargs)
            causal_lm.generate("the quick brown fox")
            assert_fused_attention_used(mock_func)

    def test_text_early_stopping(self):
        self.run_early_stopping_test(
            cls=Gemma3CausalLM,
            init_kwargs=self.text_init_kwargs,
            prompt=["the quick brown fox", "the quick"],
        )

    def test_text_multitoken_stopping(self):
        self.run_early_stopping_test(
            cls=Gemma3CausalLM,
            init_kwargs=self.text_init_kwargs,
            prompt=["the quick brown fox", "the quick"],
            stop_token_ids=(3,),
        )

    def test_text_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=Gemma3CausalLM,
            init_kwargs=self.text_init_kwargs,
            prompt="the quick brown fox",
        )

    def test_text_generate_without_preprocessor(self):
        prompt_ids = self.text_preprocessor.generate_preprocess(
            ["the quick brown fox", "the quick"]
        )
        causal_lm = Gemma3CausalLM(
            preprocessor=None,
            backbone=self.text_backbone,
        )
        outputs = causal_lm.generate(prompt_ids, stop_token_ids=None)
        self.assertEqual(set(outputs.keys()), {"token_ids", "padding_mask"})
        self.assertEqual(
            outputs["token_ids"].shape, prompt_ids["token_ids"].shape
        )
        self.assertAllEqual(
            outputs["token_ids"][0, :5], prompt_ids["token_ids"][0, :5]
        )
        self.assertAllEqual(
            outputs["token_ids"][1, :3], prompt_ids["token_ids"][1, :3]
        )
        self.assertAllEqual(
            outputs["padding_mask"],
            ops.ones_like(outputs["token_ids"], dtype="bool"),
        )

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_from_preset_with_legacy_is_vision_model(self, modality_type):
        # Some uploaded presets (e.g. MedGemma) were saved with a non-standard
        # `is_vision_model` tokenizer key instead of `has_vision_tokens`.
        tokenizer = Gemma3Tokenizer(
            proto=os.path.join(
                self.get_test_data_dir(), "gemma3_test_vocab.spm"
            )
        )
        if modality_type == "text_and_vision":
            backbone, image_converter = self.backbone, self.image_converter
        else:
            backbone, image_converter = self.text_backbone, None
        backbone_config = backbone.get_config()
        backbone_config["vocabulary_size"] = tokenizer.vocabulary_size()
        preprocessor = Gemma3CausalLMPreprocessor(
            tokenizer=tokenizer,
            image_converter=image_converter,
            sequence_length=20,
            max_images_per_prompt=0 if image_converter is None else 2,
            num_vision_tokens_per_image=0 if image_converter is None else 4,
        )
        causal_lm = Gemma3CausalLM(
            backbone=Gemma3Backbone.from_config(backbone_config),
            preprocessor=preprocessor,
        )

        preset_dir = self.get_temp_dir()
        causal_lm.save_to_preset(preset_dir)
        for filename in ("tokenizer.json", "preprocessor.json", "task.json"):
            path = os.path.join(preset_dir, filename)
            with open(path) as f:
                content = f.read()
            self.assertIn('"has_vision_tokens"', content)
            with open(path, "w") as f:
                f.write(
                    content.replace('"has_vision_tokens"', '"is_vision_model"')
                )

        loaded_tokenizer = Gemma3Tokenizer.from_preset(preset_dir)
        self.assertTrue(loaded_tokenizer.has_vision_tokens)
        # An explicit `has_vision_tokens` overrides the saved key.
        override_tokenizer = Gemma3Tokenizer.from_preset(
            preset_dir, has_vision_tokens=False
        )
        self.assertFalse(override_tokenizer.has_vision_tokens)
        loaded_preprocessor = Gemma3CausalLMPreprocessor.from_preset(preset_dir)
        self.assertTrue(loaded_preprocessor.tokenizer.has_vision_tokens)
        loaded_lm = Gemma3CausalLM.from_preset(preset_dir)
        self.assertTrue(loaded_lm.preprocessor.tokenizer.has_vision_tokens)
        # Weights keep the float32 dtype they were saved with.
        for weight in loaded_lm.backbone.weights:
            self.assertEqual(weight.dtype, "float32")
        output = loaded_lm.generate("the quick", max_length=8)
        self.assertIsInstance(output, str)

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_saved_model(self, modality_type):
        if modality_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            input_data = self.input_data
        elif modality_type == "text_only":
            init_kwargs = self.text_init_kwargs
            input_data = self.text_input_data

        self.run_model_saving_test(
            cls=Gemma3CausalLM,
            init_kwargs=init_kwargs,
            input_data=input_data,
        )

    def test_litert_export(self):
        """Test LiteRT export for Gemma3CausalLM with small test model."""
        # Use the small text-only model for fast testing
        model = Gemma3CausalLM(**self.text_init_kwargs)

        # Test with text input data
        input_data = self.text_input_data.copy()
        # Convert boolean padding_mask to int32 for LiteRT compatibility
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
        """Test LiteRT export for multimodal Gemma3CausalLM with small test
        model."""
        # Use the small multimodal model for testing
        model = Gemma3CausalLM(**self.init_kwargs)

        # Test with multimodal input data
        input_data = self.input_data.copy()
        # Convert boolean padding_mask to int32 for LiteRT compatibility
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
        for preset in Gemma3CausalLM.presets:
            self.run_preset_test(
                cls=Gemma3CausalLM,
                preset=preset,
                input_data=self.text_input_data,
            )
