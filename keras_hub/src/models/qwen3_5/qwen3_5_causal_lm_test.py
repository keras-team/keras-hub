import numpy as np
import pytest

from keras_hub.src.models.qwen3_5.qwen3_5_backbone import Qwen3_5Backbone
from keras_hub.src.models.qwen3_5.qwen3_5_causal_lm import Qwen3_5CausalLM
from keras_hub.src.models.qwen3_5.qwen3_5_causal_lm_preprocessor import (
    Qwen3_5CausalLMPreprocessor,
)
from keras_hub.src.models.qwen3_5.qwen3_5_image_converter import (
    Qwen3_5ImageConverter,
)
from keras_hub.src.models.qwen3_5.qwen3_5_tokenizer import Qwen3_5Tokenizer
from keras_hub.src.models.qwen3_5.qwen3_5_vision_encoder import (
    Qwen3_5VisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase


class Qwen3_5CausalLMTest(TestCase):
    def setUp(self):
        self.merges = ["\u0120 a", "\u0120 t", "\u0120 i", "\u0120 b", "a i"]
        self.merges += ["p l", "n e", "\u0120a t", "p o", "r t", "\u0120t h"]
        self.merges += ["ai r", "pl a", "po rt", "\u0120ai r", "\u0120a i"]
        self.merges += ["pla ne"]
        self.vocab = []
        for merge in self.merges:
            a, b = merge.split(" ")
            self.vocab.extend([a, b, a + b])
        self.vocab += ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
        self.vocab += ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
        self.vocab += ["<|video_pad|>", "!"]
        self.vocab = sorted(set(self.vocab))  # Remove duplicates
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        self.preprocessor = Qwen3_5CausalLMPreprocessor(
            Qwen3_5Tokenizer(vocabulary=self.vocab, merges=self.merges),
            sequence_length=7,
        )
        self.backbone = Qwen3_5Backbone(
            vocabulary_size=self.preprocessor.tokenizer.vocabulary_size(),
            num_layers=4,
            num_query_heads=4,
            num_key_value_heads=2,
            hidden_dim=8,
            head_dim=8,
            intermediate_dim=16,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            partial_rotary_factor=0.25,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=4,
        )
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }
        self.train_data = ([" airplane at airport", " airplane at airport"],)
        self.input_data = self.preprocessor(*self.train_data)[0]

    def test_causal_lm_basics(self):
        self.run_task_test(
            cls=Qwen3_5CausalLM,
            init_kwargs=self.init_kwargs,
            train_data=self.train_data,
            expected_output_shape=(2, 7, 37),
        )

    def test_generate(self):
        self.run_generate_test(
            cls=Qwen3_5CausalLM,
            init_kwargs=self.init_kwargs,
            prompt=" airplane at airport",
        )

    def test_generate_strip_prompt(self):
        causal_lm = Qwen3_5CausalLM(**self.init_kwargs)
        prompt = " airplane at airport"
        output = causal_lm.generate(prompt, strip_prompt=True)
        self.assertFalse(output.startswith(prompt))

    def test_early_stopping(self):
        self.run_early_stopping_test(
            cls=Qwen3_5CausalLM,
            init_kwargs=self.init_kwargs,
            prompt=[" airplane at airport", " airplane"],
        )

    def test_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=Qwen3_5CausalLM,
            init_kwargs=self.init_kwargs,
            prompt=" airplane at airport",
        )

    def get_multimodal_init_kwargs(self):
        preprocessor = Qwen3_5CausalLMPreprocessor(
            Qwen3_5Tokenizer(vocabulary=self.vocab, merges=self.merges),
            image_converter=Qwen3_5ImageConverter(
                patch_size=4, min_pixels=8 * 8, max_pixels=16 * 16
            ),
            sequence_length=16,
        )
        vision_encoder = Qwen3_5VisionEncoder(
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=4,
            spatial_merge_size=2,
            out_hidden_size=8,
            num_position_embeddings=64,
        )
        backbone = Qwen3_5Backbone(
            vocabulary_size=preprocessor.tokenizer.vocabulary_size(),
            num_layers=4,
            num_query_heads=4,
            num_key_value_heads=2,
            hidden_dim=8,
            head_dim=8,
            intermediate_dim=16,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            partial_rotary_factor=0.25,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=4,
            mrope_section=[1, 1, 1],
            vision_encoder=vision_encoder,
        )
        return {"preprocessor": preprocessor, "backbone": backbone}

    def get_multimodal_prompt(self):
        # A 16x16 image is a 4x4 patch grid, merged into 4 image tokens.
        image = np.random.RandomState(0).randint(
            0, 256, size=(16, 16, 3), dtype="uint8"
        )
        return {
            "prompts": ["<|vision_start|><|image_pad|><|vision_end|> airplane"],
            "images": [image],
        }

    @pytest.mark.requires_tf
    def test_multimodal_generate(self):
        causal_lm = Qwen3_5CausalLM(**self.get_multimodal_init_kwargs())
        prompt = self.get_multimodal_prompt()
        # Compiled generation (`jax.jit` or `tf.function`) must not need
        # concrete `image_grid_thw` values.
        causal_lm.compile(sampler="greedy")
        output = causal_lm.generate(prompt)
        self.assertIn(" airplane", output[0])
        # Compiled and eager generation must produce the same text.
        causal_lm.compile(sampler="greedy", run_eagerly=True)
        self.assertEqual(causal_lm.generate(prompt), output)

    @pytest.mark.requires_tf
    def test_multimodal_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=Qwen3_5CausalLM,
            init_kwargs=self.get_multimodal_init_kwargs(),
            prompt=self.get_multimodal_prompt(),
        )

    def test_multimodal_model_text_only_generate(self):
        causal_lm = Qwen3_5CausalLM(**self.get_multimodal_init_kwargs())
        prompt = " airplane at airport"
        output = causal_lm.generate(prompt)
        self.assertIn(prompt, output)

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=Qwen3_5CausalLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in Qwen3_5CausalLM.presets:
            self.run_preset_test(
                cls=Qwen3_5CausalLM,
                preset=preset,
                input_data=self.input_data,
            )
