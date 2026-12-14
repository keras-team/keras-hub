import os

import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.flux.flux_text_to_image import FluxTextToImage
from keras_hub.src.models.flux.flux_text_to_image_preprocessor import (
    FluxTextToImagePreprocessor,
)
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.t5.t5_preprocessor import T5Preprocessor
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.models.text_to_image import TextToImage
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import gelu_approximate


def make_clip_tokenizer():
    merges = ["a i", "p l", "n e</w>", "p o", "r t</w>", "ai r", "pl a"]
    merges += ["po rt</w>", "pla ne</w>"]
    vocab = []
    for merge in merges:
        a, b = merge.split(" ")
        vocab.extend([a, b, a + b])
    # As in CLIP, the end-of-text token has the largest id.
    vocab = sorted(set(vocab)) + ["<|startoftext|>", "<|endoftext|>"]
    vocab = {token: i for i, token in enumerate(vocab)}
    return CLIPTokenizer(
        vocabulary=vocab,
        merges=merges,
        pad_with_end_token=True,
        config_file="clip_l_tokenizer.json",
    )


class FluxTextToImageTest(TestCase):
    def setUp(self):
        clip_tokenizer = make_clip_tokenizer()
        t5_tokenizer = T5Tokenizer(
            proto=os.path.join(self.get_test_data_dir(), "t5_test_vocab.spm"),
            config_file="t5_tokenizer.json",
        )
        self.preprocessor = FluxTextToImagePreprocessor(
            CLIPPreprocessor(
                clip_tokenizer,
                sequence_length=8,
                to_lower=False,
                config_file="clip_l_preprocessor.json",
            ),
            T5Preprocessor(
                t5_tokenizer,
                sequence_length=10,
                config_file="t5_preprocessor.json",
            ),
        )
        self.clip_l = CLIPTextEncoder(
            clip_tokenizer.vocabulary_size(),
            16,
            16,
            2,
            2,
            32,
            max_sequence_length=8,
            name="clip_l",
        )
        self.t5 = T5Encoder(
            t5_tokenizer.vocabulary_size(),
            2,
            2,
            24,
            32,
            key_value_dim=8,
            activation=gelu_approximate,
            name="t5",
        )
        self.vae = VAEBackbone(
            [32, 32],
            [1, 1],
            [32, 32],
            [1, 1],
            sample_channels=8,
            scale=0.3611,
            shift=0.1159,
            name="vae",
        )
        self.backbone = self.make_backbone()
        self.init_kwargs = {
            "backbone": self.backbone,
            "preprocessor": self.preprocessor,
        }
        self.input_data = {
            "latents": ops.ones((2, 8, 8, 16)),
            "clip_l_token_ids": ops.ones((2, 8), dtype="int32"),
            "t5_token_ids": ops.ones((2, 10), dtype="int32"),
            "num_steps": ops.full((2,), 4, dtype="int32"),
        }

    def make_backbone(self, **kwargs):
        config = {
            "input_channels": 16,
            "hidden_size": 32,
            "mlp_ratio": 2.0,
            "num_heads": 2,
            "depth": 1,
            "depth_single_blocks": 1,
            "axes_dim": [4, 4, 8],
            "theta": 10_000,
            "use_bias": True,
            "latent_shape": (None, 16),
            "text_shape": (None, 24),
            "y_shape": (16,),
            "image_shape": (32, 32, 3),
            "clip_l": self.clip_l,
            "t5": self.t5,
            "vae": self.vae,
        }
        config.update(kwargs)
        return FluxBackbone(**config)

    def test_generate(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        self.assertEqual(text_to_image.latent_shape, (None, 8, 8, 16))
        self.assertFalse(text_to_image.support_negative_prompts)
        # FLUX.1 [schnell] uses a constant shift.
        self.assertFalse(text_to_image.use_dynamic_shifting)
        seed = 42
        image = text_to_image.generate("airplane", num_steps=2, seed=seed)
        self.assertEqual(image.shape, (32, 32, 3))
        self.assertEqual(image.dtype, np.uint8)
        # String input.
        prompts = ["airplane", "airport"]
        output = text_to_image.generate(prompts, num_steps=2, seed=seed)
        self.assertEqual(output.shape, (2, 32, 32, 3))
        # Int tensor input.
        prompt_ids = self.preprocessor.generate_preprocess(prompts)
        text_to_image.preprocessor = None
        output2 = text_to_image.generate(
            {"prompts": prompt_ids}, num_steps=2, seed=seed
        )
        self.assertAllClose(output, output2)

    def test_schnell_ignores_guidance_scale(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        output = text_to_image.generate("airplane", num_steps=2, seed=42)
        output2 = text_to_image.generate(
            "airplane", num_steps=2, guidance_scale=7.0, seed=42
        )
        self.assertAllClose(output, output2)

    def test_rejects_negative_prompts(self):
        # FLUX.1 has no classifier-free guidance, so a negative prompt must
        # not be dropped silently.
        text_to_image = FluxTextToImage(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "negative_prompts"):
            text_to_image.generate(
                {"prompts": "airplane", "negative_prompts": "airport"},
                num_steps=2,
            )

    def test_guidance_distilled_backbone(self):
        # FLUX.1 [dev]: the guidance strength is a transformer input, and
        # the schedule is shifted with the resolution.
        text_to_image = FluxTextToImage(
            **{
                **self.init_kwargs,
                "backbone": self.make_backbone(guidance_embed=True),
            }
        )
        self.assertTrue(text_to_image.use_dynamic_shifting)
        self.assertIn("guidance_scale", text_to_image.input)
        output = text_to_image.generate(
            "airplane", num_steps=2, guidance_scale=3.5, seed=42
        )
        self.assertEqual(output.shape, (32, 32, 3))
        # The default guidance scale is 3.5.
        default = text_to_image.generate("airplane", num_steps=2, seed=42)
        self.assertAllClose(output, default)
        stronger = text_to_image.generate(
            "airplane", num_steps=2, guidance_scale=8.0, seed=42
        )
        self.assertNotAllClose(output, stronger)
        with self.assertRaisesRegex(ValueError, "guidance_scale"):
            text_to_image.generate("airplane", guidance_scale=0.5)

    def test_generate_compilation(self):
        if keras.config.backend() == "torch":
            self.skipTest("`generate()` is not compiled on the torch backend.")
        text_to_image = FluxTextToImage(**self.init_kwargs)
        # The compiled `generate_step` only runs in Python while it is being
        # traced, so counting its calls counts traces.
        traces = []
        generate_step = text_to_image.generate_step

        def counting_generate_step(*args, **kwargs):
            traces.append(None)
            return generate_step(*args, **kwargs)

        text_to_image.generate_step = counting_generate_step
        # `num_steps` is a tensor and the schedule is computed per step, so
        # changing it must not retrace.
        text_to_image.generate("airplane", num_steps=2)
        text_to_image.generate("airplane", num_steps=3)
        self.assertLen(traces, 1)

    def test_encode_text_step(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        token_ids = self.preprocessor.generate_preprocess(
            ["airplane", "airport"]
        )
        text, pooled = text_to_image.encode_text_step(token_ids)
        clip_l_ids = ops.convert_to_numpy(token_ids["clip_l"])
        t5_ids = token_ids["t5"]
        # The pooled embedding is the CLIP-L output at the first end token.
        sequence = ops.convert_to_numpy(self.clip_l({"token_ids": clip_l_ids}))
        end_token = self.preprocessor.clip_l_preprocessor.tokenizer.end_token_id
        end_index = np.argmax(clip_l_ids == end_token, axis=-1)
        self.assertAllClose(pooled, sequence[np.arange(2), end_index])
        # T5 attends to the padding too, as in `FluxPipeline`.
        expected = self.t5(
            {"token_ids": t5_ids, "padding_mask": ops.ones_like(t5_ids)}
        )
        self.assertAllClose(text, expected)
        self.assertEqual(tuple(ops.shape(text)), (2, 10, 24))

    def test_invalid_arguments(self):
        for name in ("clip_l", "t5", "vae"):
            with self.assertRaisesRegex(
                ValueError, f"needs the backbone's `{name}`"
            ):
                FluxTextToImage(
                    **{
                        **self.init_kwargs,
                        "backbone": self.make_backbone(**{name: None}),
                    }
                )

    def test_serialization(self):
        self.run_serialization_test(FluxTextToImage(**self.init_kwargs))

    def test_save_to_preset(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        output = text_to_image.generate("airplane", num_steps=2, seed=42)
        save_dir = self.get_temp_dir()
        text_to_image.save_to_preset(save_dir)
        # The two tokenizers are saved side by side.
        for name in ("clip_l_tokenizer", "t5_tokenizer"):
            self.assertTrue(
                os.path.exists(os.path.join(save_dir, f"{name}.json"))
            )
        restored = FluxTextToImage.from_preset(save_dir)
        restored_output = restored.generate("airplane", num_steps=2, seed=42)
        self.assertAllClose(output, restored_output)

        # `from_preset(..., image_shape=...)` sets the generated image size,
        # also through the `TextToImage` base class.
        for cls in (FluxTextToImage, TextToImage):
            restored = cls.from_preset(save_dir, image_shape=(64, 32, 3))
            self.assertIsInstance(restored, FluxTextToImage)
            self.assertEqual(restored.image_shape, (64, 32, 3))
            self.assertEqual(restored.latent_shape, (None, 16, 8, 16))
            image = restored.generate("airplane", num_steps=1, seed=42)
            self.assertEqual(image.shape, (64, 32, 3))

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=FluxTextToImage,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
