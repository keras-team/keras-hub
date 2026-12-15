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


class FluxTextToImageTest(TestCase):
    def setUp(self):
        merges = ["a i", "p l", "n e</w>", "p o", "r t</w>", "ai r", "pl a"]
        merges += ["po rt</w>", "pla ne</w>"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        # The end token has the largest id, as in the CLIP vocabulary.
        vocab = sorted(set(vocab)) + ["<|startoftext|>", "<|endoftext|>"]
        vocab = {token: i for i, token in enumerate(vocab)}
        clip_l_tokenizer = CLIPTokenizer(
            vocabulary=vocab, merges=merges, pad_with_end_token=True
        )
        t5_tokenizer = T5Tokenizer(
            proto=os.path.join(self.get_test_data_dir(), "t5_test_vocab.spm")
        )
        self.preprocessor = FluxTextToImagePreprocessor(
            CLIPPreprocessor(clip_l_tokenizer, sequence_length=8),
            T5Preprocessor(t5_tokenizer, sequence_length=6),
        )
        self.clip_l = CLIPTextEncoder(
            vocabulary_size=len(vocab),
            embedding_dim=16,
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            intermediate_dim=32,
            max_sequence_length=8,
            name="clip_l",
        )
        self.t5 = T5Encoder(
            vocabulary_size=t5_tokenizer.vocabulary_size(),
            num_layers=2,
            num_heads=2,
            hidden_dim=24,
            intermediate_dim=32,
            key_value_dim=8,
            dropout=0.0,
            tie_embedding_weights=True,
            name="t5",
        )
        # Two stages: a downsampling factor of 2, times 2 for the packing.
        self.vae = VAEBackbone(
            [32, 32],
            [1, 1],
            [32, 32],
            [1, 1],
            sampler_method="mode",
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
            "t5_token_ids": ops.ones((2, 6), dtype="int32"),
            "num_steps": ops.full((2,), 4, dtype="int32"),
        }

    def make_backbone(self, **kwargs):
        config = {
            # 4 VAE latent channels packed into 2x2 patches.
            "input_channels": 16,
            "hidden_size": 32,
            "mlp_ratio": 2.0,
            "num_heads": 2,
            "depth": 1,
            "depth_single_blocks": 1,
            "axes_dim": [4, 6, 6],
            "theta": 10_000,
            "use_bias": True,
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
        self.assertIs(text_to_image.clip_l, self.clip_l)
        self.assertIs(text_to_image.t5, self.t5)
        self.assertIs(text_to_image.vae, self.vae)
        seed = 42
        image = text_to_image.generate("airplane", num_steps=2, seed=seed)
        self.assertEqual(image.shape, (32, 32, 3))
        self.assertEqual(image.dtype, np.uint8)
        # String input.
        prompts = ["airplane", "the quick brown fox"]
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

    def test_generate_with_guidance_embed(self):
        # FLUX.1 [dev]: guidance-distilled, with a dynamically shifted
        # schedule.
        backbone = self.make_backbone(
            guidance_embed=True, shift=3.0, use_dynamic_shifting=True
        )
        text_to_image = FluxTextToImage(
            backbone=backbone, preprocessor=self.preprocessor
        )
        self.assertTrue(text_to_image.scheduler.use_dynamic_shifting)
        output = text_to_image.generate("airplane", num_steps=2, seed=42)
        self.assertEqual(output.shape, (32, 32, 3))
        # The default guidance is 3.5.
        output2 = text_to_image.generate(
            "airplane", num_steps=2, guidance_scale=3.5, seed=42
        )
        self.assertAllClose(output, output2)
        # `1.0` is a valid guidance strength.
        text_to_image.generate("airplane", num_steps=2, guidance_scale=1.0)
        with self.assertRaisesRegex(ValueError, "guidance_scale"):
            text_to_image.generate("airplane", num_steps=2, guidance_scale=0.5)

    def test_guidance_scale_is_used(self):
        backbone = self.make_backbone(guidance_embed=True)
        text_to_image = FluxTextToImage(
            backbone=backbone, preprocessor=self.preprocessor
        )
        rng = np.random.default_rng(0)
        latents = rng.standard_normal((1, 8, 8, 16)).astype("float32")
        token_ids = self.preprocessor.generate_preprocess(["airplane"])
        num_steps = ops.convert_to_tensor(2, "int32")

        def run(guidance_scale):
            return ops.convert_to_numpy(
                text_to_image.generate_step(
                    latents, token_ids, num_steps, guidance_scale
                )
            )

        self.assertNotAllClose(run(1.0), run(4.0))
        # `None`, as `TextToImage.generate()` passes for `1.0`, is `1.0`.
        self.assertAllClose(run(None), run(1.0))

    def test_rejects_negative_prompts(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "negative_prompts"):
            text_to_image.generate(
                {"prompts": "airplane", "negative_prompts": "a port"},
                num_steps=2,
            )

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
        # `compile()` drops the compiled function, so the next call traces.
        text_to_image.compile()
        self.assertIsNone(text_to_image.generate_function)
        text_to_image.generate("airplane", num_steps=2)
        self.assertLen(traces, 2)

    def test_encode_text_step(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        token_ids = self.preprocessor.generate_preprocess(
            ["airplane", "a port"]
        )
        text, pooled = text_to_image.encode_text_step(token_ids)
        self.assertEqual(tuple(text.shape), (2, 6, 24))
        self.assertEqual(tuple(pooled.shape), (2, 16))
        # The T5 encoder runs without a padding mask.
        expected_text = self.t5(
            {
                "token_ids": token_ids["t5"],
                "padding_mask": ops.ones_like(token_ids["t5"]),
            }
        )
        self.assertAllClose(text, expected_text)
        # The pooled CLIP output is the last hidden state at the first end
        # token.
        clip_outputs = ops.convert_to_numpy(
            self.clip_l({"token_ids": token_ids["clip_l"]})
        )
        clip_l_token_ids = ops.convert_to_numpy(token_ids["clip_l"])
        tokenizer = self.preprocessor.clip_l_preprocessor.tokenizer
        end_index = np.argmax(
            clip_l_token_ids == tokenizer.end_token_id, axis=-1
        )
        self.assertAllClose(
            pooled, clip_outputs[np.arange(2), end_index], atol=1e-6
        )

    def test_invalid_arguments(self):
        for name in ("clip_l", "t5", "vae"):
            with self.assertRaisesRegex(
                ValueError, f"needs the backbone's `{name}`"
            ):
                FluxTextToImage(
                    backbone=self.make_backbone(**{name: None}),
                    preprocessor=self.preprocessor,
                )

    def test_serialization(self):
        self.run_serialization_test(FluxTextToImage(**self.init_kwargs))

    def test_save_to_preset(self):
        text_to_image = FluxTextToImage(**self.init_kwargs)
        output = text_to_image.generate("airplane", num_steps=2, seed=42)
        save_dir = self.get_temp_dir()
        text_to_image.save_to_preset(save_dir)
        # The text encoders and the VAE are part of the backbone, so the
        # task has no weights of its own.
        self.assertFalse(
            os.path.exists(os.path.join(save_dir, "task.weights.h5"))
        )
        restored = FluxTextToImage.from_preset(save_dir)
        restored_output = restored.generate("airplane", num_steps=2, seed=42)
        self.assertAllClose(output, restored_output)

        # `from_preset(..., image_shape=...)` sets the generated image size,
        # also through the `TextToImage` base class. It does not touch the
        # backbone's latent token shape.
        for cls in (FluxTextToImage, TextToImage):
            restored = cls.from_preset(save_dir, image_shape=(64, 32, 3))
            self.assertIsInstance(restored, FluxTextToImage)
            self.assertEqual(restored.image_shape, (64, 32, 3))
            self.assertEqual(restored.latent_shape, (None, 16, 8, 16))
            self.assertEqual(
                tuple(restored.backbone.get_config()["latent_shape"]),
                (None, 16),
            )
            image = restored.generate("airplane", num_steps=1, seed=42)
            self.assertEqual(image.shape, (64, 32, 3))

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=FluxTextToImage,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
