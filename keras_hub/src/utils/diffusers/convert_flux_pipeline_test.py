"""Tests for loading full diffusers `FluxPipeline` repos.

A tiny, random `FluxPipeline` (transformer, CLIP-L and T5 text encoders,
VAE, scheduler and tokenizers) is saved in the diffusers repo layout, loaded
with `FluxTextToImage.from_preset()`, and checked against diffusers.
"""

import json
import os
import shutil

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.flux.flux_text_to_image import FluxTextToImage
from keras_hub.src.models.flux.flux_text_to_image_preprocessor import (
    FluxTextToImagePreprocessor,
)
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.text_to_image import TextToImage
from keras_hub.src.models.text_to_image_preprocessor import (
    TextToImagePreprocessor,
)
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.diffusers import convert_flux
from keras_hub.src.utils.diffusers.convert_flux_components_test import (
    save_tiny_clip_l,
)
from keras_hub.src.utils.diffusers.convert_flux_components_test import (
    save_tiny_t5,
)
from keras_hub.src.utils.diffusers.convert_flux_components_test import (
    save_tiny_vae,
)
from keras_hub.src.utils.keras_utils import running_on_gpu


def tolerance():
    # The diffusers reference runs in float32 on the CPU, while Keras uses
    # reduced precision matmuls and convolutions on the GPU.
    return 2e-2 if running_on_gpu() else 1e-3


# `black-forest-labs/FLUX.1-{schnell,dev}/scheduler/scheduler_config.json`.
SCHNELL_SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": False,
}
DEV_SCHEDULER_CONFIG = {
    **SCHNELL_SCHEDULER_CONFIG,
    "shift": 3.0,
    "use_dynamic_shifting": True,
}

# A tiny CLIP byte-level BPE vocabulary: every lowercase letter, with and
# without the end-of-word suffix, a few merges, and the special tokens last,
# so that the end token has the largest id, as in the CLIP vocabulary.
CLIP_MERGES = ["t h", "th e</w>", "a i", "p l", "ai r", "pl a"]
LETTERS = [chr(c) for c in range(ord("a"), ord("z") + 1)]
# The 11 pieces of `t5_test_vocab.spm`.
T5_VOCABULARY_SIZE = 11


def clip_vocabulary():
    tokens = LETTERS + [f"{c}</w>" for c in LETTERS]
    tokens += ["".join(merge.split(" ")) for merge in CLIP_MERGES]
    tokens += ["<|startoftext|>", "<|endoftext|>"]
    return {token: i for i, token in enumerate(dict.fromkeys(tokens))}


def write_json(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(content, f)


def write_tokenizers(preset_dir, test_data_dir):
    """Write the CLIP and T5 tokenizers in the `FluxPipeline` layout."""
    vocabulary = clip_vocabulary()
    write_json(os.path.join(preset_dir, "tokenizer", "vocab.json"), vocabulary)
    with open(os.path.join(preset_dir, "tokenizer", "merges.txt"), "w") as f:
        f.write("#version: 0.2\n" + "\n".join(CLIP_MERGES) + "\n")
    write_json(
        os.path.join(preset_dir, "tokenizer", "tokenizer_config.json"),
        {
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
            "unk_token": "<|endoftext|>",
            "model_max_length": 77,
            "do_lower_case": True,
            "tokenizer_class": "CLIPTokenizer",
        },
    )
    os.makedirs(os.path.join(preset_dir, "tokenizer_2"))
    shutil.copy(
        os.path.join(test_data_dir, "t5_test_vocab.spm"),
        os.path.join(preset_dir, "tokenizer_2", "spiece.model"),
    )
    return vocabulary


def save_tiny_flux_pipeline(preset_dir, test_data_dir, dev=False):
    """Save a tiny, random FLUX.1 pipeline in the diffusers repo layout.

    Returns the diffusers `FluxPipeline`, without tokenizers: the Keras
    preprocessor is checked separately.
    """
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    vocabulary = write_tokenizers(preset_dir, test_data_dir)
    clip_l = save_tiny_clip_l(preset_dir, vocabulary_size=len(vocabulary))
    t5 = save_tiny_t5(preset_dir, vocab_size=T5_VOCABULARY_SIZE)
    vae = save_tiny_vae(preset_dir)

    torch.manual_seed(0)
    transformer = diffusers.FluxTransformer2DModel(
        patch_size=1,
        in_channels=16,
        num_layers=1,
        num_single_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        # The T5 and CLIP widths of `save_tiny_t5` and `save_tiny_clip_l`.
        joint_attention_dim=24,
        pooled_projection_dim=16,
        axes_dims_rope=[2, 2, 4],
        guidance_embeds=dev,
    ).eval()
    with torch.no_grad():
        for param in transformer.parameters():
            param.normal_(0.0, 0.1)
    transformer.save_pretrained(os.path.join(preset_dir, "transformer"))

    scheduler_config = DEV_SCHEDULER_CONFIG if dev else SCHNELL_SCHEDULER_CONFIG
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(
        **{k: v for k, v in scheduler_config.items() if k != "_class_name"}
    )
    scheduler.save_pretrained(os.path.join(preset_dir, "scheduler"))

    write_json(
        os.path.join(preset_dir, "model_index.json"),
        {
            "_class_name": "FluxPipeline",
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "text_encoder_2": ["transformers", "T5EncoderModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "tokenizer_2": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "FluxTransformer2DModel"],
            "vae": ["diffusers", "AutoencoderKL"],
        },
    )
    return diffusers.FluxPipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=clip_l,
        tokenizer=None,
        text_encoder_2=t5,
        tokenizer_2=None,
        transformer=transformer,
    )


class ConvertFluxSchedulerConfigTest(TestCase):
    def test_scheduler_config(self):
        self.assertEqual(
            convert_flux.convert_scheduler_config(SCHNELL_SCHEDULER_CONFIG),
            {"shift": 1.0, "use_dynamic_shifting": False},
        )
        self.assertEqual(
            convert_flux.convert_scheduler_config(DEV_SCHEDULER_CONFIG),
            {"shift": 3.0, "use_dynamic_shifting": True},
        )
        with self.assertRaisesRegex(ValueError, "max_shift"):
            convert_flux.convert_scheduler_config(
                {**DEV_SCHEDULER_CONFIG, "max_shift": 2.0}
            )
        with self.assertRaisesRegex(ValueError, "use_karras_sigmas"):
            convert_flux.convert_scheduler_config(
                {**DEV_SCHEDULER_CONFIG, "use_karras_sigmas": True}
            )


class ConvertFluxPipelineTest(TestCase):
    def run_both(self, dev):
        """Generate with Keras and diffusers from the same noise."""
        import torch

        preset_dir = self.get_temp_dir()
        pipe = save_tiny_flux_pipeline(
            preset_dir, self.get_test_data_dir(), dev=dev
        )
        text_to_image = FluxTextToImage.from_preset(
            preset_dir, image_shape=(32, 32, 3)
        )
        token_ids = text_to_image.preprocessor.generate_preprocess(
            ["the quick brown fox", "airplane"]
        )
        # The same token ids reach both text encoders: the tokenizers are
        # compared in `test_preprocessor_matches_tokenizers`.
        clip_l_ids = torch.from_numpy(
            ops.convert_to_numpy(token_ids["clip_l"]).astype("int64")
        )
        t5_ids = torch.from_numpy(
            ops.convert_to_numpy(token_ids["t5"]).astype("int64")
        )
        num_steps = 3
        guidance_scale = 2.5
        with torch.no_grad():
            pooled = pipe.text_encoder(clip_l_ids).pooler_output
            prompt_embeds = pipe.text_encoder_2(t5_ids).last_hidden_state
            # `FluxPipeline.prepare_latents`, packed: `(batch, 8 * 8, 16)`.
            generator = torch.Generator().manual_seed(0)
            latents, _ = pipe.prepare_latents(
                2, 4, 32, 32, torch.float32, "cpu", generator
            )
            expected = pipe(
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled,
                latents=latents,
                height=32,
                width=32,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                output_type="np",
            ).images

        actual = text_to_image.generate_step(
            ops.convert_to_tensor(latents.numpy().reshape(2, 8, 8, 16)),
            token_ids,
            ops.convert_to_tensor(num_steps, "int32"),
            ops.convert_to_tensor(guidance_scale, "float32"),
        )
        actual = np.clip((ops.convert_to_numpy(actual) + 1.0) / 2.0, 0, 1)
        return actual, expected

    def test_schnell_matches_diffusers(self):
        actual, expected = self.run_both(dev=False)
        self.assertAllClose(actual, expected, atol=tolerance(), rtol=1e-3)

    def test_dev_matches_diffusers(self):
        actual, expected = self.run_both(dev=True)
        self.assertAllClose(actual, expected, atol=tolerance(), rtol=1e-3)

    def test_preprocessor_matches_tokenizers(self):
        transformers = pytest.importorskip("transformers")
        preset_dir = self.get_temp_dir()
        save_tiny_flux_pipeline(preset_dir, self.get_test_data_dir())
        preprocessor = TextToImagePreprocessor.from_preset(preset_dir)
        self.assertIsInstance(preprocessor, FluxTextToImagePreprocessor)
        # FLUX.1 [schnell] uses 256 T5 tokens.
        self.assertEqual(preprocessor.sequence_length, 256)
        prompts = ["the quick brown fox", "Airplane"]
        token_ids = preprocessor.generate_preprocess(prompts)
        hf_tokenizer = transformers.CLIPTokenizer.from_pretrained(
            os.path.join(preset_dir, "tokenizer")
        )
        expected = hf_tokenizer(
            prompts, padding="max_length", max_length=77, truncation=True
        ).input_ids
        self.assertAllEqual(token_ids["clip_l"], expected)
        # The T5 tokens, then `</s>` (1) and `<pad>` (0).
        self.assertAllEqual(token_ids["t5"][0, :6], [4, 9, 5, 7, 1, 0])
        self.assertEqual(tuple(token_ids["t5"].shape), (2, 256))

        preprocessor = TextToImagePreprocessor.from_preset(
            preset_dir, sequence_length=12
        )
        self.assertEqual(preprocessor.sequence_length, 12)

    def test_text_to_image_from_diffusers_repo(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux_pipeline(preset_dir, self.get_test_data_dir())
        for cls in (FluxTextToImage, TextToImage):
            text_to_image = cls.from_preset(preset_dir, image_shape=(32, 32, 3))
            self.assertIsInstance(text_to_image, FluxTextToImage)
            self.assertEqual(text_to_image.latent_shape, (None, 8, 8, 16))
        backbone = text_to_image.backbone
        self.assertIsInstance(backbone.clip_l, CLIPTextEncoder)
        self.assertIsInstance(backbone.t5, T5Encoder)
        self.assertIsInstance(backbone.vae, VAEBackbone)
        self.assertFalse(backbone.use_dynamic_shifting)
        self.assertFalse(text_to_image.has_task_weights())
        image = text_to_image.generate("airplane", num_steps=2, seed=0)
        self.assertEqual(image.shape, (32, 32, 3))

        # Saved as a KerasHub preset, everything is in the backbone weights.
        save_dir = os.path.join(self.get_temp_dir(), "saved")
        text_to_image.save_to_preset(save_dir)
        self.assertFalse(
            os.path.exists(os.path.join(save_dir, "task.weights.h5"))
        )
        restored = FluxTextToImage.from_preset(save_dir)
        restored_image = restored.generate("airplane", num_steps=2, seed=0)
        self.assertAllClose(image, restored_image)

    def test_backbone_from_diffusers_repo(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux_pipeline(preset_dir, self.get_test_data_dir(), dev=True)
        backbone = Backbone.from_preset(preset_dir, dtype="bfloat16")
        self.assertIsInstance(backbone, FluxBackbone)
        self.assertTrue(backbone.guidance_embed)
        self.assertTrue(backbone.use_dynamic_shifting)
        self.assertEqual(backbone.shift, 3.0)
        # `from_preset(..., dtype=...)` reaches the components, whose
        # weights are part of the backbone's.
        weight_ids = {id(weight) for weight in backbone.weights}
        for model in (backbone.clip_l, backbone.t5, backbone.vae):
            self.assertEqual(model.dtype_policy.name, "bfloat16")
            for weight in model.weights:
                self.assertIn(id(weight), weight_ids)

    def test_from_preset_kwargs_take_precedence(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux_pipeline(preset_dir, self.get_test_data_dir())
        backbone = FluxBackbone.from_preset(
            preset_dir, load_weights=False, t5=None
        )
        self.assertIsNone(backbone.t5)
        self.assertIsNotNone(backbone.clip_l)
