"""Tests for the FLUX.1 text encoder and VAE converters in `convert_flux`.

Tiny, random transformers / diffusers models are saved in the folders of a
diffusers `FluxPipeline` repo, converted with `convert_flux`, and checked
against the reference models.
"""

import os

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.diffusers import convert_flux
from keras_hub.src.utils.diffusers.preset_loader import (
    DiffusersSafetensorLoader,
)
from keras_hub.src.utils.keras_utils import gelu_approximate
from keras_hub.src.utils.keras_utils import running_on_gpu


def tolerance():
    # The reference runs in float32 on the CPU, while Keras uses reduced
    # precision matmuls and convolutions on the GPU.
    return 2e-2 if running_on_gpu() else 1e-3


# `black-forest-labs/FLUX.1-schnell/text_encoder/config.json`.
CLIP_L_CONFIG = {
    "architectures": ["CLIPTextModel"],
    "hidden_act": "quick_gelu",
    "hidden_size": 768,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-05,
    "max_position_embeddings": 77,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "projection_dim": 768,
    "vocab_size": 49408,
}
# `black-forest-labs/FLUX.1-schnell/text_encoder_2/config.json`.
T5_XXL_CONFIG = {
    "architectures": ["T5EncoderModel"],
    "d_ff": 10240,
    "d_kv": 64,
    "d_model": 4096,
    "dense_act_fn": "gelu_new",
    "feed_forward_proj": "gated-gelu",
    "is_gated_act": True,
    "layer_norm_epsilon": 1e-06,
    "num_heads": 64,
    "num_layers": 24,
    "relative_attention_max_distance": 128,
    "relative_attention_num_buckets": 32,
    "vocab_size": 32128,
}
# `black-forest-labs/FLUX.1-schnell/vae/config.json`.
FLUX_VAE_CONFIG = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "in_channels": 3,
    "latent_channels": 16,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}


def randomize(module, std):
    """Not the default init, so that all-ones or zero-initialized weights
    cannot hide a wrong mapping."""
    import torch

    with torch.no_grad():
        for param in module.parameters():
            param.add_(std * torch.randn_like(param))


def save_tiny_clip_l(preset_dir, vocabulary_size=64):
    """Save a tiny `CLIPTextModel` to `preset_dir/text_encoder`."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    model = transformers.CLIPTextModel(
        transformers.CLIPTextConfig(
            vocab_size=vocabulary_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=77,
            hidden_act="quick_gelu",
            bos_token_id=vocabulary_size - 2,
            eos_token_id=vocabulary_size - 1,
            pad_token_id=vocabulary_size - 1,
        )
    ).eval()
    randomize(model, 0.02)
    model.save_pretrained(os.path.join(preset_dir, "text_encoder"))
    return model


def save_tiny_t5(preset_dir, **config):
    """Save a tiny `T5EncoderModel` to `preset_dir/text_encoder_2`."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = {
        "vocab_size": 32,
        "d_model": 24,
        "d_ff": 32,
        "d_kv": 8,
        "num_heads": 3,
        "num_layers": 2,
        "feed_forward_proj": "gated-gelu",
        "decoder_start_token_id": 0,
        **config,
    }
    model = transformers.T5EncoderModel(transformers.T5Config(**config)).eval()
    randomize(model, 0.05)
    model.save_pretrained(os.path.join(preset_dir, "text_encoder_2"))
    return model


def save_tiny_vae(preset_dir):
    """Save a tiny FLUX.1-style `AutoencoderKL` to `preset_dir/vae`."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    # GroupNorm uses 32 groups, so widths are multiples of 32; distinct
    # stage widths catch a reversed decoder.
    model = diffusers.AutoencoderKL(
        block_out_channels=(32, 64),
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        layers_per_block=1,
        latent_channels=4,
        sample_size=32,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    randomize(model, 0.05)
    model.save_pretrained(os.path.join(preset_dir, "vae"))
    return model


class ConvertFluxComponentConfigTest(TestCase):
    def test_clip_l_config(self):
        config = convert_flux.convert_clip_text_config(CLIP_L_CONFIG)
        self.assertEqual(config["vocabulary_size"], 49408)
        self.assertEqual(config["embedding_dim"], 768)
        self.assertEqual(config["hidden_dim"], 768)
        self.assertEqual(config["num_layers"], 12)
        self.assertEqual(config["num_heads"], 12)
        self.assertEqual(config["intermediate_dim"], 3072)
        self.assertEqual(config["intermediate_activation"], "quick_gelu")
        self.assertEqual(config["max_sequence_length"], 77)
        with self.assertRaisesRegex(ValueError, "hidden_act"):
            convert_flux.convert_clip_text_config(
                {**CLIP_L_CONFIG, "hidden_act": "silu"}
            )

    def test_t5_xxl_config(self):
        config = convert_flux.convert_t5_config(T5_XXL_CONFIG)
        self.assertEqual(config["vocabulary_size"], 32128)
        self.assertEqual(config["hidden_dim"], 4096)
        self.assertEqual(config["intermediate_dim"], 10240)
        self.assertEqual(config["num_layers"], 24)
        self.assertEqual(config["num_heads"], 64)
        self.assertEqual(config["key_value_dim"], 64)
        self.assertTrue(config["use_gated_activation"])
        # T5 v1.1's `gelu_new` is the tanh approximation.
        self.assertIs(config["activation"], gelu_approximate)
        self.assertTrue(config["tie_embedding_weights"])
        config = convert_flux.convert_t5_config(
            {**T5_XXL_CONFIG, "feed_forward_proj": "relu"}
        )
        self.assertEqual(config["activation"], "relu")
        self.assertFalse(config["use_gated_activation"])
        with self.assertRaisesRegex(ValueError, "num_buckets"):
            convert_flux.convert_t5_config(
                {**T5_XXL_CONFIG, "relative_attention_num_buckets": 8}
            )
        with self.assertRaisesRegex(ValueError, "feed_forward_proj"):
            convert_flux.convert_t5_config(
                {**T5_XXL_CONFIG, "feed_forward_proj": "gated-swish"}
            )

    def test_vae_config(self):
        config = convert_flux.convert_vae_config(FLUX_VAE_CONFIG)
        self.assertEqual(config["encoder_num_filters"], [128, 256, 512, 512])
        self.assertEqual(config["decoder_num_filters"], [512, 512, 256, 128])
        self.assertEqual(config["encoder_num_blocks"], [2, 2, 2, 2])
        self.assertEqual(config["decoder_num_blocks"], [3, 3, 3, 3])
        self.assertEqual(config["sample_channels"], 32)
        self.assertEqual(config["scale"], 0.3611)
        self.assertEqual(config["shift"], 0.1159)
        self.assertEqual(config["sampler_method"], "mode")
        for key, value in (
            ("use_quant_conv", True),
            ("norm_num_groups", 16),
            ("latents_mean", [0.0] * 16),
        ):
            with self.assertRaisesRegex(ValueError, key):
                convert_flux.convert_vae_config({**FLUX_VAE_CONFIG, key: value})
        with self.assertRaisesRegex(ValueError, "DownEncoderBlock2D"):
            convert_flux.convert_vae_config(
                {
                    **FLUX_VAE_CONFIG,
                    "down_block_types": ["AttnDownEncoderBlock2D"] * 4,
                }
            )
        # Older configs without `use_quant_conv` have quant convs.
        config = dict(FLUX_VAE_CONFIG)
        del config["use_quant_conv"]
        with self.assertRaisesRegex(ValueError, "use_quant_conv"):
            convert_flux.convert_vae_config(config)


class ConvertFluxComponentWeightsTest(TestCase):
    def test_clip_l_matches_transformers(self):
        import torch

        preset_dir = self.get_temp_dir()
        reference = save_tiny_clip_l(preset_dir)
        clip_l = CLIPTextEncoder(
            **convert_flux.convert_clip_text_config(reference.config.to_dict())
        )
        with DiffusersSafetensorLoader(preset_dir, "text_encoder") as loader:
            convert_flux.convert_clip_text_weights(clip_l, loader)
        rng = np.random.default_rng(0)
        token_ids = rng.integers(0, 62, (2, 77))
        token_ids[:, 0] = 62
        token_ids[0, 9:] = 63
        token_ids[1, 30:] = 63
        token_ids = token_ids.astype("int32")
        actual = ops.convert_to_numpy(clip_l({"token_ids": token_ids}))
        with torch.no_grad():
            expected = reference(
                torch.from_numpy(token_ids.astype("int64"))
            ).last_hidden_state.numpy()
        # `CLIPTextEncoder` uses `1e-6` for the final layer norm epsilon,
        # Hugging Face `1e-5`.
        self.assertAllClose(actual, expected, atol=1e-4, rtol=1e-4)

    def test_t5_matches_transformers(self):
        import torch

        for feed_forward_proj in ("gated-gelu", "relu"):
            preset_dir = self.get_temp_dir()
            reference = save_tiny_t5(
                preset_dir, feed_forward_proj=feed_forward_proj
            )
            t5 = T5Encoder(
                **convert_flux.convert_t5_config(reference.config.to_dict())
            )
            with DiffusersSafetensorLoader(
                preset_dir, "text_encoder_2"
            ) as loader:
                convert_flux.convert_t5_weights(t5, loader)
            rng = np.random.default_rng(0)
            token_ids = rng.integers(2, 32, (2, 12)).astype("int32")
            actual = ops.convert_to_numpy(
                t5(
                    {
                        "token_ids": token_ids,
                        "padding_mask": np.ones_like(token_ids),
                    }
                )
            )
            with torch.no_grad():
                expected = reference(
                    torch.from_numpy(token_ids.astype("int64"))
                ).last_hidden_state.numpy()
            self.assertAllClose(actual, expected, atol=tolerance(), rtol=1e-3)

    def test_vae_matches_diffusers(self):
        import torch

        preset_dir = self.get_temp_dir()
        reference = save_tiny_vae(preset_dir)
        vae = VAEBackbone(
            **convert_flux.convert_vae_config(dict(reference.config))
        )
        with DiffusersSafetensorLoader(preset_dir, "vae") as loader:
            convert_flux.convert_vae_weights(vae, loader)
        rng = np.random.default_rng(0)
        latents = rng.standard_normal((2, 8, 8, 4)).astype("float32")
        images = rng.uniform(-1, 1, (2, 16, 16, 3)).astype("float32")
        actual = ops.convert_to_numpy(vae.decode(latents))
        actual_latents = ops.convert_to_numpy(vae.encode(images))
        with torch.no_grad():
            expected = reference.decode(
                torch.from_numpy(latents).permute(0, 3, 1, 2), return_dict=False
            )[0]
            expected_latents = reference.encode(
                torch.from_numpy(images).permute(0, 3, 1, 2)
            ).latent_dist.mode()
        expected = expected.permute(0, 2, 3, 1).numpy()
        expected_latents = expected_latents.permute(0, 2, 3, 1).numpy()
        self.assertAllClose(actual, expected, atol=tolerance(), rtol=1e-3)
        self.assertAllClose(
            actual_latents, expected_latents, atol=tolerance(), rtol=1e-3
        )

    def test_missing_and_extra_tensors_raise(self):
        from safetensors.numpy import load_file
        from safetensors.numpy import save_file

        preset_dir = self.get_temp_dir()
        reference = save_tiny_t5(preset_dir)
        config = convert_flux.convert_t5_config(reference.config.to_dict())
        path = os.path.join(preset_dir, "text_encoder_2", "model.safetensors")
        tensors = load_file(path)

        missing = dict(tensors)
        del missing["encoder.block.1.layer.1.DenseReluDense.wo.weight"]
        save_file(missing, path)
        with self.assertRaisesRegex(ValueError, "no tensor"):
            with DiffusersSafetensorLoader(
                preset_dir, "text_encoder_2"
            ) as loader:
                convert_flux.convert_t5_weights(T5Encoder(**config), loader)

        extra = dict(tensors)
        extra["encoder.block.2.layer.0.layer_norm.weight"] = tensors[
            "encoder.block.1.layer.0.layer_norm.weight"
        ]
        save_file(extra, path)
        with self.assertRaisesRegex(ValueError, "never read"):
            with DiffusersSafetensorLoader(
                preset_dir, "text_encoder_2"
            ) as loader:
                convert_flux.convert_t5_weights(T5Encoder(**config), loader)

    def test_t5_tied_embedding_keys(self):
        # Checkpoints may hold `encoder.embed_tokens.weight` next to, or
        # instead of, `shared.weight`.
        from safetensors.numpy import load_file
        from safetensors.numpy import save_file

        preset_dir = self.get_temp_dir()
        reference = save_tiny_t5(preset_dir)
        config = convert_flux.convert_t5_config(reference.config.to_dict())
        path = os.path.join(preset_dir, "text_encoder_2", "model.safetensors")
        tensors = load_file(path)
        embeddings = tensors["shared.weight"]
        for keys in (
            ("shared.weight", "encoder.embed_tokens.weight"),
            ("encoder.embed_tokens.weight",),
        ):
            checkpoint = {
                k: v for k, v in tensors.items() if k != "shared.weight"
            }
            checkpoint.update({key: embeddings for key in keys})
            save_file(checkpoint, path)
            t5 = T5Encoder(**config)
            with DiffusersSafetensorLoader(
                preset_dir, "text_encoder_2"
            ) as loader:
                convert_flux.convert_t5_weights(t5, loader)
            self.assertAllClose(t5.token_embedding.embeddings, embeddings)
