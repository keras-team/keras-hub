import json
import os
import shutil

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.flux.flux_text_to_image import FluxTextToImage
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.models.text_to_image import TextToImage
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils import preset_utils
from keras_hub.src.utils.diffusers import convert_flux
from keras_hub.src.utils.diffusers.preset_loader import (
    DiffusersSafetensorLoader,
)
from keras_hub.src.utils.keras_utils import gelu_approximate
from keras_hub.src.utils.keras_utils import running_on_gpu


def transformer_tolerance():
    # The diffusers reference runs in float32 on the CPU, while Keras uses
    # reduced precision matmuls on the GPU.
    return 2e-2 if running_on_gpu() else 1e-3


# `black-forest-labs/FLUX.1-schnell/transformer/config.json`.
SCHNELL_CONFIG = {
    "_class_name": "FluxTransformer2DModel",
    "_diffusers_version": "0.30.0.dev0",
    "attention_head_dim": 128,
    "guidance_embeds": False,
    "in_channels": 64,
    "joint_attention_dim": 4096,
    "num_attention_heads": 24,
    "num_layers": 19,
    "num_single_layers": 38,
    "patch_size": 1,
    "pooled_projection_dim": 768,
}

# A tiny `FluxTransformer2DModel`. `sum(axes_dims_rope)` is the head size.
TINY_KWARGS = {
    "patch_size": 1,
    "in_channels": 8,
    "num_layers": 1,
    "num_single_layers": 2,
    "attention_head_dim": 8,
    "num_attention_heads": 2,
    "joint_attention_dim": 12,
    "pooled_projection_dim": 10,
    "axes_dims_rope": [2, 2, 4],
}


def save_tiny_flux(preset_dir, guidance_embeds=False, **save_kwargs):
    """Save a random, tiny FLUX.1 transformer in a diffusers repo layout."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    transformer = diffusers.FluxTransformer2DModel(
        **TINY_KWARGS, guidance_embeds=guidance_embeds
    ).eval()
    with torch.no_grad():
        # Not the default init, so that zero-initialized or all-ones
        # weights cannot hide a wrong mapping.
        for param in transformer.parameters():
            param.normal_(0.0, 0.2)
    transformer.save_pretrained(
        os.path.join(preset_dir, "transformer"), **save_kwargs
    )
    model_index = {
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
    }
    with open(os.path.join(preset_dir, "model_index.json"), "w") as f:
        json.dump(model_index, f)
    return transformer


def run_both(backbone, transformer, guidance=False):
    """Run the backbone and the diffusers reference on the same inputs."""
    import torch

    rng = np.random.default_rng(0)
    batch, rows, cols, text_length = 2, 3, 4, 5
    rows_ids, cols_ids = np.meshgrid(
        np.arange(rows), np.arange(cols), indexing="ij"
    )
    image_ids = np.stack(
        [np.zeros_like(rows_ids), rows_ids, cols_ids], axis=-1
    ).reshape(-1, 3)
    text_ids = np.zeros((text_length, 3))
    inputs = {
        "image": rng.standard_normal((batch, rows * cols, 8)),
        "image_ids": np.broadcast_to(image_ids, (batch, rows * cols, 3)),
        "text": rng.standard_normal((batch, text_length, 12)),
        "text_ids": np.broadcast_to(text_ids, (batch, text_length, 3)),
        "y": rng.standard_normal((batch, 10)),
        "timesteps": np.array([1.0, 0.25]),
    }
    if guidance:
        inputs["guidance"] = np.array([3.5, 1.5])
    inputs = {k: np.ascontiguousarray(v, "float32") for k, v in inputs.items()}
    actual = ops.convert_to_numpy(backbone(inputs))

    def tensor(name):
        return torch.from_numpy(inputs[name])

    with torch.no_grad():
        expected = transformer(
            hidden_states=tensor("image"),
            encoder_hidden_states=tensor("text"),
            pooled_projections=tensor("y"),
            timestep=tensor("timesteps"),
            img_ids=torch.from_numpy(image_ids.astype("float32")),
            txt_ids=torch.from_numpy(text_ids.astype("float32")),
            guidance=tensor("guidance") if guidance else None,
            return_dict=False,
        )[0].numpy()
    return actual, expected


class ConvertFluxConfigTest(TestCase):
    def test_schnell_config(self):
        config = convert_flux.convert_backbone_config(SCHNELL_CONFIG)
        self.assertEqual(config["hidden_size"], 24 * 128)
        self.assertEqual(config["num_heads"], 24)
        self.assertEqual(config["depth"], 19)
        self.assertEqual(config["depth_single_blocks"], 38)
        # Not in this older config: diffusers' default applies.
        self.assertEqual(config["axes_dim"], [16, 56, 56])
        self.assertEqual(config["input_channels"], 64)
        self.assertFalse(config["guidance_embed"])
        self.assertEqual(config["text_shape"], (None, 4096))
        self.assertEqual(config["y_shape"], (768,))
        # Sequence axes stay dynamic.
        self.assertIsNone(config["latent_shape"][0])
        self.assertIsNone(config["text_shape"][0])

    def test_missing_key_raises(self):
        config = dict(SCHNELL_CONFIG)
        del config["num_layers"]
        with self.assertRaisesRegex(KeyError, "num_layers"):
            convert_flux.convert_backbone_config(config)

    def test_rejects_patch_size(self):
        with self.assertRaisesRegex(ValueError, "patch_size"):
            convert_flux.convert_backbone_config(
                {**SCHNELL_CONFIG, "patch_size": 2}
            )


class ConvertFluxWeightsTest(TestCase):
    def test_matches_diffusers(self):
        preset_dir = self.get_temp_dir()
        transformer = save_tiny_flux(preset_dir)
        backbone = FluxBackbone.from_preset(preset_dir)
        actual, expected = run_both(backbone, transformer)
        tolerance = transformer_tolerance()
        self.assertAllClose(actual, expected, atol=tolerance, rtol=tolerance)

    def test_matches_diffusers_sharded(self):
        preset_dir = self.get_temp_dir()
        transformer = save_tiny_flux(preset_dir, max_shard_size="20KB")
        self.assertTrue(
            os.path.exists(
                os.path.join(
                    preset_dir,
                    "transformer",
                    "diffusion_pytorch_model.safetensors.index.json",
                )
            )
        )
        backbone = FluxBackbone.from_preset(preset_dir)
        actual, expected = run_both(backbone, transformer)
        tolerance = transformer_tolerance()
        self.assertAllClose(actual, expected, atol=tolerance, rtol=tolerance)

    def test_guidance_embed(self):
        preset_dir = self.get_temp_dir()
        transformer = save_tiny_flux(preset_dir, guidance_embeds=True)
        backbone = FluxBackbone.from_preset(preset_dir)
        self.assertIn("guidance", backbone.input)
        actual, expected = run_both(backbone, transformer, guidance=True)
        tolerance = transformer_tolerance()
        self.assertAllClose(actual, expected, atol=tolerance, rtol=tolerance)

    def test_class_detection(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux(preset_dir)
        backbone = Backbone.from_preset(preset_dir, load_weights=False)
        self.assertIsInstance(backbone, FluxBackbone)

    def test_missing_tensor_raises(self):
        # A name-suffix lookup would silently read
        # `single_transformer_blocks.0.attn.to_q.weight` instead.
        from safetensors.numpy import load_file
        from safetensors.numpy import save_file

        preset_dir = self.get_temp_dir()
        save_tiny_flux(preset_dir)
        path = os.path.join(
            preset_dir, "transformer", "diffusion_pytorch_model.safetensors"
        )
        tensors = load_file(path)
        del tensors["transformer_blocks.0.attn.to_q.weight"]
        save_file(tensors, path)
        with self.assertRaisesRegex(
            ValueError, "transformer_blocks.0.attn.to_q.weight"
        ):
            FluxBackbone.from_preset(preset_dir)

    def test_extra_tensor_raises(self):
        from safetensors.numpy import load_file
        from safetensors.numpy import save_file

        preset_dir = self.get_temp_dir()
        save_tiny_flux(preset_dir)
        path = os.path.join(
            preset_dir, "transformer", "diffusion_pytorch_model.safetensors"
        )
        tensors = load_file(path)
        tensors["transformer_blocks.1.attn.to_q.weight"] = tensors[
            "transformer_blocks.0.attn.to_q.weight"
        ]
        save_file(tensors, path)
        with self.assertRaisesRegex(ValueError, "never read"):
            FluxBackbone.from_preset(preset_dir)

    def test_wrong_backbone_type_raises(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux(preset_dir)
        with self.assertRaisesRegex(ValueError, "FluxBackbone"):
            with DiffusersSafetensorLoader(preset_dir, "transformer") as loader:
                convert_flux.convert_weights(object(), loader)


class ConvertFluxPresetTest(TestCase):
    @pytest.mark.large
    def test_tiny_flux_pipe(self):
        # A public, tiny FLUX.1 diffusers repo. FLUX.1 [schnell] itself is
        # gated on the Hub. Its T5 has 8 relative attention buckets, which
        # `T5Encoder` does not support, so only the transformer is loaded.
        backbone = FluxBackbone.from_preset(
            "hf://hf-internal-testing/tiny-flux-pipe", t5=None, clip_l=None
        )
        self.assertIsInstance(backbone, FluxBackbone)
        self.assertEqual(backbone.depth, 1)
        self.assertIsInstance(backbone.vae, VAEBackbone)


def tolerance():
    # The references run in float32 on the CPU, while Keras uses reduced
    # precision matmuls on the GPU.
    return 1e-2 if running_on_gpu() else 1e-4


# `black-forest-labs/FLUX.1-schnell/text_encoder/config.json`.
SCHNELL_CLIP_CONFIG = {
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
SCHNELL_T5_CONFIG = {
    "architectures": ["T5EncoderModel"],
    "d_ff": 10240,
    "d_kv": 64,
    "d_model": 4096,
    "dense_act_fn": "gelu_new",
    "dropout_rate": 0.1,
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
SCHNELL_VAE_CONFIG = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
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
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}


class ConvertFluxComponentConfigTest(TestCase):
    def test_clip_config(self):
        config = convert_flux.convert_clip_config(SCHNELL_CLIP_CONFIG)
        self.assertEqual(config["vocabulary_size"], 49408)
        self.assertEqual(config["hidden_dim"], 768)
        self.assertEqual(config["num_layers"], 12)
        self.assertEqual(config["intermediate_activation"], "quick_gelu")
        self.assertEqual(config["max_sequence_length"], 77)
        self.assertEqual(config["layer_norm_epsilon"], 1e-5)
        with self.assertRaisesRegex(ValueError, "hidden_act"):
            convert_flux.convert_clip_config(
                {**SCHNELL_CLIP_CONFIG, "hidden_act": "relu"}
            )

    def test_t5_config(self):
        config = convert_flux.convert_t5_config(SCHNELL_T5_CONFIG)
        self.assertEqual(config["hidden_dim"], 4096)
        self.assertEqual(config["intermediate_dim"], 10240)
        self.assertEqual(config["key_value_dim"], 64)
        self.assertEqual(config["num_heads"], 64)
        self.assertEqual(config["num_layers"], 24)
        self.assertTrue(config["use_gated_activation"])
        # `gelu_new` is the tanh approximation.
        self.assertIs(config["activation"], gelu_approximate)
        # Older configs have no `dense_act_fn`.
        config = dict(SCHNELL_T5_CONFIG)
        del config["dense_act_fn"]
        config = convert_flux.convert_t5_config(config)
        self.assertIs(config["activation"], gelu_approximate)
        config = convert_flux.convert_t5_config(
            {
                **SCHNELL_T5_CONFIG,
                "feed_forward_proj": "relu",
                "dense_act_fn": "relu",
            }
        )
        self.assertFalse(config["use_gated_activation"])
        self.assertEqual(config["activation"], "relu")
        with self.assertRaisesRegex(ValueError, "relative_attention"):
            convert_flux.convert_t5_config(
                {**SCHNELL_T5_CONFIG, "relative_attention_num_buckets": 8}
            )

    def test_vae_config(self):
        config = convert_flux.convert_vae_config(SCHNELL_VAE_CONFIG)
        self.assertEqual(config["encoder_num_filters"], [128, 256, 512, 512])
        self.assertEqual(config["decoder_num_filters"], [512, 512, 256, 128])
        self.assertEqual(config["encoder_num_blocks"], [2, 2, 2, 2])
        self.assertEqual(config["decoder_num_blocks"], [3, 3, 3, 3])
        self.assertEqual(config["sample_channels"], 32)
        self.assertEqual(config["scale"], 0.3611)
        self.assertEqual(config["shift"], 0.1159)
        # The full FLUX.1 VAE fits the FLUX.1 transformer.
        vae = VAEBackbone(**config)
        backbone_config = convert_flux.convert_backbone_config(SCHNELL_CONFIG)
        self.assertEqual(vae.sample_channels // 2 * 4, 64)
        self.assertEqual(backbone_config["input_channels"], 64)
        for key, value in (
            ("use_quant_conv", True),
            ("norm_num_groups", 16),
            ("latents_mean", [0.0] * 16),
        ):
            with self.assertRaisesRegex(ValueError, key):
                convert_flux.convert_vae_config(
                    {**SCHNELL_VAE_CONFIG, key: value}
                )
        # diffusers defaults to quantization convolutions.
        config = dict(SCHNELL_VAE_CONFIG)
        del config["use_quant_conv"]
        with self.assertRaisesRegex(ValueError, "use_quant_conv"):
            convert_flux.convert_vae_config(config)


def perturb(model, scale=0.05):
    """Perturb the default init so that all-ones scales and zero biases
    cannot hide a wrong mapping."""
    import torch

    torch.manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(scale * torch.randn_like(param))


def tiny_clip_text_model(vocab_size=64, hidden_act="quick_gelu"):
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = transformers.CLIPTextModel(
        transformers.CLIPTextConfig(
            vocab_size=vocab_size,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            # `FluxPipeline` pads CLIP prompts to 77 tokens.
            max_position_embeddings=77,
            hidden_act=hidden_act,
            # Pool at `argmax(input_ids)`, as FLUX.1's CLIP-L config does.
            bos_token_id=0,
            eos_token_id=2,
            pad_token_id=1,
        )
    ).eval()
    perturb(model)
    return model


def tiny_t5_encoder_model(vocab_size=64, feed_forward_proj="gated-gelu"):
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = transformers.T5EncoderModel(
        transformers.T5Config(
            vocab_size=vocab_size,
            d_model=24,
            d_kv=8,
            d_ff=40,
            num_layers=2,
            num_heads=3,
            feed_forward_proj=feed_forward_proj,
        )
    ).eval()
    perturb(model)
    return model


def tiny_autoencoder_kl(latent_channels=4):
    diffusers = pytest.importorskip("diffusers")
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    # GroupNorm uses 32 groups, so widths are multiples of 32; distinct
    # stage widths catch a reversed decoder.
    vae = diffusers.AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=latent_channels,
        norm_num_groups=32,
        sample_size=32,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    perturb(vae)
    return vae


def load_component(path, cls, convert_config, convert_weights):
    """Build a Keras model from a saved Hugging Face folder."""
    with open(os.path.join(path, "config.json")) as f:
        model = cls(**convert_config(json.load(f)))
    loader = DiffusersSafetensorLoader(os.path.dirname(path), "component")
    with loader:
        convert_weights(model, loader)
    return model


class ConvertFluxComponentWeightsTest(TestCase):
    def test_clip_matches_transformers(self):
        import torch

        for hidden_act in ("quick_gelu", "gelu"):
            hf_model = tiny_clip_text_model(hidden_act=hidden_act)
            path = os.path.join(self.get_temp_dir(), "component")
            hf_model.save_pretrained(path)
            clip_l = load_component(
                path,
                CLIPTextEncoder,
                convert_flux.convert_clip_config,
                convert_flux.convert_clip_weights,
            )
            token_ids = np.array([[0, 5, 9, 63, 63, 63, 63, 63]], "int32")
            actual = ops.convert_to_numpy(clip_l({"token_ids": token_ids}))
            with torch.no_grad():
                expected = hf_model(
                    torch.from_numpy(token_ids.astype("int64"))
                ).last_hidden_state.numpy()
            self.assertAllClose(
                actual, expected, atol=tolerance(), rtol=tolerance()
            )

    def test_clip_text_model_prefix(self):
        # transformers 4, which wrote the FLUX.1 repos, saves the weights
        # under `text_model.` and with a `position_ids` buffer.
        import torch
        from safetensors.numpy import load_file
        from safetensors.numpy import save_file

        hf_model = tiny_clip_text_model()
        path = os.path.join(self.get_temp_dir(), "component")
        hf_model.save_pretrained(path)
        weights_path = os.path.join(path, "model.safetensors")
        tensors = {
            f"text_model.{k}": v for k, v in load_file(weights_path).items()
        }
        tensors["text_model.embeddings.position_ids"] = np.arange(
            77, dtype="int64"
        )[None]
        save_file(tensors, weights_path)
        clip_l = load_component(
            path,
            CLIPTextEncoder,
            convert_flux.convert_clip_config,
            convert_flux.convert_clip_weights,
        )
        token_ids = np.array([[0, 5, 9, 63, 63, 63, 63, 63]], "int32")
        with torch.no_grad():
            expected = hf_model(
                torch.from_numpy(token_ids.astype("int64"))
            ).last_hidden_state.numpy()
        self.assertAllClose(
            clip_l({"token_ids": token_ids}),
            expected,
            atol=tolerance(),
            rtol=tolerance(),
        )

    def test_t5_matches_transformers(self):
        import torch

        for feed_forward_proj in ("gated-gelu", "relu"):
            hf_model = tiny_t5_encoder_model(
                feed_forward_proj=feed_forward_proj
            )
            path = os.path.join(self.get_temp_dir(), "component")
            hf_model.save_pretrained(path)
            t5 = load_component(
                path,
                T5Encoder,
                convert_flux.convert_t5_config,
                convert_flux.convert_t5_weights,
            )
            # Padded, without an attention mask, as `FluxPipeline` runs it.
            token_ids = np.array([[5, 9, 12, 1, 0, 0, 0]], "int32")
            actual = t5(
                {
                    "token_ids": token_ids,
                    "padding_mask": np.ones_like(token_ids),
                }
            )
            with torch.no_grad():
                expected = hf_model(
                    torch.from_numpy(token_ids.astype("int64"))
                ).last_hidden_state.numpy()
            self.assertAllClose(
                actual, expected, atol=tolerance(), rtol=tolerance()
            )

    def test_vae_matches_diffusers(self):
        import torch

        hf_vae = tiny_autoencoder_kl()
        path = os.path.join(self.get_temp_dir(), "component")
        hf_vae.save_pretrained(path)
        vae = load_component(
            path,
            VAEBackbone,
            convert_flux.convert_vae_config,
            convert_flux.convert_vae_weights,
        )
        self.assertEqual(vae.scale, 0.3611)
        self.assertEqual(vae.shift, 0.1159)
        rng = np.random.default_rng(0)
        latents = rng.standard_normal((1, 4, 4, 4)).astype("float32")
        images = rng.uniform(-1, 1, (1, 8, 8, 3)).astype("float32")
        with torch.no_grad():
            expected_images = hf_vae.decode(
                torch.from_numpy(latents).permute(0, 3, 1, 2)
            ).sample.permute(0, 2, 3, 1)
            expected_moments = hf_vae.encode(
                torch.from_numpy(images).permute(0, 3, 1, 2)
            ).latent_dist
        self.assertAllClose(
            vae.decode(latents),
            expected_images.numpy(),
            atol=tolerance(),
            rtol=tolerance(),
        )
        mean, _ = np.split(
            ops.convert_to_numpy(vae.encoder(images)), 2, axis=-1
        )
        self.assertAllClose(
            mean,
            expected_moments.mean.permute(0, 2, 3, 1).numpy(),
            atol=tolerance(),
            rtol=tolerance(),
        )


# A tiny CLIP BPE vocabulary. As in CLIP, the end-of-text token has the
# largest id, so that `argmax(token_ids)` pools at the end token.
CLIP_MERGES = ["a i", "p l", "n e</w>", "p o", "r t</w>", "ai r", "pl a"]
CLIP_MERGES += ["po rt</w>", "pla ne</w>"]


def write_clip_tokenizer(preset_dir):
    """Write `tokenizer/` as in the FLUX.1 repos; return its size."""
    tokens = []
    for merge in CLIP_MERGES:
        a, b = merge.split(" ")
        tokens.extend([a, b, a + b])
    tokens = sorted(set(tokens)) + ["<|startoftext|>", "<|endoftext|>"]
    vocab = {token: i for i, token in enumerate(tokens)}
    folder = os.path.join(preset_dir, "tokenizer")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    with open(os.path.join(folder, "merges.txt"), "w") as f:
        f.write("#version: 0.2\n" + "\n".join(CLIP_MERGES) + "\n")
    with open(os.path.join(folder, "tokenizer_config.json"), "w") as f:
        json.dump(
            {
                "bos_token": "<|startoftext|>",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "unk_token": "<|endoftext|>",
                "model_max_length": 8,
                "do_lower_case": True,
            },
            f,
        )
    return len(vocab)


def write_t5_tokenizer(preset_dir, test_data_dir):
    """Write `tokenizer_2/spiece.model`; return the vocabulary size."""
    folder = os.path.join(preset_dir, "tokenizer_2")
    os.makedirs(folder, exist_ok=True)
    proto = os.path.join(test_data_dir, "t5_test_vocab.spm")
    shutil.copy(proto, os.path.join(folder, "spiece.model"))
    return T5Tokenizer(proto=proto).vocabulary_size()


def save_tiny_flux_pipeline(preset_dir, test_data_dir, guidance_embeds=False):
    """Save a tiny, random `FluxPipeline` repo, with every component."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    clip_vocab_size = write_clip_tokenizer(preset_dir)
    t5_vocab_size = write_t5_tokenizer(preset_dir, test_data_dir)
    tiny_clip_text_model(vocab_size=clip_vocab_size).save_pretrained(
        os.path.join(preset_dir, "text_encoder")
    )
    tiny_t5_encoder_model(vocab_size=t5_vocab_size).save_pretrained(
        os.path.join(preset_dir, "text_encoder_2")
    )
    tiny_autoencoder_kl().save_pretrained(os.path.join(preset_dir, "vae"))
    torch.manual_seed(0)
    transformer = diffusers.FluxTransformer2DModel(
        **{
            **TINY_KWARGS,
            # 4 VAE latent channels packed into 2x2 patches.
            "in_channels": 16,
            "joint_attention_dim": 24,
            "pooled_projection_dim": 16,
        },
        guidance_embeds=guidance_embeds,
    ).eval()
    with torch.no_grad():
        for param in transformer.parameters():
            param.normal_(0.0, 0.1)
    transformer.save_pretrained(os.path.join(preset_dir, "transformer"))
    model_index = {
        "_class_name": "FluxPipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_2": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "tokenizer_2": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    with open(os.path.join(preset_dir, "model_index.json"), "w") as f:
        json.dump(model_index, f)
    diffusers.FlowMatchEulerDiscreteScheduler(
        shift=3.0 if guidance_embeds else 1.0,
        use_dynamic_shifting=guidance_embeds,
    ).save_pretrained(os.path.join(preset_dir, "scheduler"))


def run_flux_pipeline(preset_dir, prompt, noise, num_steps, guidance_scale):
    """Run diffusers' `FluxPipeline` on token ids, from packed noise."""
    import torch

    diffusers = pytest.importorskip("diffusers")
    pipe = diffusers.FluxPipeline(
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(
            preset_dir, subfolder="scheduler"
        ),
        vae=diffusers.AutoencoderKL.from_pretrained(
            preset_dir, subfolder="vae"
        ),
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        transformer=diffusers.FluxTransformer2DModel.from_pretrained(
            preset_dir, subfolder="transformer"
        ),
    )
    transformers = pytest.importorskip("transformers")
    clip = transformers.CLIPTextModel.from_pretrained(
        os.path.join(preset_dir, "text_encoder")
    ).eval()
    t5 = transformers.T5EncoderModel.from_pretrained(
        os.path.join(preset_dir, "text_encoder_2")
    ).eval()
    batch, height, width, channels = noise.shape
    with torch.no_grad():
        # As `FluxPipeline.encode_prompt`: the pooled CLIP output and the
        # T5 hidden states, padding included.
        pooled = clip(
            torch.from_numpy(prompt["clip_l"].astype("int64"))
        ).pooler_output
        text = t5(
            torch.from_numpy(prompt["t5"].astype("int64"))
        ).last_hidden_state
        image = pipe(
            prompt_embeds=text,
            pooled_prompt_embeds=pooled,
            height=height * 2 * pipe.vae_scale_factor,
            width=width * 2 * pipe.vae_scale_factor,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            latents=torch.from_numpy(
                noise.reshape(batch, height * width, channels)
            ),
            output_type="np",
        ).images
    return np.round(np.clip(image, 0, 1) * 255).astype("uint8")


class ConvertFluxPipelineTest(TestCase):
    def test_text_to_image_matches_diffusers(self):
        import keras

        for guidance_embeds in (False, True):
            preset_dir = self.get_temp_dir()
            save_tiny_flux_pipeline(
                preset_dir,
                self.get_test_data_dir(),
                guidance_embeds=guidance_embeds,
            )
            for cls in (FluxTextToImage, TextToImage):
                text_to_image = cls.from_preset(
                    preset_dir, image_shape=(32, 32, 3)
                )
                self.assertIsInstance(text_to_image, FluxTextToImage)
            # FLUX.1 [dev] shifts its schedule with the resolution.
            self.assertEqual(
                text_to_image.use_dynamic_shifting, guidance_embeds
            )
            backbone = text_to_image.backbone
            self.assertIsInstance(backbone.clip_l, CLIPTextEncoder)
            self.assertIsInstance(backbone.t5, T5Encoder)
            self.assertIsInstance(backbone.vae, VAEBackbone)
            self.assertFalse(text_to_image.has_task_weights())

            guidance_scale = 3.5 if guidance_embeds else None
            num_steps = 3
            image = text_to_image.generate(
                "airplane",
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=0,
            )
            self.assertEqual(image.shape, (32, 32, 3))
            # The noise `generate(..., seed=0)` starts from.
            noise = keras.random.normal(
                (1,) + text_to_image.latent_shape[1:], dtype="float32", seed=0
            )
            prompt = {
                k: ops.convert_to_numpy(v)
                for k, v in text_to_image.preprocessor.generate_preprocess(
                    ["airplane"]
                ).items()
            }
            expected = run_flux_pipeline(
                preset_dir,
                prompt,
                ops.convert_to_numpy(noise),
                num_steps,
                guidance_scale or 0.0,
            )[0]
            diff = np.abs(image.astype("int32") - expected.astype("int32"))
            self.assertLessEqual(diff.mean(), 0.5 if running_on_gpu() else 0.1)

            # Saved as a KerasHub preset, everything is in the backbone
            # weights, and both tokenizers are saved.
            save_dir = os.path.join(self.get_temp_dir(), "saved")
            text_to_image.save_to_preset(save_dir)
            self.assertFalse(
                os.path.exists(os.path.join(save_dir, "task.weights.h5"))
            )
            restored = FluxTextToImage.from_preset(save_dir)
            restored_image = restored.generate(
                "airplane",
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=0,
            )
            self.assertAllClose(image, restored_image)

    def test_dtype_reaches_components(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux_pipeline(preset_dir, self.get_test_data_dir())
        backbone = FluxBackbone.from_preset(
            preset_dir, dtype="bfloat16", image_shape=(32, 32, 3)
        )
        for model in (backbone, backbone.clip_l, backbone.t5, backbone.vae):
            self.assertEqual(model.dtype_policy.name, "bfloat16")

    def test_transformer_only_repo_has_no_task(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux(preset_dir)
        backbone = FluxBackbone.from_preset(preset_dir)
        self.assertIsNone(backbone.clip_l)
        self.assertIsNone(backbone.t5)
        self.assertIsNone(backbone.vae)
        with self.assertRaisesRegex(ValueError, "no `tokenizer` component"):
            TextToImage.from_preset(preset_dir)

    def test_tokenizers(self):
        preset_dir = self.get_temp_dir()
        write_clip_tokenizer(preset_dir)
        write_t5_tokenizer(preset_dir, self.get_test_data_dir())
        clip_tokenizer = convert_flux.convert_tokenizer(
            CLIPTokenizer, preset_dir
        )
        self.assertTrue(clip_tokenizer.pad_with_end_token)
        self.assertEqual(clip_tokenizer.config_file, "clip_l_tokenizer.json")
        self.assertEqual(
            clip_tokenizer.end_token_id, clip_tokenizer.vocabulary_size() - 1
        )
        t5_tokenizer = convert_flux.convert_tokenizer(T5Tokenizer, preset_dir)
        self.assertEqual(t5_tokenizer.config_file, "t5_tokenizer.json")
        with self.assertRaisesRegex(ValueError, "Received: Backbone"):
            convert_flux.convert_tokenizer(Backbone, preset_dir)

    def test_clip_tokenizer_from_tokenizer_json(self):
        # transformers 5 saves the CLIP tokenizer as `tokenizer.json` only.
        preset_dir = self.get_temp_dir()
        write_clip_tokenizer(preset_dir)
        folder = os.path.join(preset_dir, "tokenizer")
        expected = convert_flux.convert_tokenizer(CLIPTokenizer, preset_dir)
        with open(os.path.join(folder, "vocab.json")) as f:
            vocab = json.load(f)
        with open(os.path.join(folder, "tokenizer.json"), "w") as f:
            merges = [merge.split(" ") for merge in CLIP_MERGES]
            json.dump({"model": {"vocab": vocab, "merges": merges}}, f)
        os.remove(os.path.join(folder, "vocab.json"))
        os.remove(os.path.join(folder, "merges.txt"))
        tokenizer = convert_flux.convert_tokenizer(CLIPTokenizer, preset_dir)
        self.assertAllEqual(tokenizer("airplane"), expected("airplane"))

    def test_missing_spiece_model_raises(self):
        preset_dir = self.get_temp_dir()
        os.makedirs(os.path.join(preset_dir, "tokenizer_2"))
        with self.assertRaisesRegex(ValueError, "spiece.model"):
            convert_flux.convert_tokenizer(T5Tokenizer, preset_dir)

    def test_wrong_component_class_raises(self):
        preset_dir = self.get_temp_dir()
        save_tiny_flux(preset_dir)
        with open(os.path.join(preset_dir, "model_index.json")) as f:
            model_index = json.load(f)
        model_index["vae"] = ["diffusers", "AutoencoderKLFlux2"]
        with open(os.path.join(preset_dir, "model_index.json"), "w") as f:
            json.dump(model_index, f)
        loader = preset_utils.get_preset_loader(preset_dir)
        with self.assertRaisesRegex(ValueError, "`AutoencoderKL`"):
            convert_flux.load_components(loader, load_weights=False)
