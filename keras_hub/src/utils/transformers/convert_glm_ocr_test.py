import json
import os

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.glm_ocr.glm_ocr_causal_lm import GlmOcrCausalLM
from keras_hub.src.models.glm_ocr.glm_ocr_image_converter import (
    GlmOcrImageConverter,
)
from keras_hub.src.models.glm_ocr.glm_ocr_tokenizer import GlmOcrTokenizer
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import (
    _mrope_positions,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.transformers import convert_glm_ocr

try:
    import torch
    from safetensors.torch import load_file
    from safetensors.torch import save_file
    from transformers import GlmOcrConfig
    from transformers import GlmOcrForConditionalGeneration
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(
    torch is None, reason="Requires torch, safetensors and transformers."
)


def _atol():
    # GPUs run float32 matmuls in TF32. The shared Qwen3-VL layers drift by up
    # to 2.7e-3 on A100.
    return 5e-3 if running_on_gpu() else 1e-5


def _tiny_config(tie=False):
    return {
        "model_type": "glm_ocr",
        "image_token_id": 31,
        "tie_word_embeddings": tie,
        "text_config": {
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_nextn_predict_layers": 1,
            "head_dim": 16,
            "hidden_act": "silu",
            "attention_bias": False,
            "attention_dropout": 0.1,
            "rms_norm_eps": 2e-5,
            "tie_word_embeddings": tie,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1500.0,
                "mrope_section": [2, 3, 3],
            },
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "out_hidden_size": 16,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "hidden_act": "silu",
            "attention_bias": True,
            "attention_dropout": 0.0,
            "rms_norm_eps": 3e-5,
            "rope_parameters": {"rope_type": "axial", "rope_theta": 2000.0},
        },
    }


class GlmOcrConverterTest(TestCase):
    def _write_json(self, path, name, content):
        with open(os.path.join(path, name), "w") as f:
            json.dump(content, f)

    def _write_preprocessor_files(self, path):
        special = [
            "<|endoftext|>",
            "<|user|>",
            "<|begin_of_image|>",
            "<|end_of_image|>",
            "<|video|>",
            "<think>",
        ]
        self._write_json(
            path,
            "tokenizer.json",
            {
                "model": {
                    "vocab": {"Ġ": 0, "a": 1, "Ġa": 2},
                    "merges": [["Ġ", "a"]],
                },
                "added_tokens": [
                    {"id": 3 + i, "content": token, "special": i < 4}
                    for i, token in enumerate(special)
                ]
                + [{"id": 31, "content": "<|image|>", "special": False}],
            },
        )
        processor = {
            "size": {"shortest_edge": 16, "longest_edge": 512},
            "image_mean": [0.5, 0.25, 0.125],
            "image_std": [0.5, 0.5, 0.25],
            "rescale_factor": 0.01,
            "resample": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "merge_size": 2,
        }
        self._write_json(path, "preprocessor_config.json", processor)
        return processor

    def _save_tiny(self, tie=False):
        config = GlmOcrConfig(**_tiny_config(tie), attn_implementation="eager")
        torch.manual_seed(239)
        hf = GlmOcrForConditionalGeneration(config).eval()
        with torch.no_grad():
            for name, param in hf.named_parameters():
                param.copy_(torch.randn_like(param) * 0.2)
                if "norm" in name and name.endswith(".weight"):
                    param.add_(1)
        path = os.path.join(self.get_temp_dir(), f"tiny_{tie}")
        hf.save_pretrained(path)
        weights_path = os.path.join(path, "model.safetensors")
        weights = load_file(weights_path)
        weights["model.language_model.layers.2.eh_proj.weight"] = torch.randn(
            16, 32
        )
        weights["model.language_model.layers.2.embed_tokens.weight"] = (
            torch.randn(32, 16)
        )
        save_file(weights, weights_path, metadata={"format": "pt"})
        return path, hf

    @requires_torch
    def test_causal_lm_logits_match_hf_with_image(self):
        grid = [1, 4, 4]
        pixels = np.random.default_rng(239).standard_normal(
            (1, 16, 2, 2, 2, 3), dtype=np.float32
        )
        hf_pixels = pixels[0].transpose(0, 4, 1, 2, 3).reshape(16, -1)
        token_ids = np.array([[1, 5, 31, 31, 31, 31, 6, 2]], "int32")
        token_types = (token_ids == 31).astype("int32")
        position_ids = _mrope_positions(token_types[0].tolist(), [grid], [], 2)
        for tie in (False, True):
            with self.subTest(tie=tie):
                path, hf = self._save_tiny(tie)
                self._write_preprocessor_files(path)
                model = CausalLM.from_preset(path)
                self.assertIsInstance(model, GlmOcrCausalLM)
                self.assertIsInstance(model.backbone, GlmOcrBackbone)
                with torch.no_grad():
                    expected = hf(
                        input_ids=torch.from_numpy(token_ids).long(),
                        pixel_values=torch.from_numpy(hf_pixels),
                        image_grid_thw=torch.tensor([grid]),
                        mm_token_type_ids=torch.from_numpy(token_types),
                        use_cache=False,
                    ).logits
                actual = model(
                    {
                        "token_ids": token_ids,
                        "padding_mask": np.ones_like(token_ids),
                        "position_ids": np.array([position_ids], "int32"),
                        "pixel_values": pixels,
                        "image_grid_thw": np.array([[grid]], "int32"),
                        "vision_indices": np.array([[2, 3, 4, 5]], "int32"),
                    }
                )
                self.assertGreater(expected.abs().max().item(), 1.0)
                # TF32 matmuls drift by up to 5.12e-3 here on TensorFlow GPU.
                atol = 1e-2 if running_on_gpu() else 1e-5
                self.assertAllClose(actual, expected, atol=atol, rtol=0)

    @requires_torch
    def test_bfloat16_gate_up_kernels(self):
        _, hf = self._save_tiny()
        hf.to(torch.bfloat16)
        for max_shard_size in ("5GB", "2KB"):
            path = os.path.join(self.get_temp_dir(), max_shard_size)
            hf.save_pretrained(path, max_shard_size=max_shard_size)
            self.assertEqual(
                os.path.isfile(
                    os.path.join(path, "model.safetensors.index.json")
                ),
                max_shard_size == "2KB",
            )
            for dtype in ("float32", "bfloat16"):
                with self.subTest(max_shard_size=max_shard_size, dtype=dtype):
                    model = GlmOcrBackbone.from_preset(path, dtype=dtype)
                    for layer, hf_layer in zip(
                        model.transformer_layers, hf.model.language_model.layers
                    ):
                        gate, up = (
                            hf_layer.mlp.gate_up_proj.weight.detach().chunk(2)
                        )
                        for kernel, expected in (
                            (layer._feedforward_gate_dense.kernel, gate),
                            (layer._feedforward_intermediate_dense.kernel, up),
                        ):
                            self.assertEqual(kernel.dtype, dtype)
                            self.assertAllEqual(
                                ops.cast(kernel, "float32"), expected.T.float()
                            )

    def test_backbone_config_accepts_loader_keywords(self):
        config = convert_glm_ocr.convert_backbone_config(
            _tiny_config(),
            cls=GlmOcrBackbone,
            dtype="bfloat16",
            load_weights=False,
        )
        self.assertEqual(config["dtype"], "bfloat16")
        self.assertEqual(config["vision_encoder"].compute_dtype, "bfloat16")

    @requires_torch
    def test_text_only_backbone(self):
        path, hf = self._save_tiny()
        model = GlmOcrBackbone.from_preset(path, vision_encoder=None)
        self.assertIsNone(model.vision_encoder)
        ids = np.array([[1, 2, 3, 4]], "int32")
        with torch.no_grad():
            expected = hf.model(
                input_ids=torch.from_numpy(ids).long(), use_cache=False
            ).last_hidden_state
        actual = model({"token_ids": ids, "padding_mask": np.ones_like(ids)})
        self.assertAllClose(actual, expected, atol=_atol(), rtol=0)

    @requires_torch
    def test_skipped_checkpoint_keys(self):
        path, _ = self._save_tiny(tie=True)
        weights_path = os.path.join(path, "model.safetensors")
        weights = load_file(weights_path)
        # A second multi-token prediction layer and a redundant tied head.
        weights["model.language_model.layers.3.eh_proj.weight"] = torch.zeros(
            16, 32
        )
        weights["lm_head.weight"] = torch.zeros(32, 16)
        save_file(weights, weights_path, metadata={"format": "pt"})
        with self.assertRaisesRegex(ValueError, r"unexpected: .*layers\.3\."):
            GlmOcrBackbone.from_preset(path)

        config_path = os.path.join(path, "config.json")
        with open(config_path) as f:
            config = json.load(f)
        config["text_config"]["num_nextn_predict_layers"] = 2
        self._write_json(path, "config.json", config)
        self.assertIsInstance(GlmOcrBackbone.from_preset(path), GlmOcrBackbone)

    @requires_torch
    def test_checkpoint_key_errors(self):
        path, _ = self._save_tiny()
        weights_path = os.path.join(path, "model.safetensors")
        weights = load_file(weights_path)
        missing = "model.visual.blocks.0.attn.q_norm.weight"
        del weights[missing]
        del weights["lm_head.weight"]
        extra = "model.language_model.layers.3.eh_proj.weight"
        weights[extra] = torch.zeros(16, 32)
        save_file(weights, weights_path, metadata={"format": "pt"})
        with self.assertRaisesRegex(
            ValueError,
            rf"Missing: .*lm_head\.weight.*{missing}.*unexpected: .*{extra}",
        ):
            GlmOcrBackbone.from_preset(path)

    def test_config_and_class_detection_without_weights(self):
        path = self.get_temp_dir()
        config = _tiny_config()
        self._write_json(path, "config.json", config)
        model = Backbone.from_preset(path, load_weights=False, dtype="bfloat16")
        self.assertIsInstance(model, GlmOcrBackbone)
        self.assertEqual(model.compute_dtype, "bfloat16")
        self.assertEqual(model.vision_encoder.compute_dtype, "bfloat16")
        self.assertEqual(model.rope_max_wavelength, 1500.0)
        self.assertEqual(model.vision_encoder.rope_max_wavelength, 2000.0)
        self.assertEqual(model.dropout, 0.1)
        self.assertEqual(model.layer_norm_epsilon, 2e-5)
        self.assertEqual(model.vision_encoder.layer_norm_epsilon, 3e-5)

    def test_legacy_rope_config(self):
        config = _tiny_config()
        for section, theta in (("text_config", 3000), ("vision_config", 4000)):
            subconfig = config[section]
            rope = subconfig.pop("rope_parameters")
            del rope["rope_theta"]
            subconfig["rope_scaling"] = rope
            subconfig["rope_theta"] = theta
        converted = convert_glm_ocr.convert_text_config(config)
        self.assertEqual(converted["rope_max_wavelength"], 3000)
        self.assertEqual(converted["mrope_section"], [2, 3, 3])
        converted = convert_glm_ocr.convert_vision_encoder_config(config)
        self.assertEqual(converted["rope_max_wavelength"], 4000)

    def test_causal_lm_class_detection_without_weights(self):
        path = self.get_temp_dir()
        self._write_json(path, "config.json", _tiny_config())
        self._write_preprocessor_files(path)
        model = CausalLM.from_preset(path, load_weights=False)
        self.assertIsInstance(model, GlmOcrCausalLM)
        self.assertIsInstance(
            model.preprocessor.image_converter, GlmOcrImageConverter
        )

    def test_text_only_config(self):
        path = self.get_temp_dir()
        config = _tiny_config()
        del config["vision_config"]
        self._write_json(path, "config.json", config)
        self._write_preprocessor_files(path)
        model = CausalLM.from_preset(path, load_weights=False)
        self.assertIsNone(model.backbone.vision_encoder)
        self.assertIsNone(model.preprocessor.image_converter)

    def test_num_key_value_heads_none(self):
        config = _tiny_config()
        config["text_config"]["num_key_value_heads"] = None
        converted = convert_glm_ocr.convert_text_config(config)
        self.assertEqual(converted["num_key_value_heads"], 2)

    def test_released_processor_layout(self):
        # The file layout and values of `zai-org/GLM-OCR`.
        path = self.get_temp_dir()
        config = _tiny_config()
        config["vision_config"]["patch_size"] = 14
        self._write_json(path, "config.json", config)
        shared = {
            "size": {"shortest_edge": 12544, "longest_edge": 9633792},
            "do_rescale": True,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
        }
        self._write_json(path, "preprocessor_config.json", shared)
        image_processor = {
            **shared,
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_resize": True,
            "resample": 3,
            "rescale_factor": 1 / 255,
        }
        self._write_json(
            path,
            "processor_config.json",
            {"image_processor": image_processor},
        )
        converter = GlmOcrImageConverter.from_preset(path)
        default = GlmOcrImageConverter()
        for name in (
            "patch_size",
            "temporal_patch_size",
            "spatial_merge_size",
            "min_pixels",
            "max_pixels",
            "interpolation",
            "antialias",
        ):
            self.assertEqual(getattr(converter, name), getattr(default, name))
        self.assertAllClose(converter.scale, default.scale, atol=1e-6, rtol=0)
        self.assertAllClose(converter.offset, default.offset, atol=1e-6, rtol=0)

    def test_unsupported_backbone_config(self):
        variants = (
            ("text_config", "hidden_act", "relu"),
            ("text_config", "attention_bias", True),
            ("text_config", "tie_word_embeddings", True),
            ("text_config.rope_parameters", "rope_type", "linear"),
            ("text_config.rope_parameters", "partial_rotary_factor", 0.5),
            ("text_config.rope_parameters", "mrope_interleaved", True),
            ("text_config.rope_parameters", "mrope_section", [2, 2, 2]),
            ("vision_config", "hidden_act", "relu"),
            ("vision_config", "attention_bias", False),
            ("vision_config", "attention_dropout", 0.1),
            ("vision_config", "head_dim", 4),
            ("vision_config", "patch_size", [2, 2]),
            ("vision_config", "temporal_patch_size", [2]),
            ("vision_config", "out_hidden_size", 32),
            ("vision_config.rope_parameters", "rope_type", "default"),
            ("vision_config.rope_parameters", "partial_rotary_factor", 0.5),
        )
        for section, key, value in variants:
            with self.subTest(section=section, key=key):
                config = _tiny_config()
                subconfig = config
                for part in section.split("."):
                    subconfig = subconfig[part]
                subconfig[key] = value
                with self.assertRaisesRegex(ValueError, key):
                    convert_glm_ocr.convert_backbone_config(config)

    def test_processor_config_overrides_preprocessor_config(self):
        path = self.get_temp_dir()
        self._write_json(path, "config.json", _tiny_config())
        processor = self._write_preprocessor_files(path)
        for key in ("resample", "rescale_factor"):
            with self.subTest(missing=key):
                self._write_json(
                    path,
                    "preprocessor_config.json",
                    {k: v for k, v in processor.items() if k != key},
                )
                with self.assertRaisesRegex(KeyError, key):
                    GlmOcrImageConverter.from_preset(path)
        # The released checkpoint keeps both keys in the nested dict only.
        self._write_json(
            path,
            "processor_config.json",
            {"image_processor": {"resample": 3, "rescale_factor": 0.02}},
        )
        converter = GlmOcrImageConverter.from_preset(path)
        self.assertEqual(converter.interpolation, "bicubic")
        self.assertAllClose(
            converter.scale, [0.04, 0.04, 0.08], atol=1e-6, rtol=0
        )

    def test_preprocessor_configs(self):
        path = self.get_temp_dir()
        config = _tiny_config()
        self._write_json(path, "config.json", config)
        processor = self._write_preprocessor_files(path)
        tokenizer = GlmOcrTokenizer.from_preset(path)
        self.assertAllEqual(
            tokenizer(" a<think><|image|><|user|>"), [2, 8, 31, 4]
        )
        self.assertEqual(tokenizer.end_token2_id, 4)
        self.assertIn(4, tokenizer.special_token_ids)
        self.assertNotIn(8, tokenizer.special_token_ids)
        converter = GlmOcrImageConverter.from_preset(path)
        self.assertEqual(converter.interpolation, "bilinear")
        self.assertEqual(converter.min_pixels, 16)
        self.assertEqual(converter.max_pixels, 512)
        self.assertAllClose(
            converter.scale, [0.02, 0.02, 0.04], atol=1e-6, rtol=0
        )
        self.assertAllClose(
            converter.offset, [-1.0, -0.5, -0.5], atol=1e-6, rtol=0
        )
        for key, value, error in (
            ("resample", 5, "resample"),
            ("do_resize", False, "do_resize"),
            ("do_rescale", False, "do_rescale"),
            ("do_normalize", False, "do_normalize"),
            ("do_convert_rgb", False, "do_convert_rgb"),
            ("do_center_crop", True, "do_center_crop"),
            ("default_to_square", True, "default_to_square"),
            ("patch_size", 4, "patch_size"),
            ("temporal_patch_size", 4, "temporal_patch_size"),
            ("merge_size", 4, "spatial_merge_size"),
            ("image_mean", [0.5], "image_mean"),
            ("image_std", [0.5], "image_std"),
        ):
            with self.subTest(key=key):
                self._write_json(
                    path, "preprocessor_config.json", {**processor, key: value}
                )
                with self.assertRaisesRegex(ValueError, error):
                    GlmOcrImageConverter.from_preset(path)
