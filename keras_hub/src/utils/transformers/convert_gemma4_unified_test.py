import json
import os

import numpy as np

from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_embedder import (
    Gemma4UnifiedAudioEmbedder,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_vision_embedder import (
    Gemma4UnifiedVisionEmbedder,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_gemma4_assistant
from keras_hub.src.utils.transformers import convert_gemma4_unified


class ConvertGemma4UnifiedTest(TestCase):
    def _base_text_cfg(self, **overrides):
        cfg = {
            "vocab_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "head_dim": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 16,
            "rms_norm_eps": 1e-6,
            "attention_k_eq_v": True,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                },
            },
        }
        cfg.update(overrides)
        return cfg

    def _base_unified_cfg(self, **overrides):
        cfg = {
            "model_type": "gemma4_unified",
            "text_config": self._base_text_cfg(),
            "vision_config": {
                "mm_embed_dim": 24,
                "mm_posemb_size": 8,
                "patch_size": 4,
                "pooling_kernel_size": 2,
                "rms_norm_eps": 1e-6,
            },
            "audio_config": {
                "audio_embed_dim": 16,
                "rms_norm_eps": 1e-6,
            },
        }
        cfg.update(overrides)
        return cfg

    def test_transformers_513_vision_fallbacks_and_dtype(self):
        """Missing model_patch_size/num_soft_tokens derive cleanly."""
        cfg = self._base_unified_cfg()
        out = convert_gemma4_unified.convert_backbone_config(
            cfg, dtype="bfloat16"
        )
        ve = out["vision_encoder"]
        ae = out["audio_encoder"]
        self.assertIsInstance(ve, Gemma4UnifiedVisionEmbedder)
        self.assertIsInstance(ae, Gemma4UnifiedAudioEmbedder)
        self.assertEqual(ve.model_patch_size, 8)
        self.assertEqual(ve.hidden_dim, 24)
        self.assertEqual(ve.output_dim, 16)
        self.assertEqual(ve.compute_dtype, "bfloat16")
        self.assertEqual(ae.compute_dtype, "bfloat16")
        self.assertEqual(out["dtype"], "bfloat16")

    def test_from_preset_bfloat16_propagates_dtype_to_backbone(self):
        preset_dir = self.get_temp_dir()
        cfg = self._base_unified_cfg()
        with open(os.path.join(preset_dir, "config.json"), "w") as f:
            json.dump(cfg, f)
        bb = Gemma4UnifiedBackbone.from_preset(
            preset_dir, load_weights=False, dtype="bfloat16"
        )
        self.assertEqual(bb.dtype_policy.name, "bfloat16")
        self.assertEqual(bb.vision_encoder.dtype_policy.name, "bfloat16")
        self.assertEqual(bb.audio_encoder.dtype_policy.name, "bfloat16")

    def test_null_subconfigs_k_eq_v_false_and_null_rope_sliding_window(self):
        cfg = self._base_unified_cfg(
            vision_config=None,
            audio_config=None,
            text_config=self._base_text_cfg(
                attention_k_eq_v=False,
                sliding_window=None,
                rope_parameters={
                    "full_attention": {
                        "rope_type": "default",
                        "partial_rotary_factor": None,
                    }
                },
            ),
        )
        out = convert_gemma4_unified.convert_backbone_config(cfg)
        self.assertIsNone(out["vision_encoder"])
        self.assertIsNone(out["audio_encoder"])
        self.assertIsNone(out["num_global_key_value_heads"])
        self.assertFalse(out["use_sliding_window_attention"])
        self.assertEqual(out["sliding_window_size"], 512)
        self.assertEqual(out["global_rope_partial_rotary_factor"], 1.0)

    def test_text_only_missing_processor_config(self):
        preset_dir = self.get_temp_dir()
        cfg = {"model_type": "gemma4_unified_text", **self._base_text_cfg()}
        with open(os.path.join(preset_dir, "config.json"), "w") as f:
            json.dump(cfg, f)
        self.assertIsNone(
            convert_gemma4_unified.load_video_converter_config(preset_dir, cfg)
        )
        self.assertEqual(
            convert_gemma4_unified.load_preprocessor_config(preset_dir, cfg),
            {},
        )

    def test_vision_prefix_probes_patch_dense(self):
        """Probes patch_dense.weight so 5.10 and >=5.13 layouts both resolve."""

        class _FakeLoader:
            def __init__(self, keys):
                self._keys = set(keys)

            def get_tensor(self, key):
                if key not in self._keys:
                    raise KeyError(key)
                return np.zeros((1,), dtype="float32")

        loader_510 = _FakeLoader(
            [
                "model.embed_vision.embedding_projection.weight",
                "model.vision_embedder.patch_dense.weight",
            ]
        )
        loader_513 = _FakeLoader(
            [
                "model.embed_vision.embedding_projection.weight",
                "model.embed_vision.patch_dense.weight",
            ]
        )
        self.assertEqual(
            convert_gemma4_unified._resolve_vision_embedder_prefix(loader_510),
            "model.vision_embedder",
        )
        self.assertEqual(
            convert_gemma4_unified._resolve_vision_embedder_prefix(loader_513),
            "model.embed_vision",
        )

    def test_assistant_backbone_class_and_kv_shared_layers(self):
        self.assertIs(convert_gemma4_assistant.backbone_cls, Gemma4Backbone)
        with self.assertRaises(KeyError):
            convert_gemma4_assistant.check_backbone_class({})

        cfg = {
            "model_type": "gemma4_unified_assistant",
            "text_config": self._base_text_cfg(
                num_hidden_layers=4,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                num_kv_shared_layers=0,
            ),
        }
        self.assertIs(
            convert_gemma4_assistant.check_backbone_class(cfg), Gemma4Backbone
        )
        out = convert_gemma4_assistant.convert_backbone_config(cfg)
        self.assertEqual(out["num_kv_shared_layers"], 4)
