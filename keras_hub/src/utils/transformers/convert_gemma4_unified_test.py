import json
import os

import numpy as np
from keras import ops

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
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    tiny_hf_unified_text_config,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_gemma4_assistant
from keras_hub.src.utils.transformers import convert_gemma4_unified
from keras_hub.src.utils.transformers.convert_mobile_bert_test import (
    write_hf_preset,
)


class ConvertGemma4UnifiedTest(TestCase):
    def _base_text_cfg(self, **overrides):
        return tiny_hf_unified_text_config(**overrides)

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
        self.assertFalse(
            hasattr(convert_gemma4_assistant, "check_backbone_class")
        )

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
        out = convert_gemma4_assistant.convert_backbone_config(cfg)
        self.assertEqual(out["num_kv_shared_layers"], 4)

    def _write_processor_preset(self, transformers_config, processor_config):
        return write_hf_preset(
            self.get_temp_dir(),
            transformers_config,
            extra_files={"processor_config.json": processor_config},
        )

    def _image_processor(self, **overrides):
        proc = {
            "do_resize": True,
            "do_rescale": True,
            "rescale_factor": 1 / 255.0,
            "do_normalize": False,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
        proc.update(overrides)
        return proc

    def test_converter_config_loaders(self):
        cfg = self._base_unified_cfg()
        video_proc = {
            **self._image_processor(do_normalize=True),
            "num_frames": 4,
            "max_soft_tokens": 70,
            "patch_size": 4,
            "pooling_kernel_size": 2,
        }
        processor_config = {
            "image_processor": self._image_processor(max_soft_tokens=140),
            "video_processor": video_proc,
            "feature_extractor": {
                "audio_samples_per_token": 16,
                "sampling_rate": 16000,
            },
        }
        preset = self._write_processor_preset(cfg, processor_config)

        image = convert_gemma4_unified.load_image_converter_config(preset, cfg)
        self.assertEqual(image["patch_size"], 4)
        self.assertEqual(image["pooling_kernel_size"], 2)
        self.assertEqual(image["max_soft_tokens"], 140)
        self.assertAllClose(image["scale"], [1 / 255.0] * 3)
        self.assertAllClose(image["offset"], [0.0] * 3)

        audio = convert_gemma4_unified.load_audio_converter_config(preset, cfg)
        self.assertEqual(
            audio, {"audio_samples_per_token": 16, "sampling_rate": 16000}
        )

        video = convert_gemma4_unified.load_video_converter_config(preset, cfg)
        self.assertEqual(video["num_frames"], 4)
        self.assertEqual(video["max_soft_tokens"], 70)
        self.assertAllClose(video["scale"], [2 / 255.0] * 3)
        self.assertAllClose(video["offset"], [-1.0] * 3)

        pre = convert_gemma4_unified.load_preprocessor_config(preset, cfg)
        self.assertEqual(pre["audio_input_feat_size"], 16)
        self.assertEqual(pre["num_frames_per_video"], 4)
        self.assertEqual(pre["num_vision_tokens_per_frame"], 70)
        # Same resolution as the image converter.
        self.assertEqual(pre["num_vision_tokens_per_image"], 140)

    def test_num_vision_tokens_per_image_matches_image_converter(self):
        cfg = self._base_unified_cfg()
        cases = {
            "max_soft_tokens": ({"max_soft_tokens": 140}, {}, 140),
            "image_seq_length": ({}, {"image_seq_length": 70}, 70),
            "vision_num_soft_tokens": ({}, {}, 280),
        }
        for name, (image_extra, top_extra, want) in cases.items():
            processor_config = {
                "image_processor": self._image_processor(**image_extra),
                **top_extra,
            }
            preset = self._write_processor_preset(cfg, processor_config)
            image = convert_gemma4_unified.load_image_converter_config(
                preset, cfg
            )
            pre = convert_gemma4_unified.load_preprocessor_config(preset, cfg)
            self.assertEqual(image["max_soft_tokens"], want, msg=name)
            self.assertEqual(pre["num_vision_tokens_per_image"], want, msg=name)

    def test_do_resize_false_and_null_subconfigs(self):
        cfg = self._base_unified_cfg()
        preset = self._write_processor_preset(
            cfg,
            {
                "image_processor": self._image_processor(
                    do_resize=False, do_rescale=False
                )
            },
        )
        # `do_resize=False` is rejected even with no rescale/normalize.
        with self.assertRaisesRegex(ValueError, "do_resize=False"):
            convert_gemma4_unified.load_image_converter_config(preset, cfg)

        preset = self._write_processor_preset(
            cfg, {"image_processor": None, "video_processor": None}
        )
        image = convert_gemma4_unified.load_image_converter_config(preset, cfg)
        # No processor section: HF defaults (rescale by 1 / 255 only).
        self.assertAllClose(image["scale"], [1 / 255.0] * 3)
        self.assertAllClose(image["offset"], [0.0] * 3)
        self.assertIsNone(
            convert_gemma4_unified.load_video_converter_config(preset, cfg)
        )
        pre = convert_gemma4_unified.load_preprocessor_config(preset, cfg)
        self.assertNotIn("num_frames_per_video", pre)

        # Missing `image_processor` key: the top-level dict is used, and a
        # top level without processor keys does not raise.
        preset = self._write_processor_preset(cfg, {"image_seq_length": 70})
        image = convert_gemma4_unified.load_image_converter_config(preset, cfg)
        self.assertEqual(image["max_soft_tokens"], 70)
        self.assertAllClose(image["scale"], [1 / 255.0] * 3)

    def test_partial_processor_sections_use_hf_defaults(self):
        # HF fills omitted flags from its processor class defaults, so a
        # section without `do_resize` still normalizes.
        cfg = self._base_unified_cfg()
        video_shape = {
            "num_frames": 4,
            "max_soft_tokens": 70,
            "patch_size": 4,
            "pooling_kernel_size": 2,
        }
        preset = self._write_processor_preset(
            cfg,
            {
                "image_processor": {
                    "do_normalize": True,
                    "image_mean": [0.5] * 3,
                    "image_std": [0.5] * 3,
                    "max_soft_tokens": 4,
                },
                "video_processor": video_shape,
            },
        )
        image = convert_gemma4_unified.load_image_converter_config(preset, cfg)
        self.assertAllClose(image["scale"], [(1 / 255.0) / 0.5] * 3)
        self.assertAllClose(image["offset"], [-1.0] * 3)
        video = convert_gemma4_unified.load_video_converter_config(preset, cfg)
        self.assertAllClose(video["scale"], [1 / 255.0] * 3)
        self.assertAllClose(video["offset"], [0.0] * 3)

    def test_local_rope_theta_falls_back_to_rope_theta(self):
        text_cfg = self._base_text_cfg(
            rope_theta=12345.0,
            rope_parameters={
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                },
            },
        )
        out = convert_gemma4_unified.convert_backbone_config(
            self._base_unified_cfg(text_config=text_cfg)
        )
        self.assertEqual(out["local_rope_wavelength"], 12345.0)
        self.assertEqual(out["global_rope_wavelength"], 1000000.0)

    def test_convert_weights_tiny_safetensors(self):
        """Weights round-trip from a tiny HF safetensors file."""
        cfg = self._base_unified_cfg()

        class _RecordingLoader:
            """Records `port_weight` calls; every probed key 'exists'."""

            def __init__(self):
                self.calls = []

            def get_tensor(self, key):
                return np.zeros((1,), dtype="float32")

            def port_weight(self, keras_variable, hf_weight_key, hook_fn=None):
                self.calls.append((keras_variable, hf_weight_key, hook_fn))

        def apply(hook_fn, tensor, shape):
            return tensor if hook_fn is None else hook_fn(tensor, list(shape))

        def hf_tensor_for(shape, hook_fn, rng):
            # Find an HF layout the hook maps onto the Keras shape: identity,
            # a transpose, a flat reshape, or the stacked `(n, 2, d)`
            # positional table.
            size = int(np.prod(shape))
            candidates = [tuple(shape), tuple(reversed(shape))]
            if len(shape) >= 2:
                candidates.append((size // shape[-1], shape[-1]))
            if len(shape) == 2:
                candidates.append((shape[0], 2, shape[1]))
            for candidate in candidates:
                tensor = rng.standard_normal(candidate).astype("float32")
                try:
                    out = apply(hook_fn, tensor, shape)
                except (ValueError, IndexError):
                    # Wrong layout: reshape/transpose (ValueError) or the
                    # `x[:, i, :]` positional hook on a 2-D tensor.
                    continue
                if tuple(np.shape(out)) == tuple(shape):
                    return tensor
            raise AssertionError(f"No HF layout found for shape {shape}.")

        source = Gemma4UnifiedBackbone(
            **convert_gemma4_unified.convert_backbone_config(cfg)
        )
        recorder = _RecordingLoader()
        convert_gemma4_unified.convert_weights(source, recorder, cfg)
        self.assertGreater(len(recorder.calls), 0)

        index = {id(w): i for i, w in enumerate(source.weights)}
        rng = np.random.default_rng(0)
        hf_weights, expected = {}, {}
        for variable, key, hook_fn in recorder.calls:
            shape = tuple(variable.shape)
            if key not in hf_weights:
                hf_weights[key] = hf_tensor_for(shape, hook_fn, rng)
            expected[index[id(variable)]] = apply(
                hook_fn, hf_weights[key], shape
            )
        # Every modality is covered by the mapping.
        keys = set(hf_weights)
        self.assertIn("model.language_model.embed_tokens.weight", keys)
        self.assertIn("model.embed_audio.embedding_projection.weight", keys)
        self.assertIn("model.embed_vision.embedding_projection.weight", keys)

        preset = write_hf_preset(self.get_temp_dir(), cfg, weights=hf_weights)
        backbone = Gemma4UnifiedBackbone.from_preset(preset)
        for i, want in expected.items():
            self.assertAllClose(
                ops.convert_to_numpy(backbone.weights[i]), want, atol=0.0
            )
        # `expected` reuses the converter's own hooks, so it cannot catch a
        # wrong hook. Pin the HF layout of one weight per kind independently.
        vision = backbone.vision_encoder
        independent = [
            (
                backbone.get_layer("token_embedding").embeddings,
                hf_weights["model.language_model.embed_tokens.weight"],
            ),
            (
                backbone.get_layer("final_normalization").scale,
                hf_weights["model.language_model.norm.weight"],
            ),
            (
                backbone.audio_encoder.embedding_projection.kernel,
                hf_weights["model.embed_audio.embedding_projection.weight"].T,
            ),
            (
                vision.get_layer("embedding_projection").kernel,
                hf_weights["model.embed_vision.embedding_projection.weight"].T,
            ),
        ]
        pos_key = next(k for k in hf_weights if k.endswith(".pos_embedding"))
        independent += [
            (
                vision.get_layer("pos_embedding_x").embeddings,
                hf_weights[pos_key][:, 0, :],
            ),
            (
                vision.get_layer("pos_embedding_y").embeddings,
                hf_weights[pos_key][:, 1, :],
            ),
        ]
        for variable, want in independent:
            self.assertAllClose(
                ops.convert_to_numpy(variable),
                want,
                atol=0.0,
                msg=variable.path,
            )
