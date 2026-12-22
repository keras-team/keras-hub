import json
import os
import tempfile

import numpy as np
import pytest
import torch
from absl.testing import parameterized
from keras import ops
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from transformers import Gemma4AudioConfig
from transformers import Gemma4Config
from transformers import Gemma4ForConditionalGeneration
from transformers import Gemma4TextConfig
from transformers import Gemma4VisionConfig

from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.models.gemma4.gemma4_causal_lm import Gemma4CausalLM
from keras_hub.src.models.gemma4.gemma4_tokenizer import Gemma4Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers.convert_gemma4 import (
    _build_sentencepiece_proto,
)
from keras_hub.src.utils.transformers.convert_gemma4 import (
    convert_backbone_config,
)
from keras_hub.src.utils.transformers.convert_gemma4 import convert_tokenizer
from keras_hub.src.utils.transformers.convert_gemma4 import (
    load_preprocessor_config,
)
from keras_hub.src.utils.transformers.convert_gemma4 import (
    load_video_converter_config,
)

_VIDEO_PROCESSOR = {
    "num_frames": 8,
    "max_soft_tokens": 70,
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "do_resize": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def _tiny_text_config():
    return {
        "model_type": "gemma4_text",
        "vocab_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "hidden_size": 16,
        "intermediate_size": 32,
        "head_dim": 8,
        "sliding_window": 4,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1e6,
            },
            "sliding_attention": {"rope_theta": 1e4},
        },
    }


# Id the converter used to inject `<|video|>` at when it was missing.
_LEGACY_VIDEO_TOKEN_ID = 258884


def _tiny_tokenizer_dict(video_token_in=(), gene_token_id=None):
    """A minimal Gemma4-style `tokenizer.json` dict.

    Args:
        video_token_in: Where to put `<|video|>`: any of `"vocab"` (the
            `model.vocab` map) and `"added_tokens"`.
        gene_token_id: If set, pad the vocab with filler tokens so the
            added gene-symbol token `OXSM` gets this id.
    """
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b"]
    tokens += [f"<0x{i:02X}>" for i in range(256)]
    if gene_token_id is not None:
        tokens += [f"<filler_{i}>" for i in range(gene_token_id - len(tokens))]
    tokens.append("OXSM")
    vocab = {tok: i for i, tok in enumerate(tokens)}
    added = [
        {"id": vocab[t], "content": t, "special": True}
        for t in ("<pad>", "<eos>", "<bos>", "<unk>")
    ]
    added.append({"id": vocab["OXSM"], "content": "OXSM", "special": False})
    video_id = len(vocab)
    if "vocab" in video_token_in:
        vocab["<|video|>"] = video_id
    if "added_tokens" in video_token_in:
        added.append({"id": video_id, "content": "<|video|>", "special": True})
    return {
        "model": {"vocab": vocab, "merges": []},
        "added_tokens": added,
    }


class ConvertGemma4Test(TestCase):
    def _write_preset(self, processor_config=None, tokenizer_config=None):
        """A local HF-layout preset directory."""
        preset = tempfile.mkdtemp(dir=self.get_temp_dir())
        if processor_config is not None:
            with open(os.path.join(preset, "processor_config.json"), "w") as f:
                json.dump(processor_config, f)
        if tokenizer_config is not None:
            with open(os.path.join(preset, "tokenizer.json"), "w") as f:
                json.dump(tokenizer_config, f)
        return preset

    def test_video_preset_reads_video_processor(self):
        # 1. `vision_config` absent (e.g. `gemma4_text`). The video hooks must
        # degrade to None / {} like the image and audio hooks do.
        config = {"model_type": "gemma4_text", "vocab_size": 64}
        preset = self._write_preset()
        self.assertIsNone(load_video_converter_config(preset, config))
        self.assertEqual(load_preprocessor_config(preset, config), {})

        # 2. `vision_config` present, `video_processor` present.
        config = {"model_type": "gemma4", "vision_config": {}}
        preset = self._write_preset(
            processor_config={"video_processor": _VIDEO_PROCESSOR}
        )
        video_kwargs = load_video_converter_config(preset, config)
        self.assertEqual(video_kwargs["num_frames"], 8)
        self.assertEqual(video_kwargs["max_soft_tokens"], 70)
        self.assertEqual(video_kwargs["pooling_kernel_size"], 3)
        self.assertEqual(
            load_preprocessor_config(preset, config),
            {
                "num_frames_per_video": 8,
                "num_vision_tokens_per_frame": 70,
                "video_fps": 24.0,
            },
        )

        # 3. `vision_config` present, `video_processor` absent.
        preset = self._write_preset(processor_config={})
        self.assertIsNone(load_video_converter_config(preset, config))
        self.assertEqual(load_preprocessor_config(preset, config), {})

    def test_convert_backbone_config_per_layer_config(self):
        # `per_layer_config` overrides `head_dim` only; built backbone uses
        # global `head_dim` on full-attention layers and keeps `value_dense`.
        cfg = _tiny_text_config()
        cfg["per_layer_config"] = {
            "01": {"head_dim": 32},
            "03": {"head_dim": 32},
        }
        kwargs = convert_backbone_config(cfg)
        self.assertEqual(kwargs["global_head_dim"], 32)
        self.assertIsNone(kwargs["num_global_key_value_heads"])
        backbone = Gemma4Backbone(**kwargs)
        self.assertEqual(
            [b.attention.head_dim for b in backbone.transformer_layers],
            [8, 32, 8, 32],
        )
        self.assertIsNotNone(
            backbone.transformer_layers[1].attention.value_dense
        )

        # `per_layer_config` overrides both `head_dim` and
        # `num_key_value_heads` with `attention_k_eq_v=True`.
        cfg = _tiny_text_config()
        cfg["attention_k_eq_v"] = True
        cfg["per_layer_config"] = {
            "01": {"head_dim": 32, "num_key_value_heads": 1},
            "03": {"head_dim": 32, "num_key_value_heads": 1},
        }
        kwargs = convert_backbone_config(cfg)
        self.assertEqual(kwargs["global_head_dim"], 32)
        self.assertEqual(kwargs["num_global_key_value_heads"], 1)

        # `attention_k_eq_v=True` with global `num_key_value_heads` equal to
        # top-level or omitted still ties K=V on global layers only.
        for per_layer in (
            {
                "01": {"head_dim": 32, "num_key_value_heads": 2},
                "03": {"head_dim": 32, "num_key_value_heads": 2},
            },
            {"01": {"head_dim": 32}, "03": {"head_dim": 32}},
        ):
            cfg = _tiny_text_config()
            cfg["attention_k_eq_v"] = True
            cfg["per_layer_config"] = per_layer
            kwargs = convert_backbone_config(cfg)
            self.assertEqual(kwargs["num_global_key_value_heads"], 2)
            backbone = Gemma4Backbone(**kwargs)
            self.assertIsNotNone(
                backbone.transformer_layers[0].attention.value_dense
            )
            self.assertIsNone(
                backbone.transformer_layers[1].attention.value_dense
            )
            self.assertIsNotNone(
                backbone.transformer_layers[2].attention.value_dense
            )
            self.assertIsNone(
                backbone.transformer_layers[3].attention.value_dense
            )

        # Partial `per_layer_config` matching top-level values agrees with
        # missing full-attention layers and returns None.
        cfg = _tiny_text_config()
        cfg["attention_k_eq_v"] = False
        cfg["per_layer_config"] = {
            "01": {"head_dim": 8, "num_key_value_heads": 2}
        }
        kwargs = convert_backbone_config(cfg)
        self.assertIsNone(kwargs["global_head_dim"])
        self.assertIsNone(kwargs["num_global_key_value_heads"])

        # Both `per_layer_config` and legacy keys present: `per_layer_config`
        # takes precedence.
        cfg = _tiny_text_config()
        cfg["global_head_dim"] = 16
        cfg["num_global_key_value_heads"] = 1
        cfg["per_layer_config"] = {
            "01": {"head_dim": 32},
            "03": {"head_dim": 32},
        }
        kwargs = convert_backbone_config(cfg)
        self.assertEqual(kwargs["global_head_dim"], 32)
        self.assertIsNone(kwargs["num_global_key_value_heads"])

        # Empty `per_layer_config={}` still counts as present and ignores
        # legacy keys.
        cfg = _tiny_text_config()
        cfg["global_head_dim"] = 16
        cfg["num_global_key_value_heads"] = 1
        cfg["per_layer_config"] = {}
        cfg["attention_k_eq_v"] = False
        kwargs = convert_backbone_config(cfg)
        self.assertIsNone(kwargs["global_head_dim"])
        self.assertIsNone(kwargs["num_global_key_value_heads"])
        cfg["attention_k_eq_v"] = True
        kwargs = convert_backbone_config(cfg)
        self.assertEqual(kwargs["num_global_key_value_heads"], 2)

        # Legacy schema only (`per_layer_config` absent or None) returns
        # legacy keys untouched regardless of `attention_k_eq_v`.
        for include_null in (False, True):
            legacy_cfg = _tiny_text_config()
            legacy_cfg["global_head_dim"] = 16
            legacy_cfg["num_global_key_value_heads"] = 1
            legacy_cfg["attention_k_eq_v"] = False
            if include_null:
                legacy_cfg["per_layer_config"] = None
            kwargs = convert_backbone_config(legacy_cfg)
            self.assertEqual(kwargs["global_head_dim"], 16)
            self.assertEqual(kwargs["num_global_key_value_heads"], 1)

        # Nested `text_config` path (`model_type="gemma4"`).
        cfg = _tiny_text_config()
        cfg["per_layer_config"] = {
            "01": {"head_dim": 32},
            "03": {"head_dim": 32},
        }
        kwargs = convert_backbone_config(
            {"model_type": "gemma4", "text_config": cfg}
        )
        self.assertEqual(kwargs["global_head_dim"], 32)
        self.assertIsNone(kwargs["num_global_key_value_heads"])

        # Top-level `num_key_value_heads` omitted: per-layer overrides are
        # compared against the converter's default (1), so an explicit
        # per-layer value of 1 agrees with layers that omit it.
        for attention_k_eq_v, expected in ((False, None), (True, 1)):
            cfg = _tiny_text_config()
            del cfg["num_key_value_heads"]
            cfg["attention_k_eq_v"] = attention_k_eq_v
            cfg["per_layer_config"] = {
                "01": {"head_dim": 32, "num_key_value_heads": 1},
                "03": {"head_dim": 32},
            }
            kwargs = convert_backbone_config(cfg)
            self.assertEqual(kwargs["num_key_value_heads"], 1)
            self.assertEqual(kwargs["global_head_dim"], 32)
            self.assertEqual(kwargs["num_global_key_value_heads"], expected)

    def test_convert_backbone_config_per_layer_config_sliding_layers(self):
        # A `sliding_attention` entry equal to the top-level values is
        # accepted and does not change the global attention settings.
        cfg = _tiny_text_config()
        cfg["per_layer_config"] = {
            "00": {"head_dim": 8, "num_key_value_heads": 2},
            "01": {"head_dim": 32},
            "03": {"head_dim": 32},
        }
        kwargs = convert_backbone_config(cfg)
        self.assertEqual(kwargs["head_dim"], 8)
        self.assertEqual(kwargs["global_head_dim"], 32)
        self.assertIsNone(kwargs["num_global_key_value_heads"])

    def test_convert_backbone_config_per_layer_config_no_full_attention(self):
        # No `full_attention` layer: there is no global override to read,
        # even if legacy keys are present.
        cfg = _tiny_text_config()
        cfg["layer_types"] = ["sliding_attention"] * 4
        cfg["global_head_dim"] = 16
        cfg["per_layer_config"] = {}
        kwargs = convert_backbone_config(cfg)
        self.assertIsNone(kwargs["global_head_dim"])
        self.assertIsNone(kwargs["num_global_key_value_heads"])

    def test_convert_backbone_config_cellgemma_e4b(self):
        # Attention fields of `google/cellgemma-e4b/config.json`, saved with
        # transformers 5.18 in the `per_layer_config` schema.
        layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 7
        cfg = {
            "model_type": "gemma4_text",
            "vocab_size": 282240,
            "vocab_size_per_layer_input": 282240,
            "hidden_size": 2560,
            "hidden_size_per_layer_input": 256,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attention_k_eq_v": False,
            "num_kv_shared_layers": 18,
            "use_double_wide_mlp": False,
            "final_logit_softcapping": 30.0,
            "sliding_window": 512,
            "layer_types": layer_types,
            "per_layer_config": {
                f"{i:02d}": {"head_dim": 512}
                for i, t in enumerate(layer_types)
                if t == "full_attention"
            },
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
        }
        kwargs = convert_backbone_config(cfg)
        self.assertEqual(kwargs["vocabulary_size"], 282240)
        self.assertEqual(kwargs["vocab_size_per_layer_input"], 282240)
        self.assertEqual(kwargs["num_layers"], 42)
        self.assertEqual(kwargs["num_query_heads"], 8)
        self.assertEqual(kwargs["num_key_value_heads"], 2)
        self.assertEqual(kwargs["head_dim"], 256)
        self.assertEqual(kwargs["global_head_dim"], 512)
        # `attention_k_eq_v=False`: global layers keep a separate `v_proj`,
        # so K=V tying must stay disabled.
        self.assertIsNone(kwargs["num_global_key_value_heads"])
        self.assertEqual(kwargs["num_kv_shared_layers"], 18)
        self.assertEqual(kwargs["sliding_window_pattern"], 6)
        self.assertEqual(kwargs["global_rope_partial_rotary_factor"], 0.25)
        self.assertEqual(kwargs["global_rope_wavelength"], 1000000.0)
        self.assertEqual(kwargs["local_rope_wavelength"], 10000.0)
        self.assertEqual(kwargs["final_logit_soft_cap"], 30.0)

    def test_convert_backbone_config_per_layer_config_errors(self):
        # Disagreeing values across full-attention layers.
        disagree_cfg = _tiny_text_config()
        disagree_cfg["per_layer_config"] = {
            "01": {"head_dim": 32},
            "03": {"head_dim": 64},
        }
        with self.assertRaisesRegex(ValueError, "disagree"):
            convert_backbone_config(disagree_cfg)

        # Partial override differing from top-level value.
        partial_cfg = _tiny_text_config()
        partial_cfg["per_layer_config"] = {"01": {"head_dim": 32}}
        with self.assertRaisesRegex(ValueError, "disagree"):
            convert_backbone_config(partial_cfg)

        # `num_key_value_heads` override with `attention_k_eq_v` False or
        # absent.
        for set_false in (True, False):
            kv_cfg = _tiny_text_config()
            if set_false:
                kv_cfg["attention_k_eq_v"] = False
            kv_cfg["per_layer_config"] = {
                "01": {"num_key_value_heads": 1},
                "03": {"num_key_value_heads": 1},
            }
            with self.assertRaisesRegex(ValueError, "attention_k_eq_v"):
                convert_backbone_config(kv_cfg)

        # Overrides on a `sliding_attention` layer that differ from the
        # top-level value cannot be represented by `Gemma4Backbone`.
        for override in ({"head_dim": 32}, {"num_key_value_heads": 1}):
            sliding_cfg = _tiny_text_config()
            sliding_cfg["attention_k_eq_v"] = True
            sliding_cfg["per_layer_config"] = {"00": override}
            with self.assertRaisesRegex(ValueError, "sliding_attention"):
                convert_backbone_config(sliding_cfg)

    def test_convert_tokenizer_without_video_token_preserves_ids(self):
        # Put the gene token above the legacy `<|video|>` id, as in
        # CellGemma, so injecting `<|video|>` would shift its id.
        tokenizer_dict = _tiny_tokenizer_dict(
            gene_token_id=_LEGACY_VIDEO_TOKEN_ID + 6
        )
        vocab = tokenizer_dict["model"]["vocab"]
        self.assertGreater(vocab["OXSM"], _LEGACY_VIDEO_TOKEN_ID)
        proto_bytes = _build_sentencepiece_proto(tokenizer_dict)
        proto = sp_pb2.ModelProto()
        proto.ParseFromString(proto_bytes)
        self.assertEqual(len(proto.pieces), len(vocab))
        for token, idx in vocab.items():
            self.assertEqual(proto.pieces[idx].piece, token)

        preset = self._write_preset(tokenizer_config=tokenizer_dict)
        tokenizer = convert_tokenizer(Gemma4Tokenizer, preset)
        self.assertFalse(tokenizer.has_video_tokens)
        self.assertEqual(tokenizer.video_placeholder_id, -1)
        self.assertEqual([int(t) for t in tokenizer("OXSM")], [vocab["OXSM"]])

    def test_convert_tokenizer_video_token_in_vocab_only(self):
        tokenizer_dict = _tiny_tokenizer_dict(video_token_in=("vocab",))
        vocab = tokenizer_dict["model"]["vocab"]
        added = {t["content"] for t in tokenizer_dict["added_tokens"]}
        self.assertNotIn("<|video|>", added)
        preset = self._write_preset(tokenizer_config=tokenizer_dict)
        tokenizer = convert_tokenizer(Gemma4Tokenizer, preset)
        self.assertTrue(tokenizer.has_video_tokens)
        self.assertEqual(tokenizer.video_placeholder_id, vocab["<|video|>"])

    def test_convert_tokenizer_video_token_in_added_tokens_only(self):
        tokenizer_dict = _tiny_tokenizer_dict(video_token_in=("added_tokens",))
        self.assertNotIn("<|video|>", tokenizer_dict["model"]["vocab"])
        video_id = next(
            t["id"]
            for t in tokenizer_dict["added_tokens"]
            if t["content"] == "<|video|>"
        )
        preset = self._write_preset(tokenizer_config=tokenizer_dict)
        tokenizer = convert_tokenizer(Gemma4Tokenizer, preset)
        self.assertTrue(tokenizer.has_video_tokens)
        self.assertEqual(tokenizer.video_placeholder_id, video_id)


# MedGemma 2 (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`)
# reuses the Gemma 4 E4B and 26B-A4B architectures without modification, so
# it is loaded by this converter. The fields below are the architecture fields
# of the public `google/gemma-4-E4B-it` / `google/gemma-4-26B-A4B-it`
# `config.json` files, which the MedGemma 2 checkpoints share.
def _medgemma2_4b_config():
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144,
            "hidden_size": 2560,
            "hidden_size_per_layer_input": 256,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": None,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": False,
            "num_kv_shared_layers": 18,
            "enable_moe_block": False,
            "use_double_wide_mlp": False,
            "use_bidirectional_attention": None,
            "final_logit_softcapping": 30.0,
            "sliding_window": 512,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 7,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
        },
        "vision_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "head_dim": 64,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10240,
            "rope_parameters": {"rope_theta": 100.0},
            "standardize": False,
            "use_clipped_linears": True,
        },
        "audio_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "attention_invalid_logits_value": -1000000000.0,
            "conv_kernel_size": 5,
            "residual_weight": 0.5,
            "gradient_clipping": 10000000000.0,
            "subsampling_conv_channels": [128, 32],
            "output_proj_dims": 1536,
            "rms_norm_eps": 1e-06,
        },
    }


def _medgemma2_26b_a4b_config():
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144,
            "hidden_size": 2816,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 2112,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "num_kv_shared_layers": 0,
            "enable_moe_block": True,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "use_double_wide_mlp": False,
            "use_bidirectional_attention": "vision",
            "final_logit_softcapping": 30.0,
            "sliding_window": 1024,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
        },
        "vision_config": {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 72,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 10240,
            "rope_parameters": {"rope_theta": 100.0},
            "standardize": True,
            "use_clipped_linears": False,
        },
    }


# Gemma 4 special tokens used by `Gemma4Tokenizer` and `Gemma4CausalLM`.
_GEMMA4_SPECIAL_TOKENS = (
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<mask>",
    "<|turn>",
    "<turn|>",
    "<|image>",
    "<|image|>",
    "<image|>",
    "<|audio>",
    "<|audio|>",
    "<audio|>",
    "<|video|>",
)


def _gemma4_multimodal_tokenizer_dict():
    """A tiny `tokenizer.json` dict with all Gemma 4 special tokens."""
    tokens = list(_GEMMA4_SPECIAL_TOKENS)
    tokens += ["▁"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    tokens += [f"<0x{i:02X}>" for i in range(256)]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    added = [
        {"id": vocab[t], "content": t, "special": True}
        for t in _GEMMA4_SPECIAL_TOKENS
    ]
    return {"model": {"vocab": vocab, "merges": []}, "added_tokens": added}


def _tiny_medgemma2_hf_config(variant, vocab):
    """A tiny HF `Gemma4Config` with the features of a MedGemma 2 variant.

    `"4b"` mirrors the E4B layout: dense MLP, Per-Layer Embeddings,
    KV-sharing, clipped vision linears and an audio tower. `"26b_a4b"`
    mirrors the 26B-A4B layout: MoE, K=V global attention, vision
    bidirectional attention, standardized vision output and no audio tower.
    """
    common_text = {
        "vocab_size": len(vocab),
        "vocab_size_per_layer_input": len(vocab),
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "head_dim": 8,
        "global_head_dim": 16,
        "sliding_window": 4,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "final_logit_softcapping": 30.0,
    }
    common_vision = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "patch_size": 4,
        "pooling_kernel_size": 2,
        "position_embedding_size": 16,
    }
    if variant == "4b":
        text_config = Gemma4TextConfig(
            **common_text,
            num_key_value_heads=1,
            hidden_size_per_layer_input=4,
            num_kv_shared_layers=2,
        )
        vision_config = Gemma4VisionConfig(
            **common_vision, use_clipped_linears=True, standardize=False
        )
        audio_config = Gemma4AudioConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            # HF sizes the input projection as
            # `subsampling_conv_channels[0] // 4 * subsampling_conv_channels[1]`
            # which equals the real `128 mel bins // 4 * channels[1]` only
            # when `subsampling_conv_channels[0] == 128`, as in Gemma 4.
            subsampling_conv_channels=[128, 4],
            conv_kernel_size=3,
            attention_chunk_size=4,
            attention_context_left=5,
            output_proj_dims=8,
        )
    else:
        text_config = Gemma4TextConfig(
            **common_text,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            attention_k_eq_v=True,
            hidden_size_per_layer_input=0,
            enable_moe_block=True,
            num_experts=4,
            top_k_experts=2,
            moe_intermediate_size=8,
            use_bidirectional_attention="vision",
        )
        vision_config = Gemma4VisionConfig(
            **common_vision, use_clipped_linears=False, standardize=True
        )
        audio_config = None
    return Gemma4Config(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
        boi_token_id=vocab["<|image>"],
        image_token_id=vocab["<|image|>"],
        eoi_token_id=vocab["<image|>"],
        boa_token_id=vocab["<|audio>"],
        audio_token_id=vocab["<|audio|>"],
        eoa_token_index=vocab["<audio|>"],
        video_token_id=vocab["<|video|>"],
    )


def _tiny_processor_config(with_audio):
    image_processor = {
        "do_resize": True,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": False,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "max_soft_tokens": 4,
        "patch_size": 4,
        "pooling_kernel_size": 2,
    }
    config = {
        "image_processor": image_processor,
        "video_processor": dict(_VIDEO_PROCESSOR, patch_size=4),
    }
    if with_audio:
        config["feature_extractor"] = {
            "feature_size": 128,
            "fft_length": 512,
            "frame_length": 320,
            "hop_length": 160,
            "sampling_rate": 16000,
            "max_frequency": 8000.0,
            "min_frequency": 0.0,
            "mel_floor": 0.001,
        }
    return config


def _count_hf_params_and_buffers(hf_model):
    """HF parameters plus saved buffers (KerasHub stores both as weights)."""
    state_keys = set(hf_model.state_dict().keys())
    num_params = sum(p.numel() for p in hf_model.parameters())
    num_buffers = sum(
        b.numel() for name, b in hf_model.named_buffers() if name in state_keys
    )
    return int(num_params + num_buffers)


def _text_only_backbone_inputs(backbone, token_ids, padding_mask):
    """Backbone inputs for a text-only prompt, with empty media inputs."""
    batch_size, sequence_length = token_ids.shape
    inputs = {
        "token_ids": token_ids,
        "padding_mask": padding_mask,
        "position_ids": np.tile(
            np.arange(sequence_length, dtype="int32"), (batch_size, 1)
        ),
    }
    if backbone.vision_encoder is not None:
        patch_size = backbone.vision_encoder.patch_size
        inputs.update(
            {
                "pixel_values": np.zeros(
                    (batch_size, 0, 1, 3 * patch_size**2), dtype="float32"
                ),
                "pixel_position_ids": np.zeros(
                    (batch_size, 0, 1, 2), dtype="int32"
                ),
                "vision_indices": np.zeros((batch_size, 0), dtype="int32"),
                "vision_mask": np.zeros_like(token_ids),
            }
        )
    if backbone.audio_encoder is not None:
        feat_size = backbone.audio_encoder.input_feat_size
        inputs.update(
            {
                "audio_mel": np.zeros(
                    (batch_size, 0, 1, feat_size), dtype="float32"
                ),
                "audio_mel_mask": np.zeros((batch_size, 0, 1), dtype="int32"),
                "audio_indices": np.zeros((batch_size, 0), dtype="int32"),
                "audio_mask": np.zeros_like(token_ids),
            }
        )
    return inputs


def _write_tiny_hf_checkpoint(temp_dir, variant):
    """Save a random tiny HF MedGemma 2-style checkpoint to a dir."""
    tokenizer_dict = _gemma4_multimodal_tokenizer_dict()
    vocab = tokenizer_dict["model"]["vocab"]
    hf_config = _tiny_medgemma2_hf_config(variant, vocab)
    torch.manual_seed(0)
    hf_model = Gemma4ForConditionalGeneration(hf_config).eval()
    # Perturb every parameter (including norms and scalars that are
    # initialized to constants) so that a wrongly ported weight changes
    # the logits.
    with torch.no_grad():
        for param in hf_model.parameters():
            param.add_(torch.randn_like(param) * 0.1)
    preset = tempfile.mkdtemp(dir=temp_dir)
    hf_model.save_pretrained(preset)
    with open(os.path.join(preset, "tokenizer.json"), "w") as f:
        json.dump(tokenizer_dict, f)
    with open(os.path.join(preset, "processor_config.json"), "w") as f:
        json.dump(_tiny_processor_config(variant == "4b"), f)
    # Reload the HF reference from the saved checkpoint in float32, like
    # `convert_gemma4_hf_checkpoints.py`, so that HF and KerasHub logits
    # are computed from the same weights in the same dtype.
    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        preset, dtype=torch.float32
    ).eval()
    return preset, hf_model, vocab


class ConvertMedGemma2Test(TestCase, parameterized.TestCase):
    def test_convert_backbone_config_medgemma2_4b(self):
        kwargs = convert_backbone_config(_medgemma2_4b_config())
        self.assertEqual(kwargs["vocabulary_size"], 262144)
        self.assertEqual(kwargs["num_layers"], 42)
        self.assertEqual(kwargs["hidden_dim"], 2560)
        self.assertEqual(kwargs["intermediate_dim"], 10240)
        self.assertEqual(kwargs["num_query_heads"], 8)
        self.assertEqual(kwargs["num_key_value_heads"], 2)
        self.assertEqual(kwargs["head_dim"], 256)
        self.assertEqual(kwargs["global_head_dim"], 512)
        self.assertIsNone(kwargs["num_global_key_value_heads"])
        # Per-Layer Embeddings and KV-sharing (E4B).
        self.assertEqual(kwargs["hidden_size_per_layer_input"], 256)
        self.assertEqual(kwargs["vocab_size_per_layer_input"], 262144)
        self.assertEqual(kwargs["num_kv_shared_layers"], 18)
        self.assertFalse(kwargs["enable_moe_block"])
        self.assertFalse(kwargs["use_vision_bidirectional_attention"])
        self.assertEqual(kwargs["sliding_window_size"], 512)
        self.assertEqual(kwargs["sliding_window_pattern"], 6)
        self.assertEqual(kwargs["global_rope_partial_rotary_factor"], 0.25)
        self.assertEqual(kwargs["global_rope_wavelength"], 1000000.0)
        self.assertEqual(kwargs["local_rope_wavelength"], 10000.0)
        self.assertEqual(kwargs["final_logit_soft_cap"], 30.0)
        self.assertEqual(kwargs["image_size"], 896)
        vision_encoder = kwargs["vision_encoder"]
        self.assertEqual(vision_encoder.hidden_dim, 768)
        self.assertEqual(vision_encoder.num_layers, 16)
        self.assertEqual(vision_encoder.output_dim, 2560)
        self.assertTrue(vision_encoder.use_clipped_linears)
        self.assertFalse(vision_encoder.standardize)
        # The 4B variant is the only MedGemma 2 model with audio.
        self.assertIsNotNone(kwargs["audio_encoder"])

    def test_convert_backbone_config_medgemma2_26b_a4b(self):
        kwargs = convert_backbone_config(_medgemma2_26b_a4b_config())
        self.assertEqual(kwargs["vocabulary_size"], 262144)
        self.assertEqual(kwargs["num_layers"], 30)
        self.assertEqual(kwargs["hidden_dim"], 2816)
        self.assertEqual(kwargs["intermediate_dim"], 2112)
        self.assertEqual(kwargs["num_query_heads"], 16)
        self.assertEqual(kwargs["num_key_value_heads"], 8)
        self.assertEqual(kwargs["head_dim"], 256)
        self.assertEqual(kwargs["global_head_dim"], 512)
        self.assertEqual(kwargs["num_global_key_value_heads"], 2)
        # Mixture-of-Experts (A4B).
        self.assertTrue(kwargs["enable_moe_block"])
        self.assertEqual(kwargs["num_experts"], 128)
        self.assertEqual(kwargs["num_experts_per_token"], 8)
        self.assertEqual(kwargs["expert_intermediate_dim"], 704)
        self.assertEqual(kwargs["hidden_size_per_layer_input"], 0)
        self.assertEqual(kwargs["num_kv_shared_layers"], 0)
        self.assertTrue(kwargs["use_vision_bidirectional_attention"])
        self.assertEqual(kwargs["sliding_window_size"], 1024)
        self.assertEqual(kwargs["sliding_window_pattern"], 6)
        self.assertEqual(kwargs["final_logit_soft_cap"], 30.0)
        vision_encoder = kwargs["vision_encoder"]
        self.assertEqual(vision_encoder.hidden_dim, 1152)
        self.assertEqual(vision_encoder.num_layers, 27)
        self.assertEqual(vision_encoder.output_dim, 2816)
        self.assertFalse(vision_encoder.use_clipped_linears)
        self.assertTrue(vision_encoder.standardize)
        self.assertIsNone(kwargs["audio_encoder"])

    @parameterized.named_parameters(("4b", "4b"), ("26b_a4b", "26b_a4b"))
    def test_load_tiny_hf_checkpoint(self, variant):
        # Loads the backbone and tokenizer only, so that the weight conversion
        # is also tested without TensorFlow (the preprocessor needs it, see
        # `test_load_tiny_hf_checkpoint_preprocessor`).
        preset, hf_model, vocab = _write_tiny_hf_checkpoint(
            self.get_temp_dir(), variant
        )
        backbone = Gemma4Backbone.from_preset(preset, dtype="float32")
        tokenizer = Gemma4Tokenizer.from_preset(preset)
        self.assertEqual(
            {p.dtype for p in hf_model.parameters()}, {torch.float32}
        )
        self.assertEqual({w.dtype for w in backbone.weights}, {"float32"})

        # Configuration.
        self.assertEqual(backbone.vocabulary_size, len(vocab))
        self.assertEqual(backbone.num_layers, 4)
        self.assertIsNotNone(backbone.vision_encoder)
        if variant == "4b":
            self.assertEqual(backbone.hidden_size_per_layer_input, 4)
            self.assertEqual(backbone.num_kv_shared_layers, 2)
            self.assertIsNotNone(backbone.audio_encoder)
        else:
            self.assertTrue(backbone.enable_moe_block)
            self.assertEqual(backbone.num_experts, 4)
            self.assertIsNone(backbone.audio_encoder)

        # Tokenizer.
        self.assertEqual(tokenizer.start_token_id, vocab["<bos>"])
        self.assertEqual(tokenizer.end_token_id, vocab["<eos>"])
        self.assertEqual(tokenizer.image_placeholder_id, vocab["<|image|>"])
        self.assertEqual(tokenizer.audio_placeholder_id, vocab["<|audio|>"])
        self.assertEqual(tokenizer.video_placeholder_id, vocab["<|video|>"])
        self.assertEqual(
            [int(t) for t in tokenizer("<|turn>user\nab<turn|>")],
            [
                vocab["<|turn>"],
                vocab["u"],
                vocab["s"],
                vocab["e"],
                vocab["r"],
                vocab["<0x0A>"],
                vocab["a"],
                vocab["b"],
                vocab["<turn|>"],
            ],
        )

        # Weight conversion: parameter count and logits match HF.
        self.assertEqual(
            backbone.count_params(), _count_hf_params_and_buffers(hf_model)
        )
        rng = np.random.default_rng(0)
        first_regular_id = len(_GEMMA4_SPECIAL_TOKENS)
        token_ids = rng.integers(
            first_regular_id, len(vocab), size=(2, 8)
        ).astype("int32")
        token_ids[:, 0] = vocab["<bos>"]
        padding_mask = np.ones_like(token_ids)
        with torch.no_grad():
            hf_logits = hf_model(
                input_ids=torch.from_numpy(token_ids).long(),
                attention_mask=torch.from_numpy(padding_mask).long(),
            ).logits.numpy()
        keras_inputs = _text_only_backbone_inputs(
            backbone, token_ids, padding_mask
        )
        keras_logits = backbone.token_embedding(
            backbone(keras_inputs), reverse=True
        )
        self.assertAllClose(keras_logits, hf_logits, atol=1e-4, rtol=1e-4)

        # Greedy generation matches HF token for token. Stop tokens are
        # disabled on both sides so that exactly `num_new_tokens` are
        # generated without masking any logits.
        num_new_tokens = 6
        hf_model.generation_config.eos_token_id = None
        with torch.no_grad():
            hf_generated = hf_model.generate(
                input_ids=torch.from_numpy(token_ids).long(),
                attention_mask=torch.from_numpy(padding_mask).long(),
                max_new_tokens=num_new_tokens,
                do_sample=False,
            ).numpy()
        causal_lm = Gemma4CausalLM(backbone=backbone, preprocessor=None)
        causal_lm.compile(sampler="greedy")
        generate_inputs = {
            "token_ids": np.pad(token_ids, ((0, 0), (0, num_new_tokens))),
            "padding_mask": np.pad(padding_mask, ((0, 0), (0, num_new_tokens))),
        }
        keras_generated = causal_lm.generate(
            generate_inputs, stop_token_ids=None
        )
        self.assertAllEqual(
            ops.convert_to_numpy(keras_generated["token_ids"]), hf_generated
        )


@pytest.mark.requires_tf
class ConvertMedGemma2PreprocessorTest(TestCase, parameterized.TestCase):
    @parameterized.named_parameters(("4b", "4b"), ("26b_a4b", "26b_a4b"))
    def test_load_tiny_hf_checkpoint_preprocessor(self, variant):
        preset, _, vocab = _write_tiny_hf_checkpoint(
            self.get_temp_dir(), variant
        )
        causal_lm = Gemma4CausalLM.from_preset(preset, dtype="float32")
        self.assertIsInstance(causal_lm.backbone, Gemma4Backbone)
        preprocessor = causal_lm.preprocessor
        self.assertIsInstance(preprocessor.tokenizer, Gemma4Tokenizer)
        self.assertEqual(
            preprocessor.tokenizer.image_placeholder_id, vocab["<|image|>"]
        )
        image_converter = preprocessor.image_converter
        self.assertIsNotNone(image_converter)
        self.assertAllClose(image_converter.scale, [1 / 255] * 3)
        self.assertAllClose(image_converter.offset, [0.0] * 3)
        if variant == "4b":
            self.assertIsNotNone(preprocessor.audio_converter)
        else:
            self.assertIsNone(preprocessor.audio_converter)
