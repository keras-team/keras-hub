import json
import os
import tempfile

from sentencepiece import sentencepiece_model_pb2 as sp_pb2

from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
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
    load_image_converter_config,
)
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

    def test_gemma4_without_vision_encoder(self):
        # Transformers may serialize an absent vision encoder as JSON null.
        preset = self._write_preset()
        config = {"model_type": "gemma4", "text_config": _tiny_text_config()}
        for cfg in (config, {**config, "vision_config": None}):
            with self.subTest(vision_config_present="vision_config" in cfg):
                self.assertIsNone(
                    convert_backbone_config(cfg)["vision_encoder"]
                )
                self.assertIsNone(load_image_converter_config(preset, cfg))
                self.assertIsNone(load_video_converter_config(preset, cfg))
                self.assertEqual(load_preprocessor_config(preset, cfg), {})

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
