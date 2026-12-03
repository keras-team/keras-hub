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


def _tiny_tokenizer_dict(include_video=False):
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b"]
    if include_video:
        tokens.append("<|video|>")
    tokens += [f"<0x{i:02X}>" for i in range(256)]
    tokens.append("OXSM")
    vocab = {tok: i for i, tok in enumerate(tokens)}
    added = [
        {"id": vocab[t], "content": t, "special": True}
        for t in ("<pad>", "<eos>", "<bos>", "<unk>")
    ]
    if include_video:
        added.append(
            {"id": vocab["<|video|>"], "content": "<|video|>", "special": True}
        )
    added.append({"id": vocab["OXSM"], "content": "OXSM", "special": False})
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
        # 1. `per_layer_config` overrides `head_dim` only; built backbone uses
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

        # 2. `per_layer_config` overrides both `head_dim` and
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

        # 3. `attention_k_eq_v=True` with global `num_key_value_heads` equal to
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

        # 4. Partial `per_layer_config` matching top-level values agrees with
        # missing full-attention layers and returns None.
        cfg = _tiny_text_config()
        cfg["attention_k_eq_v"] = False
        cfg["per_layer_config"] = {
            "01": {"head_dim": 8, "num_key_value_heads": 2}
        }
        kwargs = convert_backbone_config(cfg)
        self.assertIsNone(kwargs["global_head_dim"])
        self.assertIsNone(kwargs["num_global_key_value_heads"])

        # 5. Both `per_layer_config` and legacy keys present: `per_layer_config`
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

        # 6. Empty `per_layer_config={}` still counts as present and ignores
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

        # 7. Legacy schema only (`per_layer_config` absent or None) returns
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

        # 8. Nested `text_config` path (`model_type="gemma4"`).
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

    def test_convert_backbone_config_per_layer_config_errors(self):
        # 1. Disagreeing values across full-attention layers.
        disagree_cfg = _tiny_text_config()
        disagree_cfg["per_layer_config"] = {
            "01": {"head_dim": 32},
            "03": {"head_dim": 64},
        }
        with self.assertRaisesRegex(ValueError, "disagree"):
            convert_backbone_config(disagree_cfg)

        # 2. Partial override differing from top-level value.
        partial_cfg = _tiny_text_config()
        partial_cfg["per_layer_config"] = {"01": {"head_dim": 32}}
        with self.assertRaisesRegex(ValueError, "disagree"):
            convert_backbone_config(partial_cfg)

        # 3. `num_key_value_heads` override with `attention_k_eq_v` False or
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

    def test_convert_tokenizer_without_video_token_preserves_ids(self):
        tokenizer_dict = _tiny_tokenizer_dict(include_video=False)
        vocab = tokenizer_dict["model"]["vocab"]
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

    def test_convert_tokenizer_with_video_token_sets_has_video_tokens(self):
        tokenizer_dict = _tiny_tokenizer_dict(include_video=True)
        vocab = tokenizer_dict["model"]["vocab"]
        preset = self._write_preset(tokenizer_config=tokenizer_dict)
        tokenizer = convert_tokenizer(Gemma4Tokenizer, preset)
        self.assertTrue(tokenizer.has_video_tokens)
        self.assertEqual(tokenizer.video_placeholder_id, vocab["<|video|>"])
