import copy
import json
import os
from unittest import mock

import keras
import numpy as np
import pytest

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.qwen3_omni.qwen3_omni_audio_converter import (
    Qwen3OmniAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_causal_lm import (
    Qwen3OmniCausalLM,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_image_converter import (
    Qwen3OmniImageConverter,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_utils import full_precision_matmul
from keras_hub.src.tokenizers.byte_pair_tokenizer import bytes_to_unicode
from keras_hub.src.utils.transformers import convert_qwen3_omni
from keras_hub.src.utils.transformers.safetensor_utils import SafetensorLoader

try:
    import torch
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from transformers import Qwen3OmniMoeConfig
    from transformers import Qwen3OmniMoeForConditionalGeneration
    from transformers import Qwen3OmniMoeProcessor
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(
    torch is None, reason="Requires torch, safetensors and transformers."
)

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
]

USER_START = "<|im_start|>user\n"
ASSISTANT_START = "<|im_end|>\n<|im_start|>assistant\n"
IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_MARKER = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_MARKER = "<|audio_start|><|audio_pad|><|audio_end|>"
VIDEO_FPS = 2.0


def _tokenizer_assets():
    """Byte-level vocabulary, so any ASCII prompt can be tokenized."""
    merges = [("Ġ", "a"), ("Ġ", "t"), ("a", "i"), ("ai", "r"), ("Ġa", "t")]
    vocabulary = {}
    for char in bytes_to_unicode()[1]:
        vocabulary[char] = len(vocabulary)
    for left, right in merges:
        vocabulary[left + right] = len(vocabulary)
    token_ids = {}
    for token in SPECIAL_TOKENS:
        token_ids[token] = len(vocabulary) + len(token_ids)
    vocabulary_size = len(vocabulary) + len(token_ids)
    merge_lines = [f"{left} {right}" for left, right in merges]
    return vocabulary, merge_lines, token_ids, vocabulary_size


def _tiny_hf_config(token_ids, vocabulary_size):
    """Tiny config with the same non-default media settings as the oracle."""
    return Qwen3OmniMoeConfig(
        enable_audio_output=False,
        im_start_token_id=token_ids["<|im_start|>"],
        im_end_token_id=token_ids["<|im_end|>"],
        user_token_id=0,
        thinker_config=dict(
            position_id_per_seconds=13,
            seconds_per_chunk=2,
            audio_start_token_id=token_ids["<|audio_start|>"],
            audio_end_token_id=token_ids["<|audio_end|>"],
            audio_token_id=token_ids["<|audio_pad|>"],
            vision_start_token_id=token_ids["<|vision_start|>"],
            vision_end_token_id=token_ids["<|vision_end|>"],
            image_token_id=token_ids["<|image_pad|>"],
            video_token_id=token_ids["<|video_pad|>"],
            user_token_id=0,
            tie_word_embeddings=False,
            text_config=dict(
                vocab_size=vocabulary_size,
                hidden_size=64,
                intermediate_size=128,
                moe_intermediate_size=32,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                num_experts=4,
                num_experts_per_tok=2,
                max_position_embeddings=4096,
                rope_parameters=dict(
                    rope_theta=1000000.0,
                    rope_type="default",
                    mrope_section=[4, 2, 2],
                    mrope_interleaved=True,
                    interleaved=True,
                ),
            ),
            vision_config=dict(
                # Index 24 must not be the final layer: deepstack taps
                # below the top of the tower are the interesting case.
                # This is the depth used by the oracle fixture.
                depth=27,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                out_hidden_size=64,
                patch_size=16,
                temporal_patch_size=2,
                in_channels=3,
                spatial_merge_size=2,
                num_position_embeddings=2304,
                deepstack_visual_indexes=[8, 16, 24],
            ),
            audio_config=dict(
                d_model=32,
                encoder_layers=2,
                num_hidden_layers=2,
                encoder_attention_heads=2,
                encoder_ffn_dim=64,
                downsample_hidden_size=16,
                output_dim=64,
                num_mel_bins=128,
                n_window=50,
                n_window_infer=800,
            ),
        ),
    )


def _write_tokenizer_and_processor(preset, vocabulary, merge_lines, token_ids):
    with open(os.path.join(preset, "vocab.json"), "w") as vocab_file:
        json.dump(vocabulary, vocab_file, ensure_ascii=False)
    with open(os.path.join(preset, "merges.txt"), "w") as merges_file:
        merges_file.write("\n".join(merge_lines) + "\n")

    added_tokens = {}
    for token, token_id in token_ids.items():
        added_tokens[str(token_id)] = {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }
    media_tokens = {
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
    }
    tokenizer_config = {
        "add_bos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens,
        "additional_special_tokens": SPECIAL_TOKENS,
        "extra_special_tokens": media_tokens,
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "errors": "replace",
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
        **media_tokens,
    }
    with open(os.path.join(preset, "tokenizer_config.json"), "w") as file:
        json.dump(tokenizer_config, file)

    preprocessor_config = {
        "dither": 0.0,
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128,
        "hop_length": 160,
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "max_pixels": 12845056,
        "merge_size": 2,
        "min_pixels": 3136,
        "n_fft": 400,
        "n_samples": 4800000,
        "nb_max_frames": 30000,
        "padding_side": "right",
        "padding_value": 0.0,
        "patch_size": 16,
        "processor_class": "Qwen3OmniMoeProcessor",
        "return_attention_mask": True,
        "sampling_rate": 16000,
        "temporal_patch_size": 2,
    }
    with open(os.path.join(preset, "preprocessor_config.json"), "w") as file:
        json.dump(preprocessor_config, file)


def _media_cases():
    rng = np.random.RandomState(0)
    image = rng.randint(0, 256, (64, 96, 3)).astype("uint8")
    video = rng.randint(0, 256, (4, 64, 64, 3)).astype("uint8")
    audio = (rng.randn(24000) * 0.1).astype("float32")
    return {
        "text": dict(
            text=f"{USER_START}Hello there, how are you?{ASSISTANT_START}"
        ),
        "image": dict(
            text=(f"{USER_START}{IMAGE_MARKER}Describe this.{ASSISTANT_START}"),
            images=[image],
        ),
        "video": dict(
            text=(f"{USER_START}{VIDEO_MARKER}What happens?{ASSISTANT_START}"),
            videos=[video],
        ),
        "audio": dict(
            text=(f"{USER_START}{AUDIO_MARKER}Transcribe.{ASSISTANT_START}"),
            audio=[audio],
        ),
        "image_audio": dict(
            text=(
                f"{USER_START}{IMAGE_MARKER} and {AUDIO_MARKER} together."
                f"{ASSISTANT_START}"
            ),
            images=[image],
            audio=[audio],
        ),
        "two_images": dict(
            text=(
                f"{USER_START}{IMAGE_MARKER} vs {IMAGE_MARKER} compare."
                f"{ASSISTANT_START}"
            ),
            images=[image, image[:, :64]],
        ),
    }


class TestQwen3OmniConverter(TestCase):
    def _save_tiny(self):
        vocabulary, merge_lines, token_ids, vocabulary_size = (
            _tokenizer_assets()
        )
        config = _tiny_hf_config(token_ids, vocabulary_size)
        torch.manual_seed(0)
        model = Qwen3OmniMoeForConditionalGeneration(config).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "norm" in name or "ln_" in name:
                    if parameter.ndim == 1 and "bias" not in name:
                        parameter.copy_(1.0 + 0.1 * torch.randn_like(parameter))
                    else:
                        parameter.normal_(0, 0.1)
                else:
                    parameter.normal_(0, 0.2)

        preset = os.path.join(self.get_temp_dir(), "tiny_qwen3_omni")
        model.save_pretrained(preset)

        # Mirror the legacy layout shipped by the released checkpoints.
        config_path = os.path.join(preset, "config.json")
        with open(config_path) as file:
            serialized = json.load(file)
        thinker_config = serialized["thinker_config"]
        text_config = thinker_config["text_config"]
        rope_parameters = text_config.pop("rope_parameters", None)
        if rope_parameters:
            text_config["rope_theta"] = rope_parameters.pop("rope_theta")
            text_config["rope_scaling"] = rope_parameters
        if "tie_word_embeddings" in thinker_config:
            text_config["tie_word_embeddings"] = thinker_config.pop(
                "tie_word_embeddings"
            )
        vision_config = thinker_config.get("vision_config")
        if vision_config is not None:
            vision_config.pop("num_position_embeddings", None)
            vision_config["image_size"] = 768
        with open(config_path, "w") as file:
            json.dump(serialized, file, indent=2)

        _write_tokenizer_and_processor(
            preset, vocabulary, merge_lines, token_ids
        )
        return preset

    def _hf_logits(self, preset, case):
        processor = Qwen3OmniMoeProcessor.from_pretrained(preset)
        kwargs = dict(text=[case["text"]], return_tensors="pt")
        if "images" in case:
            kwargs["images"] = case["images"]
        if "videos" in case:
            kwargs["videos"] = case["videos"]
            kwargs["fps"] = VIDEO_FPS
        if "audio" in case:
            kwargs["audio"] = case["audio"]
        inputs = processor(**kwargs)
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            preset, dtype=torch.float32
        ).eval()
        with torch.no_grad():
            output = model.thinker(**inputs)
        return (
            inputs["input_ids"][0].numpy(),
            output.logits[0].float().numpy(),
        )

    def _keras_logits(self, causal_lm, case, sequence_length):
        x = {"prompts": [case["text"]]}
        for key in ("images", "videos", "audio"):
            if key in case:
                # One entry per prompt, and one item list inside that entry.
                x[key] = [case[key]]
        if "videos" in case:
            x["video_fps"] = [VIDEO_FPS]
        preprocessed = causal_lm.preprocessor.generate_preprocess(
            x, sequence_length=sequence_length
        )
        input_names = set(causal_lm.backbone.input)
        feed = {
            key: value
            for key, value in preprocessed.items()
            if key in input_names
        }
        with full_precision_matmul():
            # the functional model output is the reverse-embedding logits.
            logits = causal_lm(feed)
        token_ids = keras.ops.convert_to_numpy(preprocessed["token_ids"])[0]
        padding_mask = keras.ops.convert_to_numpy(preprocessed["padding_mask"])[
            0
        ].astype(bool)
        logits = keras.ops.convert_to_numpy(logits)[0]
        return token_ids, padding_mask, logits

    def _load_causal_lm_with_weight_audit(self, preset):
        """Convert a preset and audit weight coverage in both directions."""
        ported_variables = set()
        loaded_hf_keys = set()
        original_port_weight = SafetensorLoader.port_weight
        original_get_tensor = SafetensorLoader.get_tensor

        def recording_port_weight(
            loader, keras_variable, hf_weight_key, hook_fn=None
        ):
            ported_variables.add(keras_variable.path)
            return original_port_weight(
                loader, keras_variable, hf_weight_key, hook_fn=hook_fn
            )

        def recording_get_tensor(loader, hf_weight_key):
            loaded_hf_keys.add(hf_weight_key)
            return original_get_tensor(loader, hf_weight_key)

        with (
            mock.patch.object(
                SafetensorLoader, "port_weight", recording_port_weight
            ),
            mock.patch.object(
                SafetensorLoader, "get_tensor", recording_get_tensor
            ),
        ):
            causal_lm = CausalLM.from_preset(preset, dtype="float32")
        backbone = causal_lm.backbone

        # MoE expert weights are batched by `convert_weights` with direct
        # assignments instead of individual `port_weight` calls.
        direct_variables = set()
        sparse_layers = []
        for layer_idx, layer in enumerate(backbone.transformer_layers):
            if not layer.is_sparse_mlp:
                continue
            sparse_layers.append((layer_idx, layer))
            prefix = f"transformer_layer_{layer_idx}/sparse_moe/experts"
            direct_variables.add(f"{prefix}/expert_feedforward_gate_dense")
            direct_variables.add(f"{prefix}/expert_feedforward_output_dense")

        all_variables = {weight.path for weight in backbone.weights}
        self.assertEqual(all_variables, ported_variables | direct_variables)

        with safe_open(
            os.path.join(preset, "model.safetensors"), framework="np"
        ) as safetensors_file:
            hf_keys = set(safetensors_file.keys())

            def hf_tensor(key):
                prefixed_key = f"thinker.{key}"
                if prefixed_key in hf_keys:
                    return safetensors_file.get_tensor(prefixed_key)
                return safetensors_file.get_tensor(key)

            # The direct expert assignments do not go through `port_weight`,
            # so compare their batched values with the source tensors too.
            for layer_idx, layer in sparse_layers:
                gate_up_projections = []
                down_projections = []
                for expert_idx in range(backbone.num_experts):
                    expert_prefix = (
                        f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
                    )
                    gate = np.transpose(
                        hf_tensor(f"{expert_prefix}.gate_proj.weight"),
                        axes=(1, 0),
                    )
                    up = np.transpose(
                        hf_tensor(f"{expert_prefix}.up_proj.weight"),
                        axes=(1, 0),
                    )
                    gate_up_projections.append(
                        np.concatenate([gate, up], axis=-1)
                    )
                    down_projections.append(
                        np.transpose(
                            hf_tensor(f"{expert_prefix}.down_proj.weight"),
                            axes=(1, 0),
                        )
                    )
                expert_bank = layer.sparse_moe.expert_bank
                self.assertAllClose(
                    keras.ops.convert_to_numpy(
                        expert_bank._expert_feedforward_gate_dense
                    ),
                    np.stack(gate_up_projections, axis=0),
                    atol=0,
                    rtol=0,
                )
                self.assertAllClose(
                    keras.ops.convert_to_numpy(
                        expert_bank._expert_feedforward_output_dense
                    ),
                    np.stack(down_projections, axis=0),
                    atol=0,
                    rtol=0,
                )

        normalized_hf_keys = {key.removeprefix("thinker.") for key in hf_keys}
        self.assertEqual(normalized_hf_keys, loaded_hf_keys)
        return causal_lm

    @requires_torch
    def test_backbone_config(self):
        preset = self._save_tiny()
        with open(os.path.join(preset, "config.json")) as file:
            config = json.load(file)

        keras_config = convert_qwen3_omni.convert_backbone_config(config)
        self.assertEqual(keras_config["vocabulary_size"], 271)
        self.assertEqual(keras_config["hidden_dim"], 64)
        self.assertEqual(keras_config["num_layers"], 3)
        self.assertEqual(keras_config["num_query_heads"], 4)
        self.assertEqual(keras_config["num_key_value_heads"], 2)
        self.assertEqual(keras_config["num_experts"], 4)
        self.assertEqual(keras_config["top_k"], 2)
        self.assertEqual(keras_config["rope_max_wavelength"], 1000000.0)
        self.assertEqual(keras_config["mrope_section"], (4, 2, 2))
        self.assertEqual(keras_config["dropout"], 0.0)
        vision_encoder = keras_config["vision_encoder"]
        self.assertEqual(vision_encoder.depth, 27)
        self.assertEqual(
            list(vision_encoder.deepstack_visual_indexes), [8, 16, 24]
        )
        self.assertEqual(vision_encoder.num_position_embeddings, 2304)
        audio_encoder = keras_config["audio_encoder"]
        self.assertEqual(audio_encoder.num_mel_bins, 128)
        self.assertEqual(audio_encoder.num_layers, 2)
        self.assertEqual(audio_encoder.dropout, 0.0)
        self.assertEqual(audio_encoder.max_position_embeddings, 13)
        self.assertTrue(audio_encoder.pad_to_longest_chunk)
        audio_projector = keras_config["audio_projector"]
        self.assertEqual(audio_projector.output_dim, 64)
        self.assertEqual(
            keras.activations.serialize(audio_projector.activation), "gelu"
        )

        preprocessor_config = convert_qwen3_omni.load_preprocessor_config(
            preset, config
        )
        self.assertEqual(preprocessor_config["position_id_per_seconds"], 13.0)

        # These are strict `config[key]` reads, not optional config values.
        for section, key in [
            ("text_config", "num_experts"),
            ("text_config", "head_dim"),
            ("text_config", "attention_dropout"),
            ("text_config", "tie_word_embeddings"),
            # The legacy layout has no `rope_parameters`, so the rope
            # config is a strict read of `rope_scaling`.
            ("text_config", "rope_scaling"),
            ("audio_config", "num_mel_bins"),
            ("audio_config", "activation_function"),
            ("vision_config", "depth"),
        ]:
            with self.subTest(section=section, key=key):
                broken = copy.deepcopy(config)
                del broken["thinker_config"][section][key]
                with self.assertRaises(KeyError):
                    convert_qwen3_omni.convert_backbone_config(broken)

    def _write_fake_checkpoint(self, name, keys_by_file):
        """Write tiny fake safetensors files, indexed when sharded."""
        preset = os.path.join(self.get_temp_dir(), name)
        os.makedirs(preset)
        for fname, keys in keys_by_file.items():
            tensors = {key: np.zeros((2, 2), dtype="float32") for key in keys}
            save_file(tensors, os.path.join(preset, fname))
        if len(keys_by_file) > 1:
            weight_map = {
                key: fname
                for fname, keys in keys_by_file.items()
                for key in keys
            }
            index_path = os.path.join(preset, "model.safetensors.index.json")
            with open(index_path, "w") as index_file:
                json.dump({"weight_map": weight_map}, index_file)
        return preset

    def _fake_checkpoints(self, stem, keys):
        """The same keys as a single-file and a sharded checkpoint."""
        mid = (len(keys) + 1) // 2
        return {
            "single": self._write_fake_checkpoint(
                f"{stem}_single", {"model.safetensors": keys}
            ),
            "sharded": self._write_fake_checkpoint(
                f"{stem}_sharded",
                {
                    "model-00001-of-00002.safetensors": keys[:mid],
                    "model-00002-of-00002.safetensors": keys[mid:],
                },
            ),
        }

    def _audit(self, loader, ported):
        # porting opens the checkpoint files, which caches their keys.
        for key in ported:
            loader.get_tensor(key)
        convert_qwen3_omni._audit_weights(None, loader, ported)

    @requires_torch
    def test_audit_weights_passes_when_all_keys_ported(self):
        keys = ["model.embed_tokens.weight", "model.norm.weight"]
        for layout, preset in self._fake_checkpoints("ported", keys).items():
            with self.subTest(layout=layout):
                with SafetensorLoader(preset) as loader:
                    self._audit(loader, set(keys))

    @requires_torch
    def test_audit_weights_resolves_thinker_prefix(self):
        # Released checkpoints store every thinker key with a `thinker.`
        # prefix; the ported keys are written without it.
        keys = [
            "thinker.model.embed_tokens.weight",
            "thinker.model.norm.weight",
        ]
        ported = {"model.embed_tokens.weight", "model.norm.weight"}
        for layout, preset in self._fake_checkpoints("prefix", keys).items():
            with self.subTest(layout=layout):
                with SafetensorLoader(preset) as loader:
                    self._audit(loader, ported)

    @requires_torch
    def test_audit_weights_skips_talker_mtp_code2wav(self):
        keys = [
            "model.embed_tokens.weight",
            "talker.model.embed_tokens.weight",
            "mtp.model.layers.0.weight",
            "code2wav.conv1.weight",
        ]
        for layout, preset in self._fake_checkpoints("skips", keys).items():
            with self.subTest(layout=layout):
                with SafetensorLoader(preset) as loader:
                    self._audit(loader, {"model.embed_tokens.weight"})

    @requires_torch
    def test_audit_weights_fails_on_unported_key(self):
        keys = ["model.embed_tokens.weight", "model.norm.weight"]
        for layout, preset in self._fake_checkpoints("unported", keys).items():
            with self.subTest(layout=layout):
                with SafetensorLoader(preset) as loader:
                    with self.assertRaisesRegex(ValueError, "model.norm"):
                        self._audit(loader, {"model.embed_tokens.weight"})

    @requires_torch
    def test_causal_lm_logits_match_hf_with_media(self):
        preset = self._save_tiny()
        causal_lm = self._load_causal_lm_with_weight_audit(preset)
        self.assertIsInstance(causal_lm, Qwen3OmniCausalLM)
        self.assertIsInstance(causal_lm.backbone, Qwen3OmniBackbone)
        preprocessor = causal_lm.preprocessor
        self.assertIsInstance(
            preprocessor.image_converter, Qwen3OmniImageConverter
        )
        self.assertIsInstance(
            preprocessor.audio_converter, Qwen3OmniAudioConverter
        )
        # HF has no minimum clip length, unlike the ASR converter.
        self.assertEqual(preprocessor.audio_converter.min_length, 0)

        for name, case in _media_cases().items():
            with self.subTest(case=name):
                hf_ids, hf_logits = self._hf_logits(preset, case)
                if "videos" in case:
                    # Video placeholders are numerous after the per-frame
                    # pixel budget is applied. Keep generous padding room.
                    sequence_length = 1024
                else:
                    sequence_length = len(hf_ids) + 8
                keras_ids, padding_mask, keras_logits = self._keras_logits(
                    causal_lm, case, sequence_length
                )

                valid_ids = keras_ids[padding_mask]
                valid_logits = keras_logits[padding_mask]
                self.assertAllEqual(hf_ids, valid_ids)
                self.assertEqual(hf_logits.shape, valid_logits.shape)
                self.assertAllClose(valid_logits, hf_logits, atol=1e-3, rtol=0)

    @requires_torch
    @pytest.mark.large
    def test_convert_preset(self):
        preset = self._save_tiny()
        model = Qwen3OmniCausalLM.from_preset(preset)
        self.assertIsInstance(model, Qwen3OmniCausalLM)
        self.assertIsInstance(model.backbone, Qwen3OmniBackbone)
        prompt = "<|im_start|>user\n airplane at airport<|im_end|>\n"
        output = model.generate([prompt], max_length=15)
        self.assertLen(output, 1)
        self.assertIsInstance(output[0], str)
        # the special tokens are stripped, the prompt text stays.
        self.assertTrue(output[0].startswith("user\n airplane at airport"))

    @pytest.mark.large
    def test_class_detection(self):
        preset_name = "hf://Qwen/Qwen3-Omni-30B-A3B-Thinking"
        model = CausalLM.from_preset(
            preset_name,
            load_weights=False,
        )
        self.assertIsInstance(model, Qwen3OmniCausalLM)
        model = Backbone.from_preset(
            preset_name,
            load_weights=False,
        )
        self.assertIsInstance(model, Qwen3OmniBackbone)
