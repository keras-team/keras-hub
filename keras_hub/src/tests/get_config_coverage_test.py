import ast
import importlib
import inspect
import pathlib
import textwrap

import keras

from keras_hub.src.models.task import Task
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.tokenizer import Tokenizer

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Constructor arguments that are left out of `get_config()` on purpose, as
# `{(class, argument): reason}`. An entry also covers the subclasses.
# If a class serializes an argument dynamically (for example via
# `config.update(self._kwargs)`, `{**extra}`, a constant key, `setdefault()`,
# or a helper method) so the static scan cannot see it, either write the key
# explicitly in `get_config()` or extend `_analyze_get_config()` instead of
# adding it here.
INTENTIONAL = {
    (Tokenizer, "vocabulary"): "Saved as an asset file by `save_assets()`.",
    (Tokenizer, "merges"): "Saved as an asset file by `save_assets()`.",
    (Task, "compile"): "Only says whether to compile with the defaults.",
}

# Constructor arguments that `get_config()` leaves out today, as
# `{module: {class name: [arguments]}}`, from a scan on 2026-12-22. This list
# may only shrink: serialize the argument and remove its entry here.
KNOWN_GAPS = {
    "keras_hub.src.models.blip2.blip2_seq_2_seq_lm_preprocessor": {
        "BLIP2Seq2SeqLMPreprocessor": [
            "encoder_sequence_length",
            "decoder_sequence_length",
        ],
    },
    "keras_hub.src.models.clip.clip_layers": {
        "CLIPVisionEmbedding": ["data_format"],
    },
    "keras_hub.src.models.clip.clip_vision_encoder": {
        "CLIPVisionEncoder": ["data_format"],
    },
    "keras_hub.src.models.d_fine.d_fine_object_detector": {
        "DFineObjectDetector": ["activation"],
    },
    "keras_hub.src.models.deit.deit_image_classifier": {
        "DeiTImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.deit.deit_layers": {
        "DeiTEmbeddings": ["data_format"],
    },
    "keras_hub.src.models.depth_anything.depth_anything_backbone": {
        "DepthAnythingBackbone": ["data_format"],
    },
    "keras_hub.src.models.depth_anything.depth_anything_layers": {
        "DepthAnythingDepthEstimationHead": ["data_format"],
        "DepthAnythingFeatureFusionLayer": ["data_format"],
        "DepthAnythingNeck": ["data_format"],
        "DepthAnythingPreActResidualLayer": ["data_format"],
        "DepthAnythingReassembleLayer": ["data_format"],
        "DepthAnythingTokenToImage": ["data_format"],
    },
    "keras_hub.src.models.dinov2.dinov2_backbone": {
        "DINOV2Backbone": ["data_format"],
    },
    "keras_hub.src.models.dinov2.dinov2_layers": {
        "DINOV2Embedding": ["data_format"],
        "DINOV2PatchEmbedding": ["data_format"],
    },
    "keras_hub.src.models.dinov3.dinov3_layers": {
        # Serialized under `query_bias`, `key_bias`, `value_bias`, `proj_bias`;
        # fix by renaming those keys to match `__init__`.
        "DINOV3Attention": [
            "use_query_bias",
            "use_key_bias",
            "use_value_bias",
            "use_proj_bias",
        ],
        "DINOV3Embedding": ["data_format"],
        "DINOV3PatchEmbedding": ["data_format"],
        "DINOV3RopePositionEmbedding": ["data_format"],
    },
    "keras_hub.src.models.efficientnet.efficientnet_backbone": {
        "EfficientNetBackbone": ["stackwise_nores_option"],
    },
    "keras_hub.src.models.gemma4.gemma4_attention": {
        "Gemma4TextAttention": ["kernel_initializer"],
        "Gemma4VisionAttention": ["use_clipped_linears"],
    },
    "keras_hub.src.models.gemma4.gemma4_causal_lm": {
        # Deprecated: drop this entry with the argument; don't serialize it.
        "Gemma4CausalLM": ["final_logit_cap"],
    },
    "keras_hub.src.models.gemma4.gemma4_decoder_block": {
        "Gemma4VisionDecoderBlock": ["use_clipped_linears"],
    },
    "keras_hub.src.models.gemma4.gemma4_image_converter": {
        "Gemma4ImageConverter": ["max_soft_tokens", "pooling_kernel_size"],
    },
    "keras_hub.src.models.gemma4.gemma4_vision_encoder": {
        "Gemma4VisionAveragePooling": ["image_size"],
        "Gemma4VisionEncoder": ["dtype"],
    },
    "keras_hub.src.models.hgnetv2.hgnetv2_image_classifier": {
        "HGNetV2ImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.image_classifier": {
        "ImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.image_segmenter_preprocessor": {
        "ImageSegmenterPreprocessor": ["resize_output_mask"],
    },
    "keras_hub.src.models.llama.llama_attention": {
        # Replace the stale `rope_scaling_factor` key with both arguments.
        "LlamaAttention": [
            "rope_position_scaling_factor",
            "rope_frequency_adjustment_factor",
        ],
    },
    "keras_hub.src.models.llama.llama_backbone": {
        "LlamaBackbone": ["tie_word_embeddings"],
    },
    "keras_hub.src.models.llama.llama_decoder": {
        # Replace the stale `rope_scaling_factor` key with both arguments.
        "LlamaTransformerDecoder": [
            "rope_position_scaling_factor",
            "rope_frequency_adjustment_factor",
        ],
    },
    "keras_hub.src.models.llama.llama_rotary_embedding": {
        # Serialized as `original_max_embeddings`; fix by renaming the key.
        "LlamaRotaryEmbedding": ["pretraining_sequence_length"],
    },
    "keras_hub.src.models.llama3.llama3_tokenizer": {
        "Llama3Tokenizer": ["bos_token", "eos_token", "misc_special_tokens"],
    },
    "keras_hub.src.models.metaclip_2.metaclip_2_layers": {
        "MetaCLIP2VisionEmbedding": ["data_format"],
    },
    "keras_hub.src.models.metaclip_2.metaclip_2_vision_encoder": {
        "MetaCLIP2VisionEncoder": ["data_format"],
    },
    "keras_hub.src.models.mit.mit_layers": {
        # Rename `drop_prop` to `drop_prob`.
        "HierarchicalTransformerEncoder": [
            "sr_ratio",
            "drop_prob",
            "layer_norm_epsilon",
        ],
    },
    "keras_hub.src.models.mixtral.mixtral_backbone": {
        "MixtralBackbone": ["output_router_logits"],
    },
    "keras_hub.src.models.mixtral.mixtral_decoder": {
        "MixtralTransformerDecoder": [
            "output_router_logits",
            "router_aux_loss_coef",
        ],
    },
    "keras_hub.src.models.mobilenet.mobilenet_image_classifier": {
        "MobileNetImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.mobilenetv5.mobilenetv5_backbone": {
        "MobileNetV5Backbone": ["dtype"],
    },
    "keras_hub.src.models.mobilenetv5.mobilenetv5_image_classifier": {
        "MobileNetV5ImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.mobilenetv5.mobilenetv5_utils": {
        "SelectAdaptivePool2d": ["channel_axis"],
    },
    "keras_hub.src.models.modern_bert.modern_bert_masked_lm": {
        "ModernBertMaskedLM": ["dtype"],
    },
    "keras_hub.src.models.moonshine.moonshine_audio_to_text_preprocessor": {
        "MoonshineAudioToTextPreprocessor": ["decoder_sequence_length"],
    },
    "keras_hub.src.models.moonshine.moonshine_multi_head_attention": {
        "MoonshineMultiHeadAttention": [
            "attention_bias",
            "attention_dropout",
            "use_causal_mask",
            "apply_rotary_embedding",
        ],
    },
    "keras_hub.src.models.parseq.parseq_tokenizer": {
        "PARSeqTokenizer": [
            "remove_whitespace",
            "normalize_unicode",
            "max_label_length",
        ],
    },
    "keras_hub.src.models.qwen.qwen_decoder": {
        "QwenTransformerDecoder": [
            "use_sliding_window_attention",
            "sliding_window_size",
        ],
    },
    "keras_hub.src.models.qwen3.qwen3_attention": {
        "Qwen3Attention": ["head_dim", "layer_norm_epsilon"],
    },
    "keras_hub.src.models.qwen3_5.qwen3_5_vision_encoder": {
        "Qwen3_5VisionEncoder": ["dtype"],
    },
    "keras_hub.src.models.qwen_moe.qwen_moe_backbone": {
        "QwenMoeBackbone": ["router_aux_loss_coefficient"],
    },
    "keras_hub.src.models.qwen_moe.qwen_moe_decoder": {
        "QwenMoeTransformerDecoder": [
            "activation",
            "kernel_initializer",
            "layer_index",
        ],
    },
    "keras_hub.src.models.retinanet.prediction_head": {
        "PredictionHead": ["data_format"],
    },
    "keras_hub.src.models.retinanet.retinanet_backbone": {
        "RetinaNetBackbone": ["data_format"],
    },
    "keras_hub.src.models.retinanet.retinanet_label_encoder": {
        "RetinaNetLabelEncoder": [
            "box_matcher_match_values",
            "box_matcher_force_match_for_each_col",
        ],
    },
    "keras_hub.src.models.retinanet.retinanet_object_detector": {
        "RetinaNetObjectDetector": [
            "classification_head_prior_probability",
            "activation",
            "dtype",
        ],
    },
    "keras_hub.src.models.roformer_v2.roformer_v2_attention": {
        # Rename `out_dim` to `output_dim` in the key and attribute lookup.
        "RoformrPositionalEmbedding": ["output_dim"],
    },
    "keras_hub.src.models.sam3.sam3_layers": {
        "SAM3Embedding": ["data_format"],
        "SAM3PatchEmbedding": ["data_format"],
    },
    "keras_hub.src.models.sam3.sam3_mask_decoder": {
        "SAM3MaskDecoder": ["data_format"],
        "SAM3PixelDecoder": ["data_format"],
    },
    "keras_hub.src.models.sam3.sam3_pc_image_segmenter_preprocessor": {
        "SAM3PromptableConceptImageSegmenterPreprocessor": ["point_pad_value"],
    },
    "keras_hub.src.models.seq_2_seq_lm_preprocessor": {
        "Seq2SeqLMPreprocessor": [
            "encoder_sequence_length",
            "decoder_sequence_length",
        ],
    },
    "keras_hub.src.models.siglip.siglip_layers": {
        "SigLIPVisionEmbedding": ["data_format"],
    },
    "keras_hub.src.models.siglip.siglip_vision_encoder": {
        "SigLIPVisionEncoder": ["data_format"],
    },
    "keras_hub.src.models.stable_diffusion_3.mmdit": {
        "MMDiT": ["data_format"],
        "PatchEmbedding": ["data_format"],
    },
    "keras_hub.src.models.stable_diffusion_3.stable_diffusion_3_backbone": {
        "StableDiffusion3Backbone": ["data_format"],
    },
    "keras_hub.src.models.swin_transformer.swin_transformer_image_classifier": {
        "SwinTransformerImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.swin_transformer.swin_transformer_layers": {
        "SwinTransformerBlock": [
            "qkv_bias",
            "dropout_rate",
            "attention_dropout",
            "drop_path",
            "act_layer",
            "norm_layer",
        ],
        # Rename `scale` to `qk_scale` and save the original argument.
        "WindowAttention": ["qk_scale"],
    },
    "keras_hub.src.models.t5gemma.t5gemma_seq_2_seq_lm_preprocessor": {
        "T5GemmaSeq2SeqLMPreprocessor": [
            "encoder_sequence_length",
            "decoder_sequence_length",
        ],
    },
    "keras_hub.src.models.t5gemma2.t5gemma2_attention": {
        "T5Gemma2Attention": ["rope_scaling_factor"],
        "T5Gemma2MergedAttention": ["rope_scaling_factor"],
    },
    "keras_hub.src.models.t5gemma2.t5gemma2_decoder": {
        "T5Gemma2DecoderLayer": ["rope_scaling_factor"],
    },
    "keras_hub.src.models.t5gemma2.t5gemma2_encoder": {
        "T5Gemma2EncoderLayer": ["rope_scaling_factor"],
    },
    "keras_hub.src.models.t5gemma2.t5gemma2_seq_2_seq_lm_preprocessor": {
        "T5Gemma2Seq2SeqLMPreprocessor": [
            "encoder_sequence_length",
            "decoder_sequence_length",
        ],
    },
    "keras_hub.src.models.vae.vae_layers": {
        "Conv2DMultiHeadAttention": ["data_format"],
        "DiagonalGaussianDistributionSampler": ["method"],
        "ResNetBlock": ["data_format"],
        "VAEDecoder": ["data_format"],
        "VAEEncoder": ["data_format"],
    },
    "keras_hub.src.models.vgg.vgg_image_classifier": {
        "VGGImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.video_prism.video_prism_layers": {
        "VideoPrismFactorizedReshape": ["data_format"],
    },
    "keras_hub.src.models.vit.vit_image_classifier": {
        "ViTImageClassifier": ["head_dtype"],
    },
    "keras_hub.src.models.vit.vit_layers": {
        "ViTPatchingAndEmbedding": ["use_patch_bias", "data_format"],
    },
    "keras_hub.src.tokenizers.word_piece_tokenizer": {
        "WordPieceTokenizer": ["split_on_cjk"],
    },
}


def _iter_src_modules():
    """Yields dotted names of non-test modules under `keras_hub.src`."""
    for path in sorted(SRC_ROOT.rglob("*.py")):
        relative = path.relative_to(SRC_ROOT)
        if path.name.endswith("_test.py") or "tests" in relative.parts:
            continue
        parts = relative.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            yield "keras_hub.src." + ".".join(parts)


def _is_method_call(node, name):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
    )


def _get_config_target(node):
    """Returns 'super', the explicit base name, or None for other calls."""
    if not _is_method_call(node, "get_config"):
        return None
    value = node.func.value
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "super"
    ):
        return "super"
    if (
        node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "self"
    ):
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return value.attr
    return None


def _analyze_get_config(function):
    """Extracts literal config writes, deletions, and parent chaining.

    Returns:
        A tuple `(keys, deleted, parent)`: string literal keys written to the
        config, keys removed via `del config[...]` or `.pop(...)`, and the
        parent `get_config()` target (`"super"`, a base name, or `None`).
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    keys = set()
    deleted = set()
    parent = None

    def visit(node):
        nonlocal parent
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is None:
                    visit(value)
                elif isinstance(key, ast.Constant) and isinstance(
                    key.value, str
                ):
                    keys.add(key.value)
            return
        if isinstance(node, ast.Assign) and all(
            isinstance(target, ast.Subscript) for target in node.targets
        ):
            for target in node.targets:
                visit(target)
            # A rename like config["new"] = config.pop("old") also deletes.
            if _is_method_call(node.value, "pop"):
                visit(node.value)
            return
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and isinstance(
                node.slice.value, str
            ):
                if isinstance(node.ctx, ast.Store):
                    keys.add(node.slice.value)
                elif isinstance(node.ctx, ast.Del):
                    deleted.add(node.slice.value)
        elif isinstance(node, ast.Call):
            target = _get_config_target(node)
            if target is not None:
                parent = target
            is_dict = isinstance(node.func, ast.Name) and node.func.id == "dict"
            if is_dict or _is_method_call(node, "update"):
                for arg in node.args:
                    visit(arg)
                for keyword in node.keywords:
                    if keyword.arg is None:  # **mapping
                        visit(keyword.value)
                    else:
                        keys.add(keyword.arg)
            elif (
                _is_method_call(node, "pop")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                deleted.add(node.args[0].value)
            # Follow the receiver of calls like super().get_config().copy().
            if isinstance(node.func, ast.Attribute):
                visit(node.func.value)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return keys, deleted, parent


def literal_keys(function):
    """Returns every key that `function` writes as a literal."""
    keys, _, _ = _analyze_get_config(function)
    return keys


def _is_intentional(cls, argument):
    """Returns whether `(cls, argument)` is explicitly omitted on purpose."""
    return any(
        issubclass(cls, base) and argument == name for base, name in INTENTIONAL
    )


def _uses_dynamic_keras_config(owner):
    """Returns whether `owner.get_config()` populates config keys dynamically.

    Base `keras.layers.Layer` and `keras.Operation` auto-populate constructor
    arguments via Keras's auto-config mechanism, and `LossFunctionWrapper`
    serializes `self._fn_kwargs` dynamically.
    """
    if owner in (keras.layers.Layer, keras.Operation):
        return True
    return (
        not owner.__module__.startswith("keras_hub.")
        and owner.__name__ == "LossFunctionWrapper"
    )


def _missing_config_args(cls):
    """Returns constructor arguments missing from the class's config."""
    if "__init__" not in cls.__dict__ and "get_config" not in cls.__dict__:
        return []
    chain = []
    target = "super"
    for owner in cls.__mro__:
        # Base.get_config(self) bypasses every class before Base in the MRO.
        if target != "super" and owner.__name__ != target:
            continue
        if "get_config" not in owner.__dict__:
            target = "super"  # The named base may inherit get_config().
            continue
        if not chain and _uses_dynamic_keras_config(owner):
            return []
        owner_keys, owner_deleted, target = _analyze_get_config(
            owner.__dict__["get_config"]
        )
        chain.append((owner_keys, owner_deleted))
        if target is None:
            break
    if not chain:
        return []

    # Apply the base config first so subclasses can delete or restore keys.
    keys = set()
    for owner_keys, owner_deleted in reversed(chain):
        keys -= owner_deleted
        keys |= owner_keys
    parameters = inspect.signature(cls.__init__).parameters.values()
    return [
        p.name
        for p in parameters
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        and p.name != "self"
        and p.name not in keys
        and not _is_intentional(cls, p.name)
    ]


def get_config_gaps():
    """Scans `keras_hub.src` (tests excluded) for unserialized arguments.

    Scan classes defining `__init__` or `get_config()` unless their nearest
    `get_config()` is absent or a dynamic Keras implementation. Follow both
    `super().get_config()` and explicit `Base.get_config(self)` calls to check
    which literal keys remain after writes and deletions.

    Returns:
        A tuple `(gaps, unimported)`: `{class path: [arguments]}`, and the
        modules that could not be imported due to missing optional dependencies.
    """
    gaps = {}
    unimported = set()
    for module_name in _iter_src_modules():
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            if (e.name or "").startswith("keras_hub"):
                raise
            unimported.add(module_name)
            continue
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module_name:
                continue
            missing = _missing_config_args(cls)
            if missing:
                gaps[f"{module_name}.{cls.__name__}"] = missing
    return gaps, unimported


class GetConfigCoverageTest(TestCase):
    def test_get_config_returns_every_constructor_argument(self):
        gaps, unimported = get_config_gaps()
        known_gaps = {
            f"{module}.{name}": arguments
            for module, classes in KNOWN_GAPS.items()
            for name, arguments in classes.items()
        }
        new = []
        fixed = []
        for path in sorted(set(gaps) | set(known_gaps)):
            # Gaps in modules that cannot be imported here are not judged.
            if any(path.startswith(f"{module}.") for module in unimported):
                continue
            found = gaps.get(path, [])
            known = known_gaps.get(path, [])
            new += [f"  {path}: {arg}" for arg in found if arg not in known]
            fixed += [f"  {path}: {arg}" for arg in known if arg not in found]
        message = []
        if new:
            message += [
                "No chained `get_config()` of these classes or their parents "
                "writes these constructor arguments as a literal key, so "
                "`from_config()` either raises on required arguments or "
                "silently rebuilds optional ones with their defaults. Store "
                "each one in `__init__` and add it to `get_config()` (as "
                "https://github.com/keras-team/keras-hub/pull/3200 does for "
                "`data_format`). If an argument is omitted on purpose, add it "
                "to `INTENTIONAL`; if `get_config()` populates it dynamically, "
                "write the key explicitly or extend `_analyze_get_config()`:"
            ] + new
        if fixed:
            message += [
                "These entries in KNOWN_GAPS are now serialized or their "
                "classes were renamed, moved, or deleted; remove them from "
                "KNOWN_GAPS:"
            ] + fixed
        if message:
            self.fail("\n".join(message))

    def test_literal_keys(self):
        def positive(self):
            config = super().get_config()
            config["from_subscript"] = self.a
            config.update({"from_dict": self.b}, from_update_kw=self.c)
            extra = dict(from_dict_call=self.d)
            return {**config, **extra, "from_return": self.e}

        self.assertEqual(
            literal_keys(positive),
            {
                "from_subscript",
                "from_dict",
                "from_update_kw",
                "from_dict_call",
                "from_return",
            },
        )

        def negative(self):
            config = super().get_config()
            _ = config["read_key"]
            del config["deleted_key"]
            config.pop("popped_key", None)
            config["kept_key"] = {"nested_in_subscript": 1}
            self.helper(helper_kw=1, data_format="channels_last")
            return {
                "top_key": {"nested_in_dict": 2},
                "sub_call": self.helper(another_kw=3),
            }

        self.assertEqual(
            literal_keys(negative), {"kept_key", "top_key", "sub_call"}
        )

    def test_literal_keys_ignores_nested_keyword_values(self):
        def get_config(self):
            config = dict(first={"nested": 1})
            config.update(second=dict(other=2), **{"third": 3})
            return config

        self.assertEqual(literal_keys(get_config), {"first", "second", "third"})

    def test_explicit_base_skips_intermediate_config(self):
        class Parent:
            def get_config(self):
                return {"backbone": self.backbone}

        class Intermediate(Parent):
            def get_config(self):
                config = super().get_config()
                config["head_dtype"] = self.head_dtype
                return config

        class Child(Intermediate):
            def __init__(self, backbone, head_dtype):
                self.backbone = backbone
                self.head_dtype = head_dtype

            def get_config(self):
                return Parent.get_config(self)

        self.assertEqual(_missing_config_args(Child), ["head_dtype"])

    def test_parent_deletions_and_child_override(self):
        class Base:
            def __init__(self, kept, removed, restored):
                self.kept = kept
                self.removed = removed
                self.restored = restored

            def get_config(self):
                return {
                    "kept": self.kept,
                    "removed": self.removed,
                    "restored": self.restored,
                }

        class Parent(Base):
            def get_config(self):
                config = super().get_config().copy()
                config["renamed"] = config.pop("removed")
                del config["restored"]
                return config

        class Child(Parent):
            def get_config(self):
                config = super().get_config()
                config["restored"] = self.restored
                return config

        self.assertEqual(_missing_config_args(Parent), ["removed", "restored"])
        self.assertEqual(_missing_config_args(Child), ["removed"])

    def test_dynamic_and_concrete_keras_config(self):
        class AutoLayer(keras.layers.Layer):
            def __init__(self, width):
                super().__init__()
                self.width = width

        class CustomDense(keras.layers.Dense):
            def __init__(self, units, extra):
                super().__init__(units)
                self.extra = extra

        self.assertEqual(_missing_config_args(AutoLayer), [])
        self.assertEqual(_missing_config_args(CustomDense), ["extra"])

    def test_analyze_get_config_deletions_and_super(self):
        def with_super_and_deletions(self):
            config = super().get_config()
            del config["removed_del"]
            config.pop("removed_pop", None)
            config["added"] = 1
            return config

        keys, deleted, parent = _analyze_get_config(with_super_and_deletions)
        self.assertEqual(keys, {"added"})
        self.assertEqual(deleted, {"removed_del", "removed_pop"})
        self.assertEqual(parent, "super")

        def without_super(self):
            sub = self.backbone.get_config()
            return {"backbone": sub}

        keys, deleted, parent = _analyze_get_config(without_super)
        self.assertEqual(keys, {"backbone"})
        self.assertEqual(deleted, set())
        self.assertIsNone(parent)

        def unpacked_super(self):
            return {**super().get_config(), "added": 1}

        keys, deleted, parent = _analyze_get_config(unpacked_super)
        self.assertEqual(keys, {"added"})
        self.assertEqual(deleted, set())
        self.assertEqual(parent, "super")
