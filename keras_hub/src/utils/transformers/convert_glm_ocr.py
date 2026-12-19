import numpy as np

from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionEncoder,
)
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import load_json
from keras_hub.src.utils.transformers.convert_qwen3_vl import _TEXT_PREFIX
from keras_hub.src.utils.transformers.convert_qwen3_vl import _VISION_PREFIX
from keras_hub.src.utils.transformers.convert_qwen3_vl import _checkpoint_keys
from keras_hub.src.utils.transformers.convert_qwen3_vl import _converter_config
from keras_hub.src.utils.transformers.convert_qwen3_vl import (
    _patch_embed_kernel,
)
from keras_hub.src.utils.transformers.convert_qwen3_vl import _port_linear
from keras_hub.src.utils.transformers.convert_qwen3_vl import _port_norm
from keras_hub.src.utils.transformers.convert_qwen3_vl import _rope_parameters
from keras_hub.src.utils.transformers.convert_qwen3_vl import _transpose
from keras_hub.src.utils.transformers.convert_qwen3_vl import (
    _transpose_and_reshape,
)

backbone_cls = GlmOcrBackbone

_TEXT_WEIGHTS = (
    "input_layernorm",
    "post_attention_layernorm",
    "post_self_attn_layernorm",
    "post_mlp_layernorm",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_up_proj",
    "mlp.down_proj",
)
_VISION_LINEAR_WEIGHTS = ("attn.qkv", "attn.proj") + tuple(
    f"mlp.{name}_proj" for name in ("gate", "up", "down")
)


def convert_vision_encoder_config(transformers_config):
    vision = transformers_config["vision_config"]
    if vision["hidden_act"] != "silu":
        raise ValueError("Vision `hidden_act` must be 'silu'.")
    if not vision["attention_bias"]:
        raise ValueError("Vision `attention_bias` must be True.")
    if vision["attention_dropout"] != 0:
        raise ValueError("Vision `attention_dropout` must be 0.")
    if vision.get("head_dim") not in (
        None,
        vision["hidden_size"] // vision["num_heads"],
    ):
        raise ValueError(
            "Vision `head_dim` must equal hidden_size // num_heads."
        )
    for key in ("patch_size", "temporal_patch_size"):
        if not isinstance(vision[key], int):
            raise ValueError(f"Vision `{key}` must be an integer.")
    rope = _rope_parameters(vision)
    if rope.get("rope_type", "axial") != "axial":
        raise ValueError("Vision `rope_type` must be 'axial'.")
    if rope.get("partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("Vision `partial_rotary_factor` must be 1.")
    rope_theta = rope.get("rope_theta")
    if rope_theta is None:
        rope_theta = vision["rope_theta"]
    return {
        key: vision[key]
        for key in (
            "depth",
            "hidden_size",
            "num_heads",
            "intermediate_size",
            "out_hidden_size",
            "patch_size",
            "temporal_patch_size",
            "in_channels",
            "spatial_merge_size",
        )
    } | {
        "layer_norm_epsilon": vision["rms_norm_eps"],
        "rope_max_wavelength": rope_theta,
    }


def convert_text_config(transformers_config):
    text = transformers_config["text_config"]
    if text["hidden_act"] != "silu":
        raise ValueError("Text `hidden_act` must be 'silu'.")
    if text.get("attention_bias", False):
        raise ValueError("Text `attention_bias` must be False.")
    tied = text["tie_word_embeddings"]
    if transformers_config.get("tie_word_embeddings", tied) != tied:
        raise ValueError("Top-level and text `tie_word_embeddings` must agree.")
    rope = _rope_parameters(text)
    if rope.get("rope_type", "default") != "default":
        raise ValueError("Text `rope_type` must be 'default'.")
    if (
        rope.get(
            "partial_rotary_factor", text.get("partial_rotary_factor", 1.0)
        )
        != 1.0
    ):
        raise ValueError("Text `partial_rotary_factor` must be 1.")
    if rope.get("mrope_interleaved", False):
        raise ValueError("Text `mrope_interleaved` must be False.")
    head_dim = text["head_dim"]
    mrope_section = rope["mrope_section"]
    if 2 * sum(mrope_section) != head_dim:
        raise ValueError(
            "Text `mrope_section` must cover the full head dimension."
        )
    rope_theta = rope.get("rope_theta")
    if rope_theta is None:
        rope_theta = text["rope_theta"]
    return {
        "vocabulary_size": text["vocab_size"],
        "num_layers": text["num_hidden_layers"],
        "num_query_heads": text["num_attention_heads"],
        "num_key_value_heads": text["num_key_value_heads"]
        or text["num_attention_heads"],
        "head_dim": head_dim,
        "hidden_dim": text["hidden_size"],
        "intermediate_dim": text["intermediate_size"],
        "rope_max_wavelength": rope_theta,
        "layer_norm_epsilon": text["rms_norm_eps"],
        "tie_word_embeddings": tied,
        "mrope_section": mrope_section,
        "dropout": text["attention_dropout"],
    }


def convert_backbone_config(
    transformers_config, cls=None, dtype=None, **kwargs
):
    config = convert_text_config(transformers_config)
    config["dtype"] = dtype
    if transformers_config.get("vision_config") is not None:
        vision = convert_vision_encoder_config(transformers_config)
        if vision["out_hidden_size"] != config["hidden_dim"]:
            raise ValueError(
                "Vision `out_hidden_size` must equal text `hidden_size`."
            )
        config["vision_encoder"] = GlmOcrVisionEncoder(**vision, dtype=dtype)
    return config


def load_image_converter_config(preset, transformers_config):
    vision = transformers_config.get("vision_config")
    if vision is None:
        return None
    processor = load_json(preset, "preprocessor_config.json")
    # As in transformers, `processor_config.json` takes precedence.
    if check_file_exists(preset, "processor_config.json"):
        nested = load_json(preset, "processor_config.json")
        processor.update(nested.get("image_processor", {}))
    # `_converter_config` has defaults for these, so require them here.
    for key in ("resample", "rescale_factor"):
        if key not in processor:
            raise KeyError(key)
    for key, supported in (
        ("do_resize", True),
        ("do_rescale", True),
        ("do_normalize", True),
        ("do_convert_rgb", True),
        ("do_center_crop", False),
        ("default_to_square", False),
    ):
        if processor.get(key, supported) != supported:
            raise ValueError(f"Only `{key}={supported}` is supported.")
    config = _converter_config(processor, vision)
    for key in ("patch_size", "temporal_patch_size", "spatial_merge_size"):
        if config[key] != vision[key]:
            raise ValueError(f"Processor `{key}` must match the vision config.")
    channels = vision["in_channels"]
    for key in ("image_mean", "image_std"):
        if len(processor[key]) != channels:
            raise ValueError(f"`{key}` must have {channels} values.")
    return config


def convert_tokenizer(cls, preset, **kwargs):
    config = load_json(preset, "tokenizer.json")
    vocab = config["model"]["vocab"]
    merges = config["model"]["merges"]
    if merges and isinstance(merges[0], list):
        merges = [" ".join(pair) for pair in merges]
    added = {token["content"]: token["id"] for token in config["added_tokens"]}
    vocab.update(added)
    kwargs.setdefault("unsplittable_tokens", list(added))
    return cls(vocabulary=vocab, merges=merges, **kwargs)


def expected_hf_keys(num_layers, vision_depth, tie_word_embeddings):
    """Return the checkpoint keys required by the backbone."""
    keys = {
        f"{_TEXT_PREFIX}.embed_tokens.weight",
        f"{_TEXT_PREFIX}.norm.weight",
    }
    if not tie_word_embeddings:
        keys.add("lm_head.weight")
    keys.update(
        f"{_TEXT_PREFIX}.layers.{i}.{name}.weight"
        for i in range(num_layers)
        for name in _TEXT_WEIGHTS
    )
    if vision_depth is None:
        return keys
    v = _VISION_PREFIX
    keys.update(
        f"{v}.{name}"
        for name in (
            "patch_embed.proj.weight",
            "patch_embed.proj.bias",
            "post_layernorm.weight",
            "downsample.weight",
            "downsample.bias",
            "merger.proj.weight",
            "merger.post_projection_norm.weight",
            "merger.post_projection_norm.bias",
            "merger.gate_proj.weight",
            "merger.up_proj.weight",
            "merger.down_proj.weight",
        )
    )
    for i in range(vision_depth):
        b = f"{v}.blocks.{i}"
        keys.update(
            f"{b}.{name}.weight"
            for name in ("norm1", "norm2", "attn.q_norm", "attn.k_norm")
        )
        keys.update(
            f"{b}.{name}.{suffix}"
            for name in _VISION_LINEAR_WEIGHTS
            for suffix in ("weight", "bias")
        )
    return keys


def _skipped_hf_keys(keys, num_layers, num_mtp_layers):
    """Keys of the multi-token prediction layers after the decoder layers."""
    prefixes = tuple(
        f"{_TEXT_PREFIX}.layers.{i}."
        for i in range(num_layers, num_layers + num_mtp_layers)
    )
    return {key for key in keys if key.startswith(prefixes)}


def convert_weights(backbone, loader, transformers_config):
    vision = backbone.vision_encoder
    expected = expected_hf_keys(
        backbone.num_layers,
        vision.depth if vision is not None else None,
        backbone.tie_word_embeddings,
    )
    # Open a single-file checkpoint so its key cache is populated.
    loader.has_tensor(f"{_TEXT_PREFIX}.embed_tokens.weight")
    keys = _checkpoint_keys(loader)
    skipped = _skipped_hf_keys(
        keys,
        backbone.num_layers,
        transformers_config["text_config"].get("num_nextn_predict_layers", 0),
    )
    if backbone.tie_word_embeddings:
        # A tied checkpoint may still carry a redundant `lm_head.weight`.
        skipped.add("lm_head.weight")
    vision_config = transformers_config.get("vision_config")
    if vision is None and vision_config is not None:
        skipped.update(
            expected_hf_keys(
                backbone.num_layers,
                vision_config["depth"],
                backbone.tie_word_embeddings,
            )
            - expected
        )
    missing = expected - keys
    unexpected = keys - expected - skipped
    if missing or unexpected:
        raise ValueError(
            f"GLM-OCR checkpoint keys differ. Missing: {sorted(missing)}, "
            f"unexpected: {sorted(unexpected)}"
        )
    ported = set()
    _convert_text_weights(backbone, loader, ported)
    if vision is not None:
        _convert_vision_weights(vision, loader, ported)
    if ported != expected:
        raise ValueError(
            "GLM-OCR ported keys differ. "
            f"Missing: {sorted(expected - ported)}, "
            f"unexpected: {sorted(ported - expected)}"
        )
    return backbone


def _convert_text_weights(backbone, loader, ported):
    def port(var, key, hook_fn=None):
        loader.port_weight(var, key, hook_fn=hook_fn)
        ported.add(key)

    embedding = backbone.token_embedding
    port(embedding.embeddings, f"{_TEXT_PREFIX}.embed_tokens.weight")
    if not backbone.tie_word_embeddings:
        port(embedding.reverse_embeddings, "lm_head.weight", _transpose)

    for i, layer in enumerate(backbone.transformer_layers):
        p = f"{_TEXT_PREFIX}.layers.{i}"
        for norm, name in (
            (layer._self_attention_layernorm, "input_layernorm"),
            (layer._feedforward_layernorm, "post_attention_layernorm"),
            (layer._post_self_attn_layernorm, "post_self_attn_layernorm"),
            (layer._post_mlp_layernorm, "post_mlp_layernorm"),
        ):
            port(norm.scale, f"{p}.{name}.weight")
        attn = layer._self_attention_layer
        for dense, name in (
            (attn._query_dense, "q_proj"),
            (attn._key_dense, "k_proj"),
            (attn._value_dense, "v_proj"),
            (attn._output_dense, "o_proj"),
        ):
            port(
                dense.kernel,
                f"{p}.self_attn.{name}.weight",
                _transpose_and_reshape,
            )
        key = f"{p}.mlp.gate_up_proj.weight"
        gate, up = np.split(loader.get_tensor(key), 2, axis=0)
        layer._feedforward_gate_dense.kernel.assign(gate.T)
        layer._feedforward_intermediate_dense.kernel.assign(up.T)
        ported.add(key)
        port(
            layer._feedforward_output_dense.kernel,
            f"{p}.mlp.down_proj.weight",
            _transpose,
        )
    port(backbone.layer_norm.scale, f"{_TEXT_PREFIX}.norm.weight")


def _downsample_kernel(x, _):
    return np.transpose(x, (2, 3, 1, 0))


def _convert_vision_weights(vision, loader, ported):
    def port(var, key, hook_fn=None):
        loader.port_weight(var, key, hook_fn=hook_fn)
        ported.add(key)

    v = _VISION_PREFIX
    port(
        vision.patch_embed.proj.kernel,
        f"{v}.patch_embed.proj.weight",
        _patch_embed_kernel,
    )
    port(vision.patch_embed.proj.bias, f"{v}.patch_embed.proj.bias")
    for i, block in enumerate(vision.blocks):
        b = f"{v}.blocks.{i}"
        port(block.norm1.scale, f"{b}.norm1.weight")
        port(block.norm2.scale, f"{b}.norm2.weight")
        port(block.attn.q_norm.scale, f"{b}.attn.q_norm.weight")
        port(block.attn.k_norm.scale, f"{b}.attn.k_norm.weight")
        _port_linear(loader, ported, block.attn.qkv, f"{b}.attn.qkv")
        _port_linear(loader, ported, block.attn.proj, f"{b}.attn.proj")
        for name in ("gate_proj", "up_proj", "down_proj"):
            _port_linear(
                loader, ported, getattr(block.mlp, name), f"{b}.mlp.{name}"
            )
    port(vision.post_layernorm.scale, f"{v}.post_layernorm.weight")
    merger = vision.merger
    port(merger.downsample.kernel, f"{v}.downsample.weight", _downsample_kernel)
    port(merger.downsample.bias, f"{v}.downsample.bias")
    port(merger.proj.kernel, f"{v}.merger.proj.weight", _transpose)
    _port_norm(
        loader,
        ported,
        merger.post_projection_norm,
        f"{v}.merger.post_projection_norm",
    )
    for name in ("gate_proj", "up_proj", "down_proj"):
        port(
            getattr(merger.mlp, name).kernel,
            f"{v}.merger.{name}.weight",
            _transpose,
        )
