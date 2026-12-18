import numpy as np

from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_embedder import (
    Gemma4UnifiedAudioEmbedder,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_vision_embedder import (
    Gemma4UnifiedVisionEmbedder,
)
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import load_json
from keras_hub.src.utils.transformers.convert_gemma4 import (
    _compute_scale_offset,
)
from keras_hub.src.utils.transformers.convert_gemma4 import (
    _convert_decoder_block,
)
from keras_hub.src.utils.transformers.convert_gemma4 import _resolve_prefix
from keras_hub.src.utils.transformers.convert_gemma4 import (  # noqa: F401
    convert_tokenizer,  # re-exported: the preset loader calls it on this module
)

backbone_cls = Gemma4UnifiedBackbone

# HF `Gemma4UnifiedImageProcessor` / `Gemma4UnifiedVideoProcessor` class
# defaults (`rescale_factor` comes from the HF base processors). HF fills
# any flag a `processor_config.json` section omits from these.
_HF_IMAGE_PROCESSOR_DEFAULTS = {
    "do_resize": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": False,
    "image_mean": [0.0, 0.0, 0.0],
    "image_std": [1.0, 1.0, 1.0],
}
_HF_VIDEO_PROCESSOR_DEFAULTS = {
    **_HF_IMAGE_PROCESSOR_DEFAULTS,
    "do_normalize": True,
}


def _with_hf_defaults(section, defaults):
    """Processor `section` with missing keys taken from HF `defaults`.

    An absent or `null` section counts as empty; explicit keys win.
    """
    return {**defaults, **(section or {})}


def _resolve_max_soft_tokens(image_processor, vision_config, processor_config):
    """Soft tokens per image, resolved one way for every consumer."""
    return (
        image_processor.get("max_soft_tokens")
        or processor_config.get("image_seq_length")
        or vision_config.get("num_soft_tokens")
        or vision_config.get("default_output_length")
        or 280
    )


def _image_processor_config(processor_config):
    """`image_processor` section; a missing key falls back to the top level.

    An explicit `"image_processor": null` means no image processor.
    """
    return processor_config.get("image_processor", processor_config) or {}


def load_image_converter_config(preset, transformers_config):
    """Return kwargs for Gemma4UnifiedImageConverter, or None for text-only."""
    vision_config = transformers_config.get("vision_config")
    if vision_config is None:
        return None
    if not check_file_exists(preset, "processor_config.json"):
        return None

    processor_config = load_json(preset, "processor_config.json")
    image_processor = _with_hf_defaults(
        _image_processor_config(processor_config), _HF_IMAGE_PROCESSOR_DEFAULTS
    )
    config = {
        "image_size": None,
        "patch_size": vision_config["patch_size"],
        "max_soft_tokens": _resolve_max_soft_tokens(
            image_processor, vision_config, processor_config
        ),
        "pooling_kernel_size": vision_config["pooling_kernel_size"],
    }
    # Validates `do_resize`; `None` scale / offset (no rescale or normalize)
    # means identity.
    config["scale"], config["offset"] = _compute_scale_offset(
        image_processor, "image_processor"
    )
    return config


def load_audio_converter_config(preset, transformers_config):
    """Return Gemma4UnifiedAudioConverter kwargs, or None if no audio."""
    if transformers_config.get("audio_config") is None:
        return None
    if not check_file_exists(preset, "processor_config.json"):
        return None

    processor_config = load_json(preset, "processor_config.json")
    feature_extractor = processor_config["feature_extractor"]
    return {
        "audio_samples_per_token": feature_extractor["audio_samples_per_token"],
        "sampling_rate": feature_extractor["sampling_rate"],
    }


def load_video_converter_config(preset, transformers_config):
    """Return Gemma4UnifiedVideoConverter kwargs, or None if no video."""
    if transformers_config.get("vision_config") is None:
        return None
    if not check_file_exists(preset, "processor_config.json"):
        return None

    processor_config = load_json(preset, "processor_config.json")
    video_proc = processor_config.get("video_processor")
    if not video_proc:
        # Absent or an explicit `"video_processor": null`.
        return None

    scale, offset = _compute_scale_offset(
        _with_hf_defaults(video_proc, _HF_VIDEO_PROCESSOR_DEFAULTS),
        "video_processor",
    )
    return {
        "num_frames": video_proc["num_frames"],
        "max_soft_tokens": video_proc["max_soft_tokens"],
        "patch_size": video_proc["patch_size"],
        "pooling_kernel_size": video_proc["pooling_kernel_size"],
        "scale": scale,
        "offset": offset,
    }


def load_preprocessor_config(preset, transformers_config):
    """Return extra Gemma4UnifiedCausalLMPreprocessor kwargs."""
    if not check_file_exists(preset, "processor_config.json"):
        return {}

    processor_config = load_json(preset, "processor_config.json")
    result = {}

    feature_extractor = processor_config.get("feature_extractor")
    if feature_extractor is not None:
        result["audio_input_feat_size"] = feature_extractor[
            "audio_samples_per_token"
        ]

    video_proc = processor_config.get("video_processor")
    if video_proc:
        result.update(
            {
                "num_frames_per_video": video_proc["num_frames"],
                "num_vision_tokens_per_frame": video_proc["max_soft_tokens"],
                "video_fps": 24.0,
            }
        )

    vision_config = transformers_config.get("vision_config")
    if vision_config is not None:
        # Same resolution as `load_image_converter_config`, so the
        # preprocessor's placeholder count matches the converter's output.
        result["num_vision_tokens_per_image"] = _resolve_max_soft_tokens(
            _image_processor_config(processor_config),
            vision_config,
            processor_config,
        )
    return result


def convert_backbone_config(transformers_config, cls=None, dtype=None):
    """Map a Transformers config dict → Gemma4UnifiedBackbone kwargs."""
    model_type = transformers_config["model_type"]
    is_text_only = model_type in ("gemma4_text", "gemma4_unified_text")

    if is_text_only:
        text_cfg = transformers_config
        vision_encoder = None
        audio_encoder = None
    else:
        text_cfg = transformers_config["text_config"]

        vis_cfg = transformers_config.get("vision_config")
        if vis_cfg is not None:
            patch_size = vis_cfg["patch_size"]
            pooling_kernel_size = vis_cfg["pooling_kernel_size"]
            model_patch_size = vis_cfg.get("model_patch_size") or (
                patch_size * pooling_kernel_size
            )
            num_soft_tokens = (
                vis_cfg.get("num_soft_tokens")
                or vis_cfg.get("default_output_length")
                or 280
            )
            vision_encoder = Gemma4UnifiedVisionEmbedder(
                hidden_dim=vis_cfg["mm_embed_dim"],
                output_dim=text_cfg["hidden_size"],
                model_patch_size=model_patch_size,
                mm_posemb_size=vis_cfg["mm_posemb_size"],
                num_soft_tokens=num_soft_tokens,
                pooling_kernel_size=pooling_kernel_size,
                patch_size=patch_size,
                layer_norm_epsilon=vis_cfg["rms_norm_eps"],
                dtype=dtype,
            )
        else:
            vision_encoder = None

        aud_cfg = transformers_config.get("audio_config")
        if aud_cfg is not None:
            audio_encoder = Gemma4UnifiedAudioEmbedder(
                hidden_dim=text_cfg["hidden_size"],
                audio_embed_dim=aud_cfg["audio_embed_dim"],
                layer_norm_epsilon=aud_cfg["rms_norm_eps"],
                dtype=dtype,
            )
        else:
            audio_encoder = None

    layer_types = text_cfg["layer_types"]
    if layer_types and len(layer_types) > 1:
        try:
            first_idx = layer_types.index("full_attention")
            second_idx = layer_types.index("full_attention", first_idx + 1)
            sliding_window_pattern = second_idx - first_idx
        except ValueError:
            sliding_window_pattern = 6
    else:
        sliding_window_pattern = (
            text_cfg.get("_sliding_window_pattern")
            or text_cfg.get("sliding_window_pattern")
            or 6
        )

    global_head_dim = text_cfg["global_head_dim"]
    rope_params = text_cfg.get("rope_parameters") or {}
    full_rope = rope_params.get("full_attention") or {}
    sliding_rope = rope_params.get("sliding_attention") or {}

    global_rope_partial_rotary_factor = (
        full_rope.get("partial_rotary_factor") or 1.0
    )
    global_rope_theta = full_rope.get("rope_theta")
    if global_rope_theta is None:
        global_rope_theta = text_cfg.get("rope_theta")

    rope_type = full_rope.get("rope_type", "default")
    if rope_type not in ("proportional", "default"):
        raise ValueError(f"Unsupported rope_type: {rope_type}.")
    local_rope_theta = sliding_rope.get("rope_theta")
    if local_rope_theta is None:
        local_rope_theta = text_cfg.get("rope_theta")

    # Keys every published Gemma 4 unified text config (12B-it and the
    # assistant) serializes are indexed; only keys absent there
    # (`attn_logit_softcapping`, top-level `rope_theta`) use `.get`.
    attention_k_eq_v = text_cfg["attention_k_eq_v"]
    num_global_kv_heads = (
        text_cfg.get("num_global_key_value_heads", None)
        if attention_k_eq_v
        else None
    )

    sliding_window = text_cfg["sliding_window"]
    use_sliding_window = bool(sliding_window and sliding_window > 0)

    hf_bidir = text_cfg.get("use_bidirectional_attention")
    use_vision_bidirectional_attention = hf_bidir == "vision"

    return {
        "vocabulary_size": text_cfg["vocab_size"],
        "image_size": None,
        "num_layers": text_cfg["num_hidden_layers"],
        "num_query_heads": text_cfg["num_attention_heads"],
        "num_key_value_heads": text_cfg["num_key_value_heads"],
        "hidden_dim": text_cfg["hidden_size"],
        "intermediate_dim": text_cfg["intermediate_size"],
        "head_dim": text_cfg["head_dim"],
        "global_head_dim": global_head_dim,
        "attention_logit_soft_cap": text_cfg.get(
            "attn_logit_softcapping", None
        ),
        "final_logit_soft_cap": text_cfg["final_logit_softcapping"],
        "use_sliding_window_attention": use_sliding_window,
        "sliding_window_size": sliding_window or 512,
        "sliding_window_pattern": sliding_window_pattern,
        "layer_norm_epsilon": text_cfg["rms_norm_eps"],
        "layer_types": layer_types,
        "vision_encoder": vision_encoder,
        "audio_encoder": audio_encoder,
        "num_kv_shared_layers": text_cfg["num_kv_shared_layers"],
        "num_global_key_value_heads": num_global_kv_heads,
        "hidden_size_per_layer_input": (
            text_cfg.get("hidden_size_per_layer_input") or 0
        ),
        "vocab_size_per_layer_input": text_cfg.get(
            "vocab_size_per_layer_input", None
        ),
        "global_rope_partial_rotary_factor": global_rope_partial_rotary_factor,
        "global_rope_wavelength": global_rope_theta,
        "local_rope_wavelength": local_rope_theta,
        "use_double_wide_mlp": text_cfg.get("use_double_wide_mlp", False),
        "enable_moe_block": text_cfg.get("enable_moe_block", False),
        "num_experts": text_cfg.get("num_experts", None),
        "expert_intermediate_dim": (
            text_cfg.get("moe_intermediate_size")
            or text_cfg.get("expert_intermediate_size")
        ),
        "num_experts_per_token": text_cfg.get("top_k_experts") or 8,
        "use_vision_bidirectional_attention": (
            use_vision_bidirectional_attention
        ),
        "dtype": dtype,
    }


def convert_weights(backbone, loader, transformers_config):
    model_type = transformers_config["model_type"]
    is_text_only = model_type in ("gemma4_text", "gemma4_unified_text")

    if is_text_only:
        text_prefix = _resolve_prefix(loader, ["model", "language_model", ""])
    else:
        text_prefix = _resolve_prefix(
            loader,
            ["model.language_model", "language_model"],
        )

    def hf_key(suffix):
        if text_prefix:
            return f"{text_prefix}.{suffix}"
        return suffix

    loader.port_weight(
        keras_variable=backbone.get_layer("token_embedding").embeddings,
        hf_weight_key=hf_key("embed_tokens.weight"),
    )

    if backbone.hidden_size_per_layer_input > 0:
        loader.port_weight(
            keras_variable=backbone.get_layer(
                "per_layer_token_embedding"
            ).embeddings,
            hf_weight_key=hf_key("embed_tokens_per_layer.weight"),
        )
        loader.port_weight(
            keras_variable=backbone.get_layer(
                "per_layer_model_projection"
            ).kernel,
            hf_weight_key=hf_key("per_layer_model_projection.weight"),
            hook_fn=lambda x, _: np.transpose(x),
        )
        loader.port_weight(
            keras_variable=backbone.get_layer(
                "per_layer_projection_norm"
            ).scale,
            hf_weight_key=hf_key("per_layer_projection_norm.weight"),
        )

    vision_encoder = backbone.vision_encoder
    if vision_encoder is not None:
        _convert_unified_vision_embedder(
            vision_encoder, loader, transformers_config
        )

    audio_encoder = backbone.audio_encoder
    if audio_encoder is not None:
        _convert_unified_audio_embedder(
            audio_encoder, loader, transformers_config
        )

    for i in range(backbone.num_layers):
        decoder_layer = backbone.get_layer(f"decoder_block_{i}")
        _convert_decoder_block(decoder_layer, i, loader, hf_key)

    loader.port_weight(
        keras_variable=backbone.get_layer("final_normalization").scale,
        hf_weight_key=hf_key("norm.weight"),
    )

    return backbone


def _resolve_vision_embedder_prefix(loader):
    """Detect vision patch-embedder prefix across transformers 5.10 and >=5.13.

    Both layouts have `model.embed_vision.embedding_projection.weight`, so we
    probe `patch_dense.weight` specifically to distinguish 5.10
    (`model.vision_embedder.*`) from >=5.13 (`model.embed_vision.*`).
    """
    for candidate in ("model.vision_embedder", "model.embed_vision"):
        try:
            loader.get_tensor(f"{candidate}.patch_dense.weight")
            return candidate
        except Exception:
            continue
    return "model.vision_embedder"


def _convert_unified_vision_embedder(
    vision_embedder, loader, transformers_config
):
    """Port unified vision-embedder weights from HF."""
    vis_prefix = _resolve_vision_embedder_prefix(loader)
    proj_prefix = "model.embed_vision"

    loader.port_weight(
        keras_variable=vision_embedder.get_layer("patch_ln1").gamma,
        hf_weight_key=f"{vis_prefix}.patch_ln1.weight",
    )
    loader.port_weight(
        keras_variable=vision_embedder.get_layer("patch_ln1").beta,
        hf_weight_key=f"{vis_prefix}.patch_ln1.bias",
    )

    loader.port_weight(
        keras_variable=vision_embedder.get_layer("patch_dense").kernel,
        hf_weight_key=f"{vis_prefix}.patch_dense.weight",
        hook_fn=lambda x, _: np.transpose(x),
    )
    loader.port_weight(
        keras_variable=vision_embedder.get_layer("patch_dense").bias,
        hf_weight_key=f"{vis_prefix}.patch_dense.bias",
    )

    loader.port_weight(
        keras_variable=vision_embedder.get_layer("patch_ln2").gamma,
        hf_weight_key=f"{vis_prefix}.patch_ln2.weight",
    )
    loader.port_weight(
        keras_variable=vision_embedder.get_layer("patch_ln2").beta,
        hf_weight_key=f"{vis_prefix}.patch_ln2.bias",
    )

    loader.port_weight(
        keras_variable=vision_embedder.get_layer("pos_embedding_x").embeddings,
        hf_weight_key=f"{vis_prefix}.pos_embedding",
        hook_fn=lambda x, _: x[:, 0, :],
    )
    loader.port_weight(
        keras_variable=vision_embedder.get_layer("pos_embedding_y").embeddings,
        hf_weight_key=f"{vis_prefix}.pos_embedding",
        hook_fn=lambda x, _: x[:, 1, :],
    )

    loader.port_weight(
        keras_variable=vision_embedder.get_layer("pos_norm").gamma,
        hf_weight_key=f"{vis_prefix}.pos_norm.weight",
    )
    loader.port_weight(
        keras_variable=vision_embedder.get_layer("pos_norm").beta,
        hf_weight_key=f"{vis_prefix}.pos_norm.bias",
    )

    loader.port_weight(
        keras_variable=vision_embedder.get_layer("embedding_projection").kernel,
        hf_weight_key=f"{proj_prefix}.embedding_projection.weight",
        hook_fn=lambda x, _: np.transpose(x),
    )


def _convert_unified_audio_embedder(
    audio_embedder, loader, transformers_config
):
    """Port unified audio-embedder weights from HF."""
    aud_prefix = "model.embed_audio"

    loader.port_weight(
        keras_variable=audio_embedder.embedding_projection.kernel,
        hf_weight_key=f"{aud_prefix}.embedding_projection.weight",
        hook_fn=lambda x, _: np.transpose(x),
    )
