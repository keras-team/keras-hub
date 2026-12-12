"""Weight converter for TIPSv2 models.

Converts weights from the HF custom-code format (google/tipsv2-*) to
KerasHub's TIPSv2Backbone format.

Note: TIPSv2 uses custom code on HF (trust_remote_code=True), NOT the
standard HF Transformers model registry. Weight keys follow PyTorch
module paths from the HF repo's modeling_tips.py / image_encoder.py /
text_encoder.py.
"""

import numpy as np

from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone
from keras_hub.src.models.tipsv2.tipsv2_text_encoder import TIPSv2TextEncoder
from keras_hub.src.models.tipsv2.tipsv2_vision_encoder import (
    TIPSv2VisionEncoder,
)
from keras_hub.src.utils.preset_utils import get_file

backbone_cls = TIPSv2Backbone

# (hidden_size, num_hidden_layers) → (num_heads, mlp_ratio,
# num_register_tokens). HF's `TIPSv2Config` maps the same geometry to its
# `vit_*` factory (`_VISION_FN_BY_GEOMETRY`, configuration_tips.py:6-11), and
# the factory hard-codes these three (image_encoder.py:948-1002). HF's model
# never reads `num_attention_heads`, `mlp_ratio` or `num_register_tokens`
# from config.json (modeling_tips.py:67-75 passes none of them), so neither
# do we. `qkv_bias`, `layer_norm_eps` and `hidden_act` are likewise fixed
# by `VisionTransformer` (image_encoder.py:617, 624, 662).
_VISION_FACTORY = {
    (768, 12): (12, 4.0, 1),  # vit_base
    (1024, 24): (16, 4.0, 1),  # vit_large
    (1152, 27): (16, 4304 / 1152, 1),  # vit_so400m
    (1536, 40): (24, 4.0, 1),  # vit_giant2
}

# Defaults HF's `TIPSv2Config.__init__` applies when a key is absent from
# `vision_config` / `text_config` (configuration_tips.py:29-43, revision
# ed1e4dc6). Mirrored so a converted model is built exactly like the HF
# reference; there is no other source for an omitted value. Only keys whose
# value reaches HF's model are listed.
_HF_VISION_DEFAULTS = {
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "patch_size": 14,
    "image_size": 448,
    "use_swiglu_ffn": False,
    "layerscale_value": 1.0,
}
_HF_TEXT_DEFAULTS = {
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "vocab_size": 32000,
    "max_position_embeddings": 64,
}


def _hf_value(section, defaults, key):
    """`section[key]`, or HF's own default for `key` when it is absent."""
    if key in section:
        return section[key]
    return defaults[key]


def _encoder_kwargs(transformers_config):
    """Map the nested HF config.json to encoder constructor kwargs."""
    vision = transformers_config["vision_config"]
    text = transformers_config["text_config"]

    hidden_size = _hf_value(vision, _HF_VISION_DEFAULTS, "hidden_size")
    depth = _hf_value(vision, _HF_VISION_DEFAULTS, "num_hidden_layers")
    if (hidden_size, depth) not in _VISION_FACTORY:
        raise ValueError(
            "Unsupported TIPSv2 vision geometry: "
            f"hidden_size={hidden_size}, num_hidden_layers={depth}. "
            f"Supported: {sorted(_VISION_FACTORY)}"
        )
    num_heads, mlp_ratio, num_registers = _VISION_FACTORY[(hidden_size, depth)]
    img_size = _hf_value(vision, _HF_VISION_DEFAULTS, "image_size")
    use_swiglu = _hf_value(vision, _HF_VISION_DEFAULTS, "use_swiglu_ffn")
    vision_kwargs = {
        "patch_size": _hf_value(vision, _HF_VISION_DEFAULTS, "patch_size"),
        "hidden_dim": hidden_size,
        "num_layers": depth,
        "num_heads": num_heads,
        "mlp_ratio": mlp_ratio,
        "init_values": _hf_value(
            vision, _HF_VISION_DEFAULTS, "layerscale_value"
        ),
        "num_register_tokens": num_registers,
        "ffn_layer": "swiglu" if use_swiglu else "mlp",
        "image_shape": (img_size, img_size, 3),
        "position_embedding_shape": (img_size, img_size, 3),
        # HF builds the vision encoder with `interpolate_antialias=True` and
        # `interpolate_offset=0.0` (modeling_tips.py:73-74) and ignores the
        # config.json keys of the same name; its `interpolate_pos_encoding`
        # resizes with `mode="bilinear"` (image_encoder.py:776-783).
        "antialias_in_interpolation": True,
        "interpolation_mode": "bilinear",
    }

    # HF's `TextEncoder` takes only these keys (modeling_tips.py:77-85).
    # `scale_sqrt_depth`, `pad_token_id`, `pooling_epsilon`, `layer_norm_eps`
    # and `hidden_act` in config.json are not read; HF hard-codes them
    # (text_encoder.py:296, 47, 245, 168, 174), and so does TIPSv2TextEncoder.
    text_hidden = _hf_value(text, _HF_TEXT_DEFAULTS, "hidden_size")
    text_kwargs = {
        "vocabulary_size": _hf_value(text, _HF_TEXT_DEFAULTS, "vocab_size"),
        "embedding_dim": text_hidden,
        "hidden_dim": text_hidden,
        "num_layers": _hf_value(text, _HF_TEXT_DEFAULTS, "num_hidden_layers"),
        "num_heads": _hf_value(text, _HF_TEXT_DEFAULTS, "num_attention_heads"),
        "intermediate_dim": _hf_value(
            text, _HF_TEXT_DEFAULTS, "intermediate_size"
        ),
        # HF truncates token ids to `max_position_embeddings`
        # (modeling_tips.py:116) and computes positions per length; the
        # sinusoidal table here covers the same range.
        "max_sequence_length": _hf_value(
            text, _HF_TEXT_DEFAULTS, "max_position_embeddings"
        ),
    }
    # config.json stores the pretrained value as `temperature_init_value`;
    # HF's `TIPSv2Config` exposes it as `config.temperature` at runtime.
    temperature = transformers_config["temperature_init_value"]
    return vision_kwargs, text_kwargs, temperature


def convert_backbone_config(transformers_config):
    """Build KerasHub config from the HF config.json."""
    vision_kwargs, text_kwargs, temperature = _encoder_kwargs(
        transformers_config
    )
    return {
        "vision_encoder": TIPSv2VisionEncoder(**vision_kwargs),
        "text_encoder": TIPSv2TextEncoder(**text_kwargs),
        "temperature": temperature,
    }


def convert_weights(backbone, loader, transformers_config):
    """Port weights from HF safetensors to KerasHub backbone."""

    def port_dense(keras_layer, hf_prefix):
        """Port a Dense layer (transpose weight)."""
        loader.port_weight(
            keras_layer.kernel,
            f"{hf_prefix}.weight",
            hook_fn=lambda x, _: x.T,
        )
        if keras_layer.bias is not None:
            loader.port_weight(
                keras_layer.bias,
                f"{hf_prefix}.bias",
            )

    def port_ln(keras_layer, hf_prefix):
        """Port a LayerNormalization layer."""
        loader.port_weight(keras_layer.gamma, f"{hf_prefix}.weight")
        loader.port_weight(keras_layer.beta, f"{hf_prefix}.bias")

    vision = backbone.vision_encoder
    text = backbone.text_encoder

    # ── Vision Encoder ──────────────────────────────────────────────

    # CLS token.
    loader.port_weight(
        vision.embeddings.cls_token,
        "vision_encoder.cls_token",
    )

    # Position embeddings. The checkpoint table is at `image_shape`, so it
    # is also the interpolated table the forward pass uses.
    embeddings = vision.embeddings
    if embeddings.position_embedding_shape != embeddings.image_shape:
        raise ValueError(
            "TIPSv2 conversion expects `position_embedding_shape` to equal "
            "`image_shape`. Received: position_embedding_shape="
            f"{embeddings.position_embedding_shape}, "
            f"image_shape={embeddings.image_shape}"
        )
    loader.port_weight(
        embeddings.position_embeddings,
        "vision_encoder.pos_embed",
    )
    loader.port_weight(
        embeddings.interpolated_position_embeddings,
        "vision_encoder.pos_embed",
    )

    # Register tokens.
    if vision.num_register_tokens > 0:
        loader.port_weight(
            vision.embeddings.register_tokens,
            "vision_encoder.register_tokens",
        )

    # Patch embedding (Conv2D).
    loader.port_weight(
        vision.embeddings.patch_embeddings.projection.kernel,
        "vision_encoder.patch_embed.proj.weight",
        hook_fn=lambda x, _: np.transpose(x, (2, 3, 1, 0)),
    )
    loader.port_weight(
        vision.embeddings.patch_embeddings.projection.bias,
        "vision_encoder.patch_embed.proj.bias",
    )

    # Vision transformer blocks.
    for i, block in enumerate(vision.vision_blocks):
        prefix = f"vision_encoder.blocks.{i}"

        # Norm 1.
        port_ln(block.norm1, f"{prefix}.norm1")

        # Attention: fused QKV.
        port_dense(block.attn.qkv, f"{prefix}.attn.qkv")
        port_dense(block.attn.proj, f"{prefix}.attn.proj")

        # LayerScale 1.
        if block.ls1 is not None:
            loader.port_weight(block.ls1.gamma, f"{prefix}.ls1.gamma")

        # Norm 2.
        port_ln(block.norm2, f"{prefix}.norm2")

        # MLP / SwiGLU.
        if vision.ffn_layer == "swiglu":
            port_dense(block.mlp.w12, f"{prefix}.mlp.w12")
            port_dense(block.mlp.w3, f"{prefix}.mlp.w3")
        else:
            port_dense(block.mlp.fc1, f"{prefix}.mlp.fc1")
            port_dense(block.mlp.fc2, f"{prefix}.mlp.fc2")

        # LayerScale 2.
        if block.ls2 is not None:
            loader.port_weight(block.ls2.gamma, f"{prefix}.ls2.gamma")

    # Vision final norm.
    port_ln(vision.layernorm, "vision_encoder.norm")

    # ── Text Encoder ────────────────────────────────────────────────

    # Token embedding.
    loader.port_weight(
        text.token_embedding.embeddings,
        "text_encoder.token_embedding.weight",
    )

    # Text transformer blocks.

    for i, block in enumerate(text.text_blocks):
        prefix = f"text_encoder.transformer.resblocks.{i}"

        # LayerNorm 1.
        port_ln(block.ln_1, f"{prefix}.ln_1")

        # Attention: The HF text encoder uses nn.MultiheadAttention which
        # stores fused in_proj_weight (3*D, D) and in_proj_bias (3*D,),
        # plus out_proj.
        loader.port_weight(
            block.attn.in_proj.kernel,
            f"{prefix}.attn.in_proj_weight",
            hook_fn=lambda x, _: x.T,
        )
        loader.port_weight(
            block.attn.in_proj.bias,
            f"{prefix}.attn.in_proj_bias",
        )
        loader.port_weight(
            block.attn.out_proj.kernel,
            f"{prefix}.attn.out_proj.weight",
            hook_fn=lambda x, _: x.T,
        )
        loader.port_weight(
            block.attn.out_proj.bias,
            f"{prefix}.attn.out_proj.bias",
        )

        # LayerNorm 2.
        port_ln(block.ln_2, f"{prefix}.ln_2")

        # MLP.
        port_dense(block.mlp.c_fc, f"{prefix}.mlp.c_fc")
        port_dense(block.mlp.c_proj, f"{prefix}.mlp.c_proj")

    # Text final norm.
    port_ln(text.ln_final, "text_encoder.ln_final")


def convert_tokenizer(cls, preset, **kwargs):
    """Load the SentencePiece `tokenizer.model` shipped with the checkpoint.

    `TIPSv2Tokenizer` lowercases and adds no BOS/EOS, as HF's `Tokenizer`
    does (text_encoder.py:33-40).
    """
    return cls(get_file(preset, "tokenizer.model"), **kwargs)


def load_image_converter_config(preset, transformers_config):
    """Image converter kwargs matching HF's reference preprocessing.

    The HF reference resizes straight to the checkpoint resolution with
    bilinear filtering and scales to `[0, 1]` with no normalization
    (README `transforms.Resize((448, 448))` + `ToTensor()`, and
    processor_config.json `resample=2`, `rescale_factor=1/255`,
    `do_normalize=false`).
    """
    vision = transformers_config["vision_config"]
    size = _hf_value(vision, _HF_VISION_DEFAULTS, "image_size")
    return {
        "image_size": (size, size),
        "scale": 1.0 / 255.0,
        "crop_to_aspect_ratio": False,
        "interpolation": "bilinear",
        "antialias": True,
    }
