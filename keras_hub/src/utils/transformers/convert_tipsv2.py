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
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = TIPSv2Backbone

# PIL resampling codes used by HF processor configs.
_RESAMPLE = {0: "nearest", 2: "bilinear", 3: "bicubic"}


def _encoder_kwargs(transformers_config):
    """Map the nested HF config.json to encoder constructor kwargs."""
    vision = transformers_config["vision_config"]
    text = transformers_config["text_config"]

    hidden_size = vision["hidden_size"]
    img_size = vision["image_size"]
    num_channels = vision["num_channels"]
    image_shape = (img_size, img_size, num_channels)
    vision_kwargs = {
        "patch_size": vision["patch_size"],
        "hidden_dim": hidden_size,
        "num_layers": vision["num_hidden_layers"],
        "num_heads": vision["num_attention_heads"],
        "intermediate_dim": int(hidden_size * vision["mlp_ratio"]),
        "init_values": vision["layerscale_value"],
        "num_register_tokens": vision["num_register_tokens"],
        "ffn_layer": "swiglu" if vision["use_swiglu_ffn"] else "mlp",
        "image_shape": image_shape,
        "position_embedding_shape": image_shape,
        "antialias_in_interpolation": vision["interpolate_antialias"],
        "interpolation_mode": "bilinear",
    }

    text_hidden = text["hidden_size"]
    text_kwargs = {
        "vocabulary_size": text["vocab_size"],
        "embedding_dim": text_hidden,
        "hidden_dim": text_hidden,
        "num_layers": text["num_hidden_layers"],
        "num_heads": text["num_attention_heads"],
        "intermediate_dim": text["intermediate_size"],
        "max_sequence_length": text["max_position_embeddings"],
    }
    temperature = transformers_config["temperature_init_value"]
    return vision_kwargs, text_kwargs, temperature


def convert_backbone_config(
    transformers_config, cls=None, dtype=None, image_shape=None, **kwargs
):
    """Build KerasHub config from the HF config.json."""
    vision_kwargs, text_kwargs, temperature = _encoder_kwargs(
        transformers_config
    )
    if image_shape is not None:
        vision_kwargs["image_shape"] = image_shape
    return {
        "vision_encoder": TIPSv2VisionEncoder(**vision_kwargs, dtype=dtype),
        "text_encoder": TIPSv2TextEncoder(**text_kwargs, dtype=dtype),
        "temperature": temperature,
        "dtype": dtype,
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

    def port_fused_qkv(mha, hf_prefix, num_heads, hidden_dim):
        """Split fused HF QKV and proj weights into MultiHeadAttention."""
        head_dim = hidden_dim // num_heads
        for idx, proj in enumerate(
            (mha.query_dense, mha.key_dense, mha.value_dense)
        ):
            start = idx * hidden_dim
            end = (idx + 1) * hidden_dim
            loader.port_weight(
                proj.kernel,
                f"{hf_prefix}.qkv.weight",
                hook_fn=lambda x, _, s=start, e=end: np.reshape(
                    x[s:e].T, (hidden_dim, num_heads, head_dim)
                ),
            )
            loader.port_weight(
                proj.bias,
                f"{hf_prefix}.qkv.bias",
                hook_fn=lambda x, _, s=start, e=end: np.reshape(
                    x[s:e], (num_heads, head_dim)
                ),
            )
        loader.port_weight(
            mha.output_dense.kernel,
            f"{hf_prefix}.proj.weight",
            hook_fn=lambda x, _: np.reshape(
                x.T, (num_heads, head_dim, hidden_dim)
            ),
        )
        loader.port_weight(
            mha.output_dense.bias,
            f"{hf_prefix}.proj.bias",
        )

    vision = backbone.vision_encoder
    text = backbone.text_encoder

    # ── Vision Encoder ──────────────────────────────────────────────

    # CLS token.
    loader.port_weight(
        vision.embeddings.cls_token,
        "vision_encoder.cls_token",
    )

    # Position embeddings: port once at checkpoint resolution, then
    # interpolate to the target `image_shape`.
    embeddings = vision.embeddings
    loader.port_weight(
        embeddings.position_embeddings,
        "vision_encoder.pos_embed",
    )
    embeddings.interpolated_position_embeddings.assign(
        embeddings._interpolate_position_embeddings(
            embeddings.position_embeddings,
            patch_size=embeddings.patch_size,
            source_shape=embeddings.position_embedding_shape,
            target_shape=embeddings.image_shape,
            antialias=embeddings.antialias_in_interpolation,
            interpolation=embeddings.interpolation_mode,
        )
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

    # Vision transformer blocks (DINOV2Layer).
    for i, block in enumerate(vision.vision_blocks):
        prefix = f"vision_encoder.blocks.{i}"

        # Norm 1.
        port_ln(block.norm1, f"{prefix}.norm1")

        # Attention: split fused QKV + output projection into MHA.
        port_fused_qkv(
            block.attention.attention,
            f"{prefix}.attn",
            vision.num_heads,
            vision.hidden_dim,
        )

        # LayerScale 1.
        loader.port_weight(block.layer_scale1.lambda1, f"{prefix}.ls1.gamma")

        # Norm 2.
        port_ln(block.norm2, f"{prefix}.norm2")

        # MLP / SwiGLU.
        if vision.ffn_layer == "swiglu":
            port_dense(block.mlp.weights_in, f"{prefix}.mlp.w12")
            port_dense(block.mlp.weights_out, f"{prefix}.mlp.w3")
        else:
            port_dense(block.mlp.fc1, f"{prefix}.mlp.fc1")
            port_dense(block.mlp.fc2, f"{prefix}.mlp.fc2")

        # LayerScale 2.
        loader.port_weight(block.layer_scale2.lambda1, f"{prefix}.ls2.gamma")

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
    """Image converter kwargs read from HF's `processor_config.json`."""
    processor_config = load_json(preset, "processor_config.json")
    image_processor = processor_config["image_processor"]

    if not image_processor["do_resize"]:
        raise ValueError(
            "TIPSv2ImageConverter requires `do_resize=True`. "
            f"Received: do_resize={image_processor['do_resize']}"
        )
    if image_processor["do_normalize"]:
        raise ValueError(
            "TIPSv2ImageConverter does not support `do_normalize=True`. "
            f"Received: do_normalize={image_processor['do_normalize']}"
        )
    resample = image_processor["resample"]
    if resample not in _RESAMPLE:
        raise ValueError(
            f"Unsupported `resample={resample}`. Supported values are "
            f"{sorted(_RESAMPLE)}."
        )
    size = image_processor["size"]
    if isinstance(size, dict):
        image_size = (size["height"], size["width"])
    else:
        image_size = (size, size)
    scale = (
        image_processor["rescale_factor"]
        if image_processor["do_rescale"]
        else None
    )
    return {
        "image_size": image_size,
        "scale": scale,
        "crop_to_aspect_ratio": False,
        "interpolation": _RESAMPLE[resample],
        "antialias": True,
    }
