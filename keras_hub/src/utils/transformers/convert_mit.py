"""Convert MiT (SegFormer encoder) checkpoints from Hugging Face.

Hugging Face stores the Mix Transformer (MiT) encoder of SegFormer under
`model_type="segformer"`. This converter loads the encoder into
`MiTBackbone`, and the ImageNet classification head of
`SegformerForImageClassification` checkpoints into `MiTImageClassifier`.
The SegFormer decode head of `SegformerForSemanticSegmentation` checkpoints
(e.g. `nvidia/segformer-b0-finetuned-ade-512-512`) is not converted; only
their encoder is loaded.

Weights are read from `.safetensors` files. Some repositories, such as the
ImageNet-pretrained `nvidia/mit-b0` to `nvidia/mit-b5`, only publish PyTorch
`.bin` weights; re-save those with `save_pretrained()` (which writes
safetensors) and load the local directory instead.
"""

import keras
import numpy as np

from keras_hub.src.models.mit.mit_backbone import MiTBackbone
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = MiTBackbone

# Hugging Face `resample` values (PIL filters) to Keras interpolation modes.
_RESAMPLE_TO_INTERPOLATION = {0: "nearest", 2: "bilinear", 3: "bicubic"}


def convert_backbone_config(transformers_config):
    num_layers = transformers_config["num_encoder_blocks"]
    per_layer_keys = (
        "depths",
        "hidden_sizes",
        "num_attention_heads",
        "sr_ratios",
        "patch_sizes",
        "strides",
        "mlp_ratios",
    )
    for key in per_layer_keys:
        if len(transformers_config[key]) != num_layers:
            raise ValueError(
                f"`{key}` must have `num_encoder_blocks={num_layers}` "
                f"entries. Received: {key}={transformers_config[key]}"
            )
    # `MiTBackbone` hardcodes a MixFFN expansion ratio of 4 and GELU; fail
    # loudly instead of building a model that does not match the checkpoint.
    if any(ratio != 4 for ratio in transformers_config["mlp_ratios"]):
        raise ValueError(
            "`MiTBackbone` only supports `mlp_ratios` of 4. Received: "
            f"mlp_ratios={transformers_config['mlp_ratios']}"
        )
    hidden_act = transformers_config.get("hidden_act", "gelu")
    if hidden_act != "gelu":
        raise ValueError(
            "`MiTBackbone` only supports `hidden_act='gelu'`. Received: "
            f"hidden_act={hidden_act}"
        )

    # `MiTBackbone` needs a static, square input shape. It defaults to the
    # checkpoint's `image_size` and can be overridden with
    # `MiTBackbone.from_preset(..., image_shape=(size, size, 3))`.
    image_size = transformers_config.get("image_size", 224)
    num_channels = transformers_config.get("num_channels", 3)
    return {
        "image_shape": (image_size, image_size, num_channels),
        "num_layers": num_layers,
        "layerwise_depths": list(transformers_config["depths"]),
        "hidden_dims": list(transformers_config["hidden_sizes"]),
        "layerwise_num_heads": list(transformers_config["num_attention_heads"]),
        "layerwise_sr_ratios": list(transformers_config["sr_ratios"]),
        "layerwise_patch_sizes": list(transformers_config["patch_sizes"]),
        "layerwise_strides": list(transformers_config["strides"]),
        "max_drop_path_rate": transformers_config.get("drop_path_rate", 0.1),
    }


def convert_weights(backbone, loader, transformers_config):
    def port_layer_norm(keras_layer, hf_key):
        loader.port_weight(keras_layer.gamma, f"{hf_key}.weight")
        loader.port_weight(keras_layer.beta, f"{hf_key}.bias")

    def port_dense(keras_layer, hf_key):
        loader.port_weight(
            keras_layer.kernel,
            f"{hf_key}.weight",
            hook_fn=lambda x, _: np.transpose(x),
        )
        loader.port_weight(keras_layer.bias, f"{hf_key}.bias")

    def port_conv(keras_layer, hf_key):
        # PyTorch: (out, in, h, w) -> Keras: (h, w, in, out).
        loader.port_weight(
            keras_layer.kernel,
            f"{hf_key}.weight",
            hook_fn=lambda x, _: np.transpose(x, (2, 3, 1, 0)),
        )
        loader.port_weight(keras_layer.bias, f"{hf_key}.bias")

    def port_depthwise_conv(keras_layer, hf_key):
        # PyTorch: (channels, 1, h, w) -> Keras: (h, w, channels, 1).
        loader.port_weight(
            keras_layer.kernel,
            f"{hf_key}.weight",
            hook_fn=lambda x, _: np.transpose(x, (2, 3, 0, 1)),
        )
        loader.port_weight(keras_layer.bias, f"{hf_key}.bias")

    # The per-stage output layer norms are the only `LayerNormalization`
    # layers at the top level of the functional model, in stage order.
    stage_layer_norms = [
        layer
        for layer in backbone.layers
        if isinstance(layer, keras.layers.LayerNormalization)
    ]
    if len(stage_layer_norms) != backbone.num_layers:
        raise ValueError(
            f"Expected {backbone.num_layers} stage layer norms in "
            f"`MiTBackbone`, found {len(stage_layer_norms)}."
        )

    for i in range(backbone.num_layers):
        # Overlapping patch embedding.
        patch_embedding = backbone.get_layer(f"patch_and_embed_{i}")
        port_conv(patch_embedding.proj, f"encoder.patch_embeddings.{i}.proj")
        port_layer_norm(
            patch_embedding.norm, f"encoder.patch_embeddings.{i}.layer_norm"
        )

        # Transformer blocks.
        for j in range(backbone.layerwise_depths[i]):
            block = backbone.get_layer(f"hierarchical_encoder_{i}_{j}")
            prefix = f"encoder.block.{i}.{j}"
            port_layer_norm(block.norm1, f"{prefix}.layer_norm_1")
            port_dense(block.attn.q, f"{prefix}.attention.self.query")
            port_dense(block.attn.k, f"{prefix}.attention.self.key")
            port_dense(block.attn.v, f"{prefix}.attention.self.value")
            if block.attn.sr_ratio > 1:
                port_conv(block.attn.sr, f"{prefix}.attention.self.sr")
                port_layer_norm(
                    block.attn.norm, f"{prefix}.attention.self.layer_norm"
                )
            port_dense(block.attn.proj, f"{prefix}.attention.output.dense")
            port_layer_norm(block.norm2, f"{prefix}.layer_norm_2")
            port_dense(block.mlp.fc1, f"{prefix}.mlp.dense1")
            port_depthwise_conv(block.mlp.dwconv, f"{prefix}.mlp.dwconv.dwconv")
            port_dense(block.mlp.fc2, f"{prefix}.mlp.dense2")

        # Stage output layer norm.
        port_layer_norm(stage_layer_norms[i], f"encoder.layer_norm.{i}")


def convert_head(task, loader, transformers_config):
    # Only called for `SegformerForImageClassification` checkpoints, whose
    # `id2label` sets `num_classes`. The head is a linear layer on the
    # average-pooled output of the last stage, like `ImageClassifier`.
    loader.port_weight(
        task.output_dense.kernel,
        "classifier.weight",
        hook_fn=lambda x, _: np.transpose(x),
    )
    loader.port_weight(task.output_dense.bias, "classifier.bias")


def load_image_converter_config(preset, transformers_config):
    """Build `MiTImageConverter` arguments from `preprocessor_config.json`."""
    if not check_file_exists(preset, "preprocessor_config.json"):
        return None
    preprocessor_config = load_json(preset, "preprocessor_config.json")

    scale = None
    offset = None
    rescale_factor = 1.0
    if preprocessor_config.get("do_rescale", True):
        rescale_factor = preprocessor_config.get("rescale_factor", 1.0 / 255.0)
        scale = rescale_factor
    if preprocessor_config.get("do_normalize", True):
        mean = preprocessor_config.get("image_mean", [0.485, 0.456, 0.406])
        std = preprocessor_config.get("image_std", [0.229, 0.224, 0.225])
        scale = [rescale_factor / s for s in std]
        offset = [-m / s for m, s in zip(mean, std)]

    resample = preprocessor_config.get("resample", 2)
    interpolation = _RESAMPLE_TO_INTERPOLATION.get(resample, "bilinear")
    # The image size must match the static input shape of `MiTBackbone`, so
    # it follows the checkpoint's `image_size` rather than the processor's
    # `size`.
    image_size = transformers_config.get("image_size", 224)
    return {
        "image_size": (image_size, image_size),
        "scale": scale,
        "offset": offset,
        "interpolation": interpolation,
        "antialias": interpolation != "nearest",
        "crop_to_aspect_ratio": False,
    }
