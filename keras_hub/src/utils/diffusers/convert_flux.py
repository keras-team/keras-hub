"""Convert diffusers FLUX.1 checkpoints to KerasHub models.

The weights are read from the folders of a diffusers `FluxPipeline` repo,
such as `hf://black-forest-labs/FLUX.1-schnell`, through
`DiffusersPresetLoader`:

- `transformer/` (`FluxTransformer2DModel`): `FluxBackbone`.
- `text_encoder/` (`CLIPTextModel`): the CLIP-L text encoder, a
  `CLIPTextEncoder`.
- `text_encoder_2/` (`T5EncoderModel`): the T5-XXL text encoder, a
  `T5Encoder`.
- `vae/` (`AutoencoderKL`): the autoencoder, a `VAEBackbone`.
- `scheduler/` (`FlowMatchEulerDiscreteScheduler`): the time shift of the
  sampling schedule.
- `tokenizer/` (`CLIPTokenizer`) and `tokenizer_2/` (`T5TokenizerFast`):
  the `FluxTextToImagePreprocessor`.

The `load_components` hook loads the pipeline components that
`FluxBackbone` holds, and `convert_preprocessor` loads the preprocessor of
`FluxTextToImage`. The porting helpers here are shared with FLUX.2
(`convert_flux2.py`).
"""

import collections

import numpy as np

from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.t5.t5_preprocessor import T5Preprocessor
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.utils.keras_utils import gelu_approximate
from keras_hub.src.utils.preset_utils import SAFETENSOR_FILE
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

try:
    import safetensors
except ImportError:
    safetensors = None

backbone_cls = FluxBackbone
# The pipeline component classes `load_components` loads.
CLIP_TEXT_ENCODER = "CLIPTextModel"
T5_TEXT_ENCODER = "T5EncoderModel"
VAE = "AutoencoderKL"
SCHEDULER = "FlowMatchEulerDiscreteScheduler"
# The components `FluxTextToImagePreprocessor` is built from.
tokenizer_components = ("tokenizer", "tokenizer_2")


def checkpoint_keys(loader):
    """Return the names of all tensors in the checkpoint read by `loader`."""
    if loader.safetensor_config is not None:
        return set(loader.safetensor_config["weight_map"])
    path = get_file(loader.preset, loader.fname or SAFETENSOR_FILE)
    with safetensors.safe_open(path, framework="np") as file:
        return set(file.keys())


class CheckedLoader:
    """Reads tensors by exact name and checks that a conversion is complete.

    `SafetensorLoader` resolves a missing name to any name that ends with
    it, so a missing `transformer_blocks.0.attn.to_q.weight` would silently
    load `single_transformer_blocks.0.attn.to_q.weight`. This wrapper only
    reads names that exist verbatim, and `check_complete` fails unless every
    weight of the model was assigned exactly once and every checkpoint tensor
    was read, so a missing, renamed or extra tensor fails the conversion
    instead of leaving a randomly initialized weight behind.

    Args:
        loader: A `SafetensorLoader`.
    """

    def __init__(self, loader):
        self.loader = loader
        self.keys = checkpoint_keys(loader)
        self.read = set()
        self.assigned = collections.Counter()

    def get_tensor(self, key):
        if key not in self.keys:
            raise ValueError(f"The checkpoint has no tensor `{key}`.")
        self.read.add(key)
        return self.loader.get_tensor(key)

    def assign(self, variable, value):
        # Checkpoints are usually bfloat16; cast on the host.
        variable.assign(np.asarray(value).astype(variable.dtype))
        self.assigned[id(variable)] += 1

    def check_complete(self, model, ignore=(), exclude=()):
        """Fail unless the mapping was complete and one-to-one.

        Args:
            model: The Keras model the checkpoint was loaded into.
            ignore: Checkpoint tensor names that need not be read.
            exclude: Sub-models of `model` whose weights this checkpoint
                does not hold, e.g. the components a `Flux2Backbone` loads
                from other folders.
        """
        excluded = {id(w) for sub_model in exclude for w in sub_model.weights}
        weights = [w for w in model.weights if id(w) not in excluded]
        never = [w.path for w in weights if id(w) not in self.assigned]
        twice = [w.path for w in weights if self.assigned[id(w)] > 1]
        unused = sorted(self.keys - self.read - set(ignore))
        problems = []
        if never:
            problems.append(f"{len(never)} weights never assigned: {never[:8]}")
        if twice:
            problems.append(f"{len(twice)} weights assigned twice: {twice[:8]}")
        if unused:
            problems.append(
                f"{len(unused)} checkpoint tensors never read: {unused[:8]}"
            )
        if problems:
            raise ValueError(
                f"The checkpoint does not match `{type(model).__name__}`:\n"
                + "\n".join(f"  - {problem}" for problem in problems)
            )


def port_dense(loader, dense, key):
    """Port a PyTorch `nn.Linear` into a Keras `Dense`.

    PyTorch stores `[out_features, in_features]`; Keras wants
    `[in_features, out_features]`.
    """
    loader.assign(dense.kernel, loader.get_tensor(f"{key}.weight").T)
    if dense.bias is not None:
        loader.assign(dense.bias, loader.get_tensor(f"{key}.bias"))


def port_fused_dense(loader, dense, keys):
    """Port several `nn.Linear`s, stacked along the output, into one `Dense`.

    diffusers keeps `to_q`, `to_k` and `to_v` (and, for FLUX.1 single-stream
    blocks, `proj_mlp`) separate, where FLUX fuses them into one projection.
    """
    kernels = [loader.get_tensor(f"{key}.weight").T for key in keys]
    loader.assign(dense.kernel, np.concatenate(kernels, axis=-1))
    if dense.bias is not None:
        biases = [loader.get_tensor(f"{key}.bias") for key in keys]
        loader.assign(dense.bias, np.concatenate(biases, axis=-1))


def port_norm_out(loader, dense, key):
    """Port the projection of diffusers' `AdaLayerNormContinuous`.

    diffusers splits its output as `(scale, shift)`; the FLUX final layers
    split it as `(shift, scale)`, so the two halves are swapped.
    """

    def swap_halves(x):
        scale, shift = np.split(x, 2, axis=-1)
        return np.concatenate([shift, scale], axis=-1)

    kernel = loader.get_tensor(f"{key}.weight").T
    loader.assign(dense.kernel, swap_halves(kernel))
    if dense.bias is not None:
        loader.assign(dense.bias, swap_halves(loader.get_tensor(f"{key}.bias")))


def port_qk_norm(loader, qk_norm, query_key, key_key):
    """Port the RMSNorm scales applied to the queries and keys."""
    query_scale = loader.get_tensor(f"{query_key}.weight")
    loader.assign(qk_norm.query_norm.scale, query_scale)
    loader.assign(
        qk_norm.key_norm.scale, loader.get_tensor(f"{key_key}.weight")
    )


def port_mlp_embedder(loader, embedder, key):
    """Port a diffusers `TimestepEmbedding` or `PixArtAlphaTextProjection`."""
    port_dense(loader, embedder.input_layer, f"{key}.linear_1")
    port_dense(loader, embedder.output_layer, f"{key}.linear_2")


def port_layer_norm(loader, norm, key):
    """Port a PyTorch `nn.LayerNorm` or `nn.GroupNorm`."""
    loader.assign(norm.gamma, loader.get_tensor(f"{key}.weight"))
    loader.assign(norm.beta, loader.get_tensor(f"{key}.bias"))


def port_conv2d(loader, conv, key):
    """PyTorch `[out, in, kh, kw]` -> Keras `[kh, kw, in, out]`."""
    kernel = np.transpose(loader.get_tensor(f"{key}.weight"), (2, 3, 1, 0))
    loader.assign(conv.kernel, kernel)
    loader.assign(conv.bias, loader.get_tensor(f"{key}.bias"))


def port_linear_as_conv2d(loader, conv, key):
    """diffusers' VAE attention uses `nn.Linear`; KerasHub uses 1x1 convs."""
    loader.assign(conv.kernel, loader.get_tensor(f"{key}.weight").T[None, None])
    loader.assign(conv.bias, loader.get_tensor(f"{key}.bias"))


def _port_vae_resnet(loader, block, prefix):
    port_layer_norm(loader, block.norm1, f"{prefix}.norm1")
    port_conv2d(loader, block.conv1, f"{prefix}.conv1")
    port_layer_norm(loader, block.norm2, f"{prefix}.norm2")
    port_conv2d(loader, block.conv2, f"{prefix}.conv2")
    if block.has_residual_projection:
        port_conv2d(
            loader, block.residual_projection, f"{prefix}.conv_shortcut"
        )


def _port_vae_attention(loader, attention, prefix):
    port_layer_norm(loader, attention.group_norm, f"{prefix}.group_norm")
    port_linear_as_conv2d(loader, attention.query_conv2d, f"{prefix}.to_q")
    port_linear_as_conv2d(loader, attention.key_conv2d, f"{prefix}.to_k")
    port_linear_as_conv2d(loader, attention.value_conv2d, f"{prefix}.to_v")
    port_linear_as_conv2d(loader, attention.output_conv2d, f"{prefix}.to_out.0")


def port_vae_encoder(loader, encoder):
    """Port a diffusers VAE `Encoder` into a `VAEEncoder`."""
    port_conv2d(loader, encoder.input_projection, "encoder.conv_in")
    block_index = 0
    for i, _ in enumerate(encoder.stackwise_num_filters):
        for j in range(encoder.stackwise_num_blocks[i]):
            _port_vae_resnet(
                loader,
                encoder.blocks[block_index],
                f"encoder.down_blocks.{i}.resnets.{j}",
            )
            block_index += 1
        if i != len(encoder.stackwise_num_filters) - 1:
            # `downsamples` alternates `ZeroPadding2D` and `Conv2D`.
            port_conv2d(
                loader,
                encoder.downsamples[2 * i + 1],
                f"encoder.down_blocks.{i}.downsamplers.0.conv",
            )
    _port_vae_resnet(loader, encoder.mid_block_0, "encoder.mid_block.resnets.0")
    _port_vae_attention(
        loader, encoder.mid_attention, "encoder.mid_block.attentions.0"
    )
    _port_vae_resnet(loader, encoder.mid_block_1, "encoder.mid_block.resnets.1")
    port_layer_norm(loader, encoder.output_norm, "encoder.conv_norm_out")
    port_conv2d(loader, encoder.output_projection, "encoder.conv_out")


def port_vae_decoder(loader, decoder):
    """Port a diffusers VAE `Decoder` into a `VAEDecoder`.

    Unlike the LDM single-file layout used for Stable Diffusion 3, diffusers
    numbers decoder stages from the lowest resolution (`up_blocks.0`), which
    is also `VAEDecoder`'s order, and its mid-block attention uses linear
    projections.
    """
    port_conv2d(loader, decoder.input_projection, "decoder.conv_in")
    _port_vae_resnet(loader, decoder.mid_block_0, "decoder.mid_block.resnets.0")
    _port_vae_attention(
        loader, decoder.mid_attention, "decoder.mid_block.attentions.0"
    )
    _port_vae_resnet(loader, decoder.mid_block_1, "decoder.mid_block.resnets.1")
    block_index = 0
    for i, _ in enumerate(decoder.stackwise_num_filters):
        for j in range(decoder.stackwise_num_blocks[i]):
            _port_vae_resnet(
                loader,
                decoder.blocks[block_index],
                f"decoder.up_blocks.{i}.resnets.{j}",
            )
            block_index += 1
        if i != len(decoder.stackwise_num_filters) - 1:
            # `upsamples` alternates `UpSampling2D` and `Conv2D`.
            port_conv2d(
                loader,
                decoder.upsamples[2 * i + 1],
                f"decoder.up_blocks.{i}.upsamplers.0.conv",
            )
    port_layer_norm(loader, decoder.output_norm, "decoder.conv_norm_out")
    port_conv2d(loader, decoder.output_projection, "decoder.conv_out")


def convert_backbone_config(hf_config):
    """Convert a diffusers `FluxTransformer2DModel` config to kwargs.

    Structural keys are read directly, so a missing one fails here, with its
    name, instead of building a model of the wrong shape.
    """
    if hf_config["patch_size"] != 1:
        raise ValueError(
            "`FluxBackbone` takes latents already packed into 2x2 patches, "
            "so the transformer must have `patch_size=1`. Received: "
            f"patch_size={hf_config['patch_size']}"
        )
    input_channels = hf_config["in_channels"]
    num_heads = hf_config["num_attention_heads"]
    return {
        "input_channels": input_channels,
        "hidden_size": num_heads * hf_config["attention_head_dim"],
        # diffusers hardcodes the MLP ratio, the RoPE base frequency and
        # the attention biases of FLUX.1.
        "mlp_ratio": 4.0,
        "num_heads": num_heads,
        "depth": hf_config["num_layers"],
        "depth_single_blocks": hf_config["num_single_layers"],
        # Configs written before diffusers added this key, including
        # FLUX.1 [schnell]'s, use diffusers' default.
        "axes_dim": list(hf_config.get("axes_dims_rope", (16, 56, 56))),
        "theta": 10_000,
        "use_bias": True,
        "guidance_embed": hf_config["guidance_embeds"],
        # Sequence axes stay dynamic so a preset built from this config can
        # run at any resolution and prompt length.
        "latent_shape": (None, input_channels),
        "text_shape": (None, hf_config["joint_attention_dim"]),
        "image_ids_shape": (None, 3),
        "text_ids_shape": (None, 3),
        "y_shape": (hf_config["pooled_projection_dim"],),
    }


def _port_double_block(loader, block, prefix):
    port_dense(
        loader, block.image_mod.linear_projection, f"{prefix}.norm1.linear"
    )
    port_dense(
        loader,
        block.text_mod.linear_projection,
        f"{prefix}.norm1_context.linear",
    )
    attn = f"{prefix}.attn"
    port_fused_dense(
        loader,
        block.image_qkv,
        [f"{attn}.to_q", f"{attn}.to_k", f"{attn}.to_v"],
    )
    port_fused_dense(
        loader,
        block.text_qkv,
        [f"{attn}.add_q_proj", f"{attn}.add_k_proj", f"{attn}.add_v_proj"],
    )
    port_qk_norm(
        loader, block.image_attn_norm, f"{attn}.norm_q", f"{attn}.norm_k"
    )
    port_qk_norm(
        loader,
        block.text_attn_norm,
        f"{attn}.norm_added_q",
        f"{attn}.norm_added_k",
    )
    port_dense(loader, block.image_attn_proj, f"{attn}.to_out.0")
    port_dense(loader, block.text_attn_proj, f"{attn}.to_add_out")
    # Each MLP is `Dense -> GELU -> Dense`.
    port_dense(loader, block.image_mlp_input, f"{prefix}.ff.net.0.proj")
    port_dense(loader, block.image_mlp_output, f"{prefix}.ff.net.2")
    port_dense(loader, block.text_mlp_input, f"{prefix}.ff_context.net.0.proj")
    port_dense(loader, block.text_mlp_output, f"{prefix}.ff_context.net.2")


def _port_single_block(loader, block, prefix):
    port_dense(
        loader, block.modulation.linear_projection, f"{prefix}.norm.linear"
    )
    # `linear1` is `[q, k, v, mlp]`.
    attn = f"{prefix}.attn"
    port_fused_dense(
        loader,
        block.linear1,
        [f"{attn}.to_q", f"{attn}.to_k", f"{attn}.to_v", f"{prefix}.proj_mlp"],
    )
    port_qk_norm(loader, block.norm, f"{attn}.norm_q", f"{attn}.norm_k")
    port_dense(loader, block.linear2, f"{prefix}.proj_out")


def convert_weights(backbone, loader):
    """Port diffusers `FluxTransformer2DModel` weights into `backbone`.

    Fails unless every backbone weight is assigned exactly once and every
    checkpoint tensor is read.

    Args:
        backbone: A `FluxBackbone`.
        loader: A `SafetensorLoader` over the diffusers `transformer/`
            weights.
    """
    if not isinstance(backbone, FluxBackbone):
        raise ValueError(
            "The provided backbone must be an instance of FluxBackbone. "
            f"Received: {type(backbone)}"
        )
    loader = CheckedLoader(loader)
    port_dense(loader, backbone.image_input_embedder, "x_embedder")
    port_dense(loader, backbone.text_input_embedder, "context_embedder")
    embedders = "time_text_embed"
    port_mlp_embedder(
        loader,
        backbone.time_input_embedder,
        f"{embedders}.timestep_embedder",
    )
    port_mlp_embedder(
        loader, backbone.vector_embedder, f"{embedders}.text_embedder"
    )
    if backbone.guidance_embed:
        port_mlp_embedder(
            loader,
            backbone.guidance_input_embedder,
            f"{embedders}.guidance_embedder",
        )
    for i, block in enumerate(backbone.double_blocks):
        _port_double_block(loader, block, f"transformer_blocks.{i}")
    for i, block in enumerate(backbone.single_blocks):
        _port_single_block(loader, block, f"single_transformer_blocks.{i}")
    port_norm_out(
        loader, backbone.final_layer.adaLN_modulation, "norm_out.linear"
    )
    port_dense(loader, backbone.final_layer.linear, "proj_out")
    # The text encoders and the VAE load from their own folders.
    loader.check_complete(
        backbone,
        exclude=[
            model
            for model in (backbone.clip_l, backbone.t5, backbone.vae)
            if model is not None
        ],
    )


# === CLIP-L text encoder (`CLIPTextModel`) ===


def convert_clip_text_config(hf_config):
    """Convert a transformers `CLIPTextModel` config to `CLIPTextEncoder`
    kwargs.

    Structural keys are read directly, so a missing one fails here, with its
    name.
    """
    activation = hf_config["hidden_act"]
    if activation not in ("quick_gelu", "gelu"):
        raise ValueError(
            "`CLIPTextEncoder` only supports `hidden_act` `'quick_gelu'` or "
            f"`'gelu'`. Received: hidden_act={activation!r}"
        )
    return {
        "vocabulary_size": hf_config["vocab_size"],
        "embedding_dim": hf_config["hidden_size"],
        "hidden_dim": hf_config["hidden_size"],
        "num_layers": hf_config["num_hidden_layers"],
        "num_heads": hf_config["num_attention_heads"],
        "intermediate_dim": hf_config["intermediate_size"],
        "intermediate_activation": activation,
        "max_sequence_length": hf_config["max_position_embeddings"],
    }


def _port_attention(loader, attention, key):
    """Port PyTorch `q_proj`/`k_proj`/`v_proj`/`out_proj` into a Keras
    `MultiHeadAttention`, whose kernels split the heads out."""
    for dense, name in (
        (attention.query_dense, "q_proj"),
        (attention.key_dense, "k_proj"),
        (attention.value_dense, "v_proj"),
    ):
        kernel = loader.get_tensor(f"{key}.{name}.weight").T
        loader.assign(dense.kernel, kernel.reshape(dense.kernel.shape))
        bias = loader.get_tensor(f"{key}.{name}.bias")
        loader.assign(dense.bias, bias.reshape(dense.bias.shape))
    output = attention.output_dense
    kernel = loader.get_tensor(f"{key}.out_proj.weight").T
    loader.assign(output.kernel, kernel.reshape(output.kernel.shape))
    loader.assign(output.bias, loader.get_tensor(f"{key}.out_proj.bias"))


def convert_clip_text_weights(clip_l, loader):
    """Port transformers `CLIPTextModel` weights into a `CLIPTextEncoder`.

    Fails unless every weight is assigned exactly once and every checkpoint
    tensor is read.

    Args:
        clip_l: A `CLIPTextEncoder`.
        loader: A `SafetensorLoader` over the `text_encoder/` weights.
    """
    loader = CheckedLoader(loader)
    # transformers v4 checkpoints, such as FLUX.1's, nest the weights under
    # `text_model.`; transformers v5 saves them without the prefix.
    prefix = (
        "text_model."
        if "text_model.embeddings.token_embedding.weight" in loader.keys
        else ""
    )
    embedding = clip_l.embedding
    loader.assign(
        embedding.token_embedding.embeddings,
        loader.get_tensor(f"{prefix}embeddings.token_embedding.weight"),
    )
    loader.assign(
        embedding.position_embedding.position_embeddings,
        loader.get_tensor(f"{prefix}embeddings.position_embedding.weight"),
    )
    for i, layer in enumerate(clip_l.encoder_layers):
        key = f"{prefix}encoder.layers.{i}"
        port_layer_norm(loader, layer.layer_norm_1, f"{key}.layer_norm1")
        _port_attention(loader, layer.attention, f"{key}.self_attn")
        port_layer_norm(loader, layer.layer_norm_2, f"{key}.layer_norm2")
        port_dense(loader, layer.dense_1, f"{key}.mlp.fc1")
        port_dense(loader, layer.dense_2, f"{key}.mlp.fc2")
    port_layer_norm(loader, clip_l.layer_norm, f"{prefix}final_layer_norm")
    # `position_ids` is a buffer that older checkpoints saved.
    loader.check_complete(clip_l, ignore=[f"{prefix}embeddings.position_ids"])


# === T5-XXL text encoder (`T5EncoderModel`) ===

# Hugging Face activation names -> Keras activations.
T5_ACTIVATIONS = {
    "relu": "relu",
    "gelu": "gelu",
    "gelu_new": gelu_approximate,
    "gelu_pytorch_tanh": gelu_approximate,
}


def convert_t5_config(hf_config):
    """Convert a transformers `T5EncoderModel` config to `T5Encoder` kwargs.

    Structural keys are read directly, so a missing one fails here, with its
    name.
    """
    # As `T5Config.__init__` derives them from `feed_forward_proj`.
    feed_forward_proj = hf_config["feed_forward_proj"]
    act_info = feed_forward_proj.split("-")
    is_gated = act_info[0] == "gated"
    activation = act_info[-1]
    if feed_forward_proj == "gated-gelu":
        activation = "gelu_new"
    if activation not in T5_ACTIVATIONS:
        raise ValueError(
            "`T5Encoder` does not support "
            f"`feed_forward_proj={feed_forward_proj!r}`."
        )
    # `T5MultiHeadAttention` hardcodes T5's relative position buckets.
    for key, supported in (
        ("relative_attention_num_buckets", 32),
        ("relative_attention_max_distance", 128),
    ):
        if hf_config.get(key, supported) != supported:
            raise ValueError(
                f"`T5Encoder` only supports `{key}={supported}`. Received: "
                f"{key}={hf_config[key]}"
            )
    return {
        "vocabulary_size": hf_config["vocab_size"],
        "num_layers": hf_config["num_layers"],
        "num_heads": hf_config["num_heads"],
        "hidden_dim": hf_config["d_model"],
        "intermediate_dim": hf_config["d_ff"],
        "key_value_dim": hf_config["d_kv"],
        # Inference only.
        "dropout": 0.0,
        "activation": T5_ACTIVATIONS[activation],
        "use_gated_activation": is_gated,
        "layer_norm_epsilon": hf_config["layer_norm_epsilon"],
        # An encoder never projects back to the vocabulary, so a separate
        # reverse embedding would be an unused, vocabulary-sized weight.
        "tie_embedding_weights": True,
    }


def convert_t5_weights(t5, loader):
    """Port transformers `T5EncoderModel` weights into a `T5Encoder`.

    Fails unless every weight is assigned exactly once and every checkpoint
    tensor is read.

    Args:
        t5: A `T5Encoder`.
        loader: A `SafetensorLoader` over the `text_encoder_2/` weights.
    """
    loader = CheckedLoader(loader)
    # `shared` and `encoder.embed_tokens` are tied: checkpoints hold one or
    # both.
    embedding_keys = [
        key
        for key in ("shared.weight", "encoder.embed_tokens.weight")
        if key in loader.keys
    ]
    if not embedding_keys:
        raise ValueError("The checkpoint has no tensor `shared.weight`.")
    loader.assign(
        t5.token_embedding.embeddings, loader.get_tensor(embedding_keys[0])
    )
    for i, layer in enumerate(t5.encoder_transformer_layers):
        key = f"encoder.block.{i}.layer"
        attention = layer.self_attention
        port_dense(
            loader, attention.query_projector, f"{key}.0.SelfAttention.q"
        )
        port_dense(loader, attention.key_projector, f"{key}.0.SelfAttention.k")
        port_dense(
            loader, attention.value_projector, f"{key}.0.SelfAttention.v"
        )
        port_dense(
            loader, attention.output_projector, f"{key}.0.SelfAttention.o"
        )
        if attention.use_relative_attention_bias:
            loader.assign(
                attention.relative_attention_bias,
                loader.get_tensor(
                    f"{key}.0.SelfAttention.relative_attention_bias.weight"
                ),
            )
        loader.assign(
            layer.self_attention_layer_norm.weight,
            loader.get_tensor(f"{key}.0.layer_norm.weight"),
        )
        feed_forward = f"{key}.1.DenseReluDense"
        if layer.use_gated_activation:
            # `wi_0` is activated and `wi_1` is the linear gate.
            port_dense(loader, layer.input_projector, f"{feed_forward}.wi_0")
            port_dense(loader, layer.gate_projector, f"{feed_forward}.wi_1")
        else:
            port_dense(loader, layer.input_projector, f"{feed_forward}.wi")
        port_dense(loader, layer.output_projector, f"{feed_forward}.wo")
        loader.assign(
            layer.layer_norm.weight,
            loader.get_tensor(f"{key}.1.layer_norm.weight"),
        )
    loader.assign(
        t5.encoder_layer_norm.weight,
        loader.get_tensor("encoder.final_layer_norm.weight"),
    )
    loader.check_complete(t5, ignore=embedding_keys[1:])


# === VAE (`AutoencoderKL`) ===


def convert_vae_config(hf_vae_config):
    """Convert a diffusers `AutoencoderKL` config to `VAEBackbone` kwargs.

    Structural keys are read directly, so a missing one fails here, with its
    name.
    """
    # Configs written before diffusers added the `use_*` and
    # `mid_block_add_attention` keys use diffusers' default, `True`.
    supported = {
        "norm_num_groups": (32, None),
        "act_fn": ("silu", None),
        "mid_block_add_attention": (True, True),
        "use_quant_conv": (False, True),
        "use_post_quant_conv": (False, True),
        "latents_mean": (None, None),
        "latents_std": (None, None),
    }
    for key, (expected, default) in supported.items():
        value = hf_vae_config.get(key, default)
        if value != expected:
            raise ValueError(
                f"`VAEBackbone` only supports `{key}={expected!r}`, as in "
                f"FLUX.1. Received: {key}={value!r}"
            )
    for key, expected in (
        ("down_block_types", "DownEncoderBlock2D"),
        ("up_block_types", "UpDecoderBlock2D"),
    ):
        if any(block != expected for block in hf_vae_config[key]):
            raise ValueError(
                f"`VAEBackbone` only supports `{expected}` blocks. "
                f"Received: {key}={hf_vae_config[key]}"
            )
    filters = list(hf_vae_config["block_out_channels"])
    layers_per_block = hf_vae_config["layers_per_block"]
    return {
        "encoder_num_filters": filters,
        "encoder_num_blocks": [layers_per_block] * len(filters),
        # diffusers lists decoder stages from the highest resolution;
        # `VAEDecoder` starts from the lowest.
        "decoder_num_filters": filters[::-1],
        # diffusers' decoder stages have one more ResNet block.
        "decoder_num_blocks": [layers_per_block + 1] * len(filters),
        # The posterior mean, deterministic.
        "sampler_method": "mode",
        "input_channels": hf_vae_config["in_channels"],
        "sample_channels": 2 * hf_vae_config["latent_channels"],
        "output_channels": hf_vae_config["out_channels"],
        "scale": hf_vae_config["scaling_factor"],
        "shift": hf_vae_config.get("shift_factor") or 0.0,
        "data_format": "channels_last",
    }


def convert_vae_weights(vae, loader):
    """Port diffusers `AutoencoderKL` weights into a `VAEBackbone`.

    Fails unless every VAE weight is assigned exactly once and every
    checkpoint tensor is read.

    Args:
        vae: A `VAEBackbone`.
        loader: A `SafetensorLoader` over the diffusers `vae/` weights.
    """
    loader = CheckedLoader(loader)
    port_vae_encoder(loader, vae.encoder)
    port_vae_decoder(loader, vae.decoder)
    loader.check_complete(vae)


# === Scheduler (`FlowMatchEulerDiscreteScheduler`) ===

# The `FluxFlowMatchScheduler` defaults, which `FluxBackbone` does not
# store.
SCHEDULER_DEFAULTS = {
    "num_train_timesteps": 1000,
    "base_shift": 0.5,
    "max_shift": 1.15,
    "base_image_seq_len": 256,
    "max_image_seq_len": 4096,
}


def convert_scheduler_config(hf_scheduler_config):
    """Convert a `FlowMatchEulerDiscreteScheduler` config to `FluxBackbone`
    kwargs."""
    for key, expected in SCHEDULER_DEFAULTS.items():
        value = hf_scheduler_config.get(key, expected)
        if value != expected:
            raise ValueError(
                f"`FluxTextToImage` only supports `{key}={expected}` in the "
                f"scheduler config. Received: {key}={value}"
            )
    for key in (
        "use_karras_sigmas",
        "use_exponential_sigmas",
        "use_beta_sigmas",
        "invert_sigmas",
        "stochastic_sampling",
    ):
        if hf_scheduler_config.get(key):
            raise ValueError(
                f"`FluxTextToImage` does not support `{key}=True` in the "
                "scheduler config."
            )
    if hf_scheduler_config.get("shift_terminal") is not None:
        raise ValueError(
            "`FluxTextToImage` does not support `shift_terminal` in the "
            "scheduler config."
        )
    time_shift_type = hf_scheduler_config.get("time_shift_type", "exponential")
    if time_shift_type != "exponential":
        raise ValueError(
            "`FluxTextToImage` only supports `time_shift_type='exponential'`. "
            f"Received: time_shift_type={time_shift_type!r}"
        )
    return {
        "shift": hf_scheduler_config.get("shift", 1.0),
        "use_dynamic_shifting": hf_scheduler_config.get(
            "use_dynamic_shifting", False
        ),
    }


# === Pipeline (`FluxPipeline`) ===


def _load_clip_l(loader, load_weights, dtype):
    """Build the CLIP-L text encoder from the `text_encoder/` folder."""
    hf_config = loader.load_component_config("text_encoder", CLIP_TEXT_ENCODER)
    clip_l = CLIPTextEncoder(
        **convert_clip_text_config(hf_config), dtype=dtype, name="clip_l"
    )
    if load_weights:
        loader.load_component_weights(
            "text_encoder", clip_l, convert_clip_text_weights
        )
    return clip_l


def _load_t5(loader, load_weights, dtype):
    """Build the T5-XXL text encoder from the `text_encoder_2/` folder."""
    hf_config = loader.load_component_config("text_encoder_2", T5_TEXT_ENCODER)
    t5 = T5Encoder(**convert_t5_config(hf_config), dtype=dtype, name="t5")
    if load_weights:
        loader.load_component_weights("text_encoder_2", t5, convert_t5_weights)
    return t5


def _load_vae(loader, load_weights, dtype):
    """Build the VAE from the `vae/` folder."""
    hf_config = loader.load_component_config("vae", VAE)
    vae = VAEBackbone(**convert_vae_config(hf_config), dtype=dtype, name="vae")
    if load_weights:
        loader.load_component_weights("vae", vae, convert_vae_weights)
    return vae


def load_components(loader, load_weights, **kwargs):
    """Load the `FluxBackbone` kwargs that do not come from the transformer.

    Called by `DiffusersPresetLoader.load_backbone`. The text encoders, the
    VAE and the scheduler config are read from their folders of the
    diffusers repo when its `model_index.json` lists them, unless they are
    passed to `from_preset()`. A repo without them gives a transformer-only
    backbone.

    Args:
        loader: The `DiffusersPresetLoader` of the repo.
        load_weights: Whether to load the weights of the components.
        **kwargs: The kwargs passed to `from_preset()`.
    """
    dtype = kwargs.get("dtype")
    components = {}
    if loader.has_component("scheduler"):
        hf_config = loader.load_component_config(
            "scheduler", SCHEDULER, config_file="scheduler_config.json"
        )
        components.update(convert_scheduler_config(hf_config))
    for name, folder, load in (
        ("clip_l", "text_encoder", _load_clip_l),
        ("t5", "text_encoder_2", _load_t5),
        ("vae", "vae", _load_vae),
    ):
        if name not in kwargs and loader.has_component(folder):
            components[name] = load(loader, load_weights, dtype)
    return components


def convert_preprocessor(cls, loader, **kwargs):
    """Build a `FluxTextToImagePreprocessor` from the tokenizer folders.

    Called by `DiffusersPresetLoader.load_preprocessor`. The CLIP tokenizer
    is read from `tokenizer/vocab.json` and `tokenizer/merges.txt`, and the
    T5 tokenizer from `tokenizer_2/spiece.model`. The T5 sequence length
    defaults to `512` for guidance-distilled transformers (FLUX.1 [dev]) and
    `256` otherwise (FLUX.1 [schnell]), as recommended for each model, and
    can be set with `sequence_length`.

    Args:
        cls: The preprocessor class, `FluxTextToImagePreprocessor`.
        loader: The `DiffusersPresetLoader` of the repo.
        **kwargs: The kwargs passed to the preprocessor's `from_preset()`.
    """
    preset = loader.preset
    for name in tokenizer_components:
        if not loader.has_component(name):
            raise ValueError(
                f"Loading a `{cls.__name__}` needs the `{name}` of the "
                f"diffusers pipeline `{loader.pipeline_class}`, but its "
                f"`model_index.json` has no `{name}` component."
            )
    clip_l_preprocessor = CLIPPreprocessor(
        _load_clip_tokenizer(preset),
        sequence_length=_clip_sequence_length(preset),
        name="clip_l_preprocessor",
    )
    proto = "tokenizer_2/spiece.model"
    if not check_file_exists(preset, proto):
        raise ValueError(
            "KerasHub builds the T5 tokenizer from its SentencePiece model, "
            f"but preset `{preset}` has no `{proto}`."
        )
    t5_tokenizer = T5Tokenizer(proto=get_file(preset, proto))
    default_length = (
        512 if loader.transformer_config.get("guidance_embeds") else 256
    )
    t5_preprocessor = T5Preprocessor(
        t5_tokenizer,
        sequence_length=kwargs.pop("sequence_length", default_length),
        name="t5_preprocessor",
    )
    return cls(
        clip_l_preprocessor=clip_l_preprocessor,
        t5_preprocessor=t5_preprocessor,
        **kwargs,
    )


def _load_clip_tokenizer(preset):
    vocabulary = load_json(preset, "tokenizer/vocab.json")
    with open(get_file(preset, "tokenizer/merges.txt"), encoding="utf-8") as f:
        # `CLIPTokenizer` skips the `#version` header.
        merges = [line.rstrip("\n") for line in f if line.strip()]
    pad_with_end_token = True
    if check_file_exists(preset, "tokenizer/tokenizer_config.json"):
        tokenizer_config = load_json(preset, "tokenizer/tokenizer_config.json")
        pad_token = tokenizer_config.get("pad_token", "<|endoftext|>")
        if isinstance(pad_token, dict):
            pad_token = pad_token.get("content")
        # `CLIPTokenizer` pads with the end token or with id `0`.
        pad_with_end_token = pad_token == "<|endoftext|>"
    return CLIPTokenizer(
        vocabulary=vocabulary,
        merges=merges,
        pad_with_end_token=pad_with_end_token,
        name="clip_l_tokenizer",
    )


def _clip_sequence_length(preset):
    if check_file_exists(preset, "text_encoder/config.json"):
        hf_config = load_json(preset, "text_encoder/config.json")
        return hf_config.get("max_position_embeddings", 77)
    return 77
