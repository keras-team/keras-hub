import numpy as np

from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = Qwen3OmniBackbone


def _transpose_and_reshape(x, shape):
    """Transpose a 2-D HF weight then reshape to the target Keras shape."""
    return np.reshape(np.transpose(x), shape)


def _transpose_2d(x, _):
    """Swap the two axes of a ``(out, in)`` HF dense kernel."""
    return np.transpose(x, (1, 0))


def _conv2d_transpose(x, _):
    """HF Conv2D ``(out, in, H, W)`` -> Keras ``(H, W, in, out)``."""
    return np.transpose(x, (2, 3, 1, 0))


def _conv3d_transpose(x, _):
    """HF Conv3D ``(out, in, D, H, W)`` -> Keras ``(D, H, W, in, out)``."""
    return np.transpose(x, (2, 3, 4, 1, 0))


def _compute_scale_offset(image_mean, image_std, rescale_factor=1.0 / 255):
    """Compute KerasHub scale/offset from HF image_mean and image_std.

    KerasHub applies:  output = input * scale + offset
    HF applies:
        1. Rescale: x = x * rescale_factor   (default 1/255)
        2. Normalize: x = (x - mean) / std
    Combined: scale = rescale_factor / std,  offset = -mean / std
    """
    scale = [rescale_factor / s for s in image_std]
    offset = [-m / s for m, s in zip(image_mean, image_std)]
    return scale, offset


def convert_backbone_config(transformers_config, cls=None, **kwargs):
    """Convert HuggingFace Qwen3-Omni config to KerasHub config."""
    dtype = kwargs.pop("dtype", None)
    thinker_config = transformers_config["thinker_config"]
    text_config = thinker_config["text_config"]
    # transformers 4.x stores `rope_scaling`, 5.x stores `rope_parameters`.
    rope_params = (
        text_config.get("rope_parameters") or text_config["rope_scaling"]
    )
    rope_theta = rope_params.get("rope_theta") or text_config["rope_theta"]
    mrope_section = rope_params["mrope_section"]
    backbone_config = {
        "dtype": dtype,
        "vocabulary_size": text_config["vocab_size"],
        "hidden_dim": text_config["hidden_size"],
        "head_dim": text_config["head_dim"],
        "num_layers": text_config["num_hidden_layers"],
        "num_query_heads": text_config["num_attention_heads"],
        "num_key_value_heads": text_config["num_key_value_heads"],
        "intermediate_dim": text_config["intermediate_size"],
        "moe_intermediate_dim": text_config["moe_intermediate_size"],
        "num_experts": text_config["num_experts"],
        "top_k": text_config["num_experts_per_tok"],
        "norm_top_k_prob": text_config["norm_topk_prob"],
        "decoder_sparse_step": text_config["decoder_sparse_step"],
        "layer_norm_epsilon": text_config["rms_norm_eps"],
        "rope_max_wavelength": rope_theta,
        "mrope_section": tuple(mrope_section),
        "router_aux_loss_coefficient": text_config["router_aux_loss_coef"],
        "mlp_only_layers": text_config["mlp_only_layers"],
        "tie_word_embeddings": text_config["tie_word_embeddings"],
        "dropout": text_config["attention_dropout"],
    }

    audio_config = thinker_config.get("audio_config")
    if audio_config:
        from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
            Qwen3ASRAudioEncoder,
        )
        from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
            Qwen3ASRMultiModalProjector,
        )
        from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
            _cnn_output_length,
        )

        post_cnn_len = _cnn_output_length(audio_config["n_window"] * 2)
        backbone_config["audio_encoder"] = Qwen3ASRAudioEncoder(
            num_mel_bins=audio_config["num_mel_bins"],
            num_layers=audio_config["encoder_layers"],
            num_attention_heads=audio_config["encoder_attention_heads"],
            intermediate_dim=audio_config["encoder_ffn_dim"],
            d_model=audio_config["d_model"],
            downsample_hidden_size=audio_config["downsample_hidden_size"],
            n_window=audio_config["n_window"],
            n_window_infer=audio_config["n_window_infer"],
            dropout=audio_config["dropout"],
            max_position_embeddings=post_cnn_len,
            pad_to_longest_chunk=True,
            dtype=dtype,
        )
        backbone_config["audio_projector"] = Qwen3ASRMultiModalProjector(
            d_model=audio_config["d_model"],
            output_dim=audio_config["output_dim"],
            activation=audio_config["activation_function"],
            dtype=dtype,
        )

    vision_config = thinker_config.get("vision_config")
    if vision_config:
        from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
            Qwen3VLVisionEncoder,
        )

        if "num_position_embeddings" in vision_config:
            num_position_embeddings = vision_config["num_position_embeddings"]
        else:
            # The released configs omit `num_position_embeddings`; it is
            # the square of the image size in patches.
            num_position_embeddings = (
                vision_config["image_size"] // vision_config["patch_size"]
            ) ** 2
        backbone_config["vision_encoder"] = Qwen3VLVisionEncoder(
            depth=vision_config["depth"],
            hidden_size=vision_config["hidden_size"],
            num_heads=vision_config["num_heads"],
            intermediate_size=vision_config["intermediate_size"],
            out_hidden_size=vision_config["out_hidden_size"],
            deepstack_visual_indexes=vision_config["deepstack_visual_indexes"],
            patch_size=vision_config["patch_size"],
            temporal_patch_size=vision_config["temporal_patch_size"],
            in_channels=vision_config["in_channels"],
            spatial_merge_size=vision_config["spatial_merge_size"],
            num_position_embeddings=num_position_embeddings,
            dtype=dtype,
        )

    return backbone_config


def convert_weights(backbone, loader, transformers_config):
    """Port HF Thinker weights into ``backbone`` in place.

    Records every HF key that is consumed and asserts full Thinker
    coverage against the loader's safetensors index at the end (see
    ``_audit_weights``). Talker / MTP / code2wav keys are skipped.
    """
    ported_hf_keys = set()

    def _port(keras_variable, hf_weight_key, hook_fn=None):
        """Port a single weight and record the HF key for auditing."""
        loader.port_weight(keras_variable, hf_weight_key, hook_fn=hook_fn)
        ported_hf_keys.add(hf_weight_key)

    # === Audio Encoder Weights ===
    if backbone.audio_encoder is not None:
        audio_enc = backbone.audio_encoder
        if not audio_enc.built:
            audio_enc.build()

        _port(
            keras_variable=audio_enc.conv2d1.kernel,
            hf_weight_key="audio_tower.conv2d1.weight",
            hook_fn=_conv2d_transpose,
        )
        _port(
            keras_variable=audio_enc.conv2d1.bias,
            hf_weight_key="audio_tower.conv2d1.bias",
        )
        _port(
            keras_variable=audio_enc.conv2d2.kernel,
            hf_weight_key="audio_tower.conv2d2.weight",
            hook_fn=_conv2d_transpose,
        )
        _port(
            keras_variable=audio_enc.conv2d2.bias,
            hf_weight_key="audio_tower.conv2d2.bias",
        )
        _port(
            keras_variable=audio_enc.conv2d3.kernel,
            hf_weight_key="audio_tower.conv2d3.weight",
            hook_fn=_conv2d_transpose,
        )
        _port(
            keras_variable=audio_enc.conv2d3.bias,
            hf_weight_key="audio_tower.conv2d3.bias",
        )

        _port(
            keras_variable=audio_enc.conv_out.kernel,
            hf_weight_key="audio_tower.conv_out.weight",
            hook_fn=_transpose_2d,
        )

        # Transformer encoder layers. The attention projections are plain
        # dense layers here, so the kernels only need a transpose.
        for i, layer in enumerate(audio_enc.transformer_layers):
            # Self-attention layer norm
            _port(
                keras_variable=layer._self_attention_layer_norm.gamma,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn_layer_norm.weight",
            )
            _port(
                keras_variable=layer._self_attention_layer_norm.beta,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn_layer_norm.bias",
            )

            # Attention QKV projections
            _port(
                keras_variable=layer.q_proj.kernel,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.q_proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=layer.q_proj.bias,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.q_proj.bias",
            )
            _port(
                keras_variable=layer.k_proj.kernel,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.k_proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=layer.k_proj.bias,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.k_proj.bias",
            )
            _port(
                keras_variable=layer.v_proj.kernel,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.v_proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=layer.v_proj.bias,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.v_proj.bias",
            )
            _port(
                keras_variable=layer.out_proj.kernel,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.out_proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=layer.out_proj.bias,
                hf_weight_key=f"audio_tower.layers.{i}.self_attn.out_proj.bias",
            )

            # Feed-forward
            _port(
                keras_variable=layer._feedforward_layer_norm.gamma,
                hf_weight_key=f"audio_tower.layers.{i}.final_layer_norm.weight",
            )
            _port(
                keras_variable=layer._feedforward_layer_norm.beta,
                hf_weight_key=f"audio_tower.layers.{i}.final_layer_norm.bias",
            )
            _port(
                keras_variable=layer._feedforward_intermediate_dense.kernel,
                hf_weight_key=f"audio_tower.layers.{i}.fc1.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=layer._feedforward_intermediate_dense.bias,
                hf_weight_key=f"audio_tower.layers.{i}.fc1.bias",
            )
            _port(
                keras_variable=layer._feedforward_output_dense.kernel,
                hf_weight_key=f"audio_tower.layers.{i}.fc2.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=layer._feedforward_output_dense.bias,
                hf_weight_key=f"audio_tower.layers.{i}.fc2.bias",
            )

        # Post-encoder layer norm
        _port(
            keras_variable=audio_enc.ln_post.gamma,
            hf_weight_key="audio_tower.ln_post.weight",
        )
        _port(
            keras_variable=audio_enc.ln_post.beta,
            hf_weight_key="audio_tower.ln_post.bias",
        )

    # === Audio Projector Weights ===
    # HF Qwen3-Omni stores the projection inside the audio tower as
    # `proj1`/`proj2`; Qwen3-ASR stores it as the multi-modal projector's
    # `linear_1`/`linear_2`.
    if backbone.audio_projector is not None:
        projector = backbone.audio_projector
        if not projector.built:
            projector.build((None, None, projector.d_model))

        _port(
            keras_variable=projector.linear_1.kernel,
            hf_weight_key="audio_tower.proj1.weight",
            hook_fn=_transpose_2d,
        )
        _port(
            keras_variable=projector.linear_1.bias,
            hf_weight_key="audio_tower.proj1.bias",
        )
        _port(
            keras_variable=projector.linear_2.kernel,
            hf_weight_key="audio_tower.proj2.weight",
            hook_fn=_transpose_2d,
        )
        _port(
            keras_variable=projector.linear_2.bias,
            hf_weight_key="audio_tower.proj2.bias",
        )

    # === Vision Encoder Weights ===
    if backbone.vision_encoder is not None:
        vision_enc = backbone.vision_encoder
        if not vision_enc.built:
            vision_enc.build()

        _port(
            keras_variable=vision_enc.patch_embed.proj.kernel,
            hf_weight_key="visual.patch_embed.proj.weight",
            hook_fn=_conv3d_transpose,
        )
        _port(
            keras_variable=vision_enc.patch_embed.proj.bias,
            hf_weight_key="visual.patch_embed.proj.bias",
        )

        # Position embeddings
        _port(
            keras_variable=vision_enc.pos_embed.embeddings,
            hf_weight_key="visual.pos_embed.weight",
        )

        # Vision transformer blocks
        for i, block in enumerate(vision_enc.blocks):
            # Layer norms
            _port(
                keras_variable=block.norm1.gamma,
                hf_weight_key=f"visual.blocks.{i}.norm1.weight",
            )
            _port(
                keras_variable=block.norm1.beta,
                hf_weight_key=f"visual.blocks.{i}.norm1.bias",
            )
            _port(
                keras_variable=block.norm2.gamma,
                hf_weight_key=f"visual.blocks.{i}.norm2.weight",
            )
            _port(
                keras_variable=block.norm2.beta,
                hf_weight_key=f"visual.blocks.{i}.norm2.bias",
            )

            # Attention QKV
            _port(
                keras_variable=block.attn.qkv.kernel,
                hf_weight_key=f"visual.blocks.{i}.attn.qkv.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=block.attn.qkv.bias,
                hf_weight_key=f"visual.blocks.{i}.attn.qkv.bias",
            )
            _port(
                keras_variable=block.attn.proj.kernel,
                hf_weight_key=f"visual.blocks.{i}.attn.proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=block.attn.proj.bias,
                hf_weight_key=f"visual.blocks.{i}.attn.proj.bias",
            )
            _port(
                keras_variable=block.mlp.fc1.kernel,
                hf_weight_key=f"visual.blocks.{i}.mlp.linear_fc1.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=block.mlp.fc1.bias,
                hf_weight_key=f"visual.blocks.{i}.mlp.linear_fc1.bias",
            )
            _port(
                keras_variable=block.mlp.fc2.kernel,
                hf_weight_key=f"visual.blocks.{i}.mlp.linear_fc2.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=block.mlp.fc2.bias,
                hf_weight_key=f"visual.blocks.{i}.mlp.linear_fc2.bias",
            )

        # Patch mergers. HF Qwen3-Omni keeps the Qwen2.5-VL merger names
        # (`ln_q` + `mlp.{0,2}`) where Qwen3-VL uses `norm` +
        # `linear_fc{1,2}`, and stores the deepstack mergers under
        # `merger_list` instead of `deepstack_merger_list`.
        def _port_merger(merger, hf_prefix):
            _port(
                keras_variable=merger.norm.gamma,
                hf_weight_key=f"{hf_prefix}.ln_q.weight",
            )
            _port(
                keras_variable=merger.norm.beta,
                hf_weight_key=f"{hf_prefix}.ln_q.bias",
            )
            _port(
                keras_variable=merger.linear_fc1.kernel,
                hf_weight_key=f"{hf_prefix}.mlp.0.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=merger.linear_fc1.bias,
                hf_weight_key=f"{hf_prefix}.mlp.0.bias",
            )
            _port(
                keras_variable=merger.linear_fc2.kernel,
                hf_weight_key=f"{hf_prefix}.mlp.2.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=merger.linear_fc2.bias,
                hf_weight_key=f"{hf_prefix}.mlp.2.bias",
            )

        _port_merger(vision_enc.merger, "visual.merger")
        for j, merger in enumerate(vision_enc.deepstack_merger_list):
            _port_merger(merger, f"visual.merger_list.{j}")

    # === Text Transformer Weights ===
    _port(
        keras_variable=backbone.get_layer("token_embedding").embeddings,
        hf_weight_key="model.embed_tokens.weight",
    )
    if not backbone.tie_word_embeddings:
        _port(
            keras_variable=backbone.get_layer(
                "token_embedding"
            ).reverse_embeddings,
            hf_weight_key="lm_head.weight",
            hook_fn=_transpose_2d,
        )

    for i in range(backbone.num_layers):
        decoder_layer = backbone.get_layer(f"transformer_layer_{i}")

        # Input layernorm
        _port(
            keras_variable=decoder_layer.pre_attention_norm.scale,
            hf_weight_key=f"model.layers.{i}.input_layernorm.weight",
        )

        # Attention layers

        ## Query
        _port(
            keras_variable=decoder_layer.attention._query_dense.kernel,
            hf_weight_key=f"model.layers.{i}.self_attn.q_proj.weight",
            hook_fn=_transpose_and_reshape,
        )
        _port(
            keras_variable=decoder_layer.attention._query_norm.scale,
            hf_weight_key=f"model.layers.{i}.self_attn.q_norm.weight",
        )
        ## Key
        _port(
            keras_variable=decoder_layer.attention._key_dense.kernel,
            hf_weight_key=f"model.layers.{i}.self_attn.k_proj.weight",
            hook_fn=_transpose_and_reshape,
        )
        _port(
            keras_variable=decoder_layer.attention._key_norm.scale,
            hf_weight_key=f"model.layers.{i}.self_attn.k_norm.weight",
        )
        ## Value
        _port(
            keras_variable=decoder_layer.attention._value_dense.kernel,
            hf_weight_key=f"model.layers.{i}.self_attn.v_proj.weight",
            hook_fn=_transpose_and_reshape,
        )
        ## Output
        _port(
            keras_variable=decoder_layer.attention._output_dense.kernel,
            hf_weight_key=f"model.layers.{i}.self_attn.o_proj.weight",
            hook_fn=_transpose_and_reshape,
        )

        # MLP layers
        if (
            (i not in backbone.mlp_only_layers)
            and backbone.num_experts > 0
            and ((i + 1) % backbone.decoder_sparse_step == 0)
        ):
            # MoE layers
            _port(
                keras_variable=decoder_layer.sparse_moe._sparse_feedforward_gate_dense.kernel,
                hf_weight_key=f"model.layers.{i}.mlp.gate.weight",
                hook_fn=_transpose_2d,
            )
            # Batched experts: gate_up_proj and down_proj
            gate_up_proj_list = []
            down_proj_list = []
            for expert_idx in range(backbone.num_experts):
                gate_key = (
                    f"model.layers.{i}.mlp.experts."
                    f"{expert_idx}.gate_proj.weight"
                )
                up_key = (
                    f"model.layers.{i}.mlp.experts.{expert_idx}.up_proj.weight"
                )
                gate_proj = loader.get_tensor(gate_key)
                up_proj = loader.get_tensor(up_key)
                ported_hf_keys.add(gate_key)
                ported_hf_keys.add(up_key)
                # Transpose to (hidden_dim, intermediate_dim)
                gate_proj = np.transpose(gate_proj, axes=(1, 0))
                up_proj = np.transpose(up_proj, axes=(1, 0))
                # Concatenate gate_proj and up_proj along the last dimension
                gate_up_proj = np.concatenate([gate_proj, up_proj], axis=-1)
                gate_up_proj_list.append(gate_up_proj)

                # Load down_proj for each expert
                down_key = (
                    f"model.layers.{i}.mlp.experts."
                    f"{expert_idx}.down_proj.weight"
                )
                down_proj = loader.get_tensor(down_key)
                ported_hf_keys.add(down_key)
                down_proj = np.transpose(
                    down_proj, axes=(1, 0)
                )  # (intermediate_dim, hidden_dim)
                down_proj_list.append(down_proj)

            # Stack the lists to create batched weights
            gate_up_proj_batched = np.stack(
                gate_up_proj_list, axis=0
            )  # (num_experts, hidden_dim, 2 * intermediate_dim)
            down_proj_batched = np.stack(
                down_proj_list, axis=0
            )  # (num_experts, intermediate_dim, hidden_dim)

            # Assign batched weights to expert_bank
            decoder_layer.sparse_moe.expert_bank._expert_feedforward_gate_dense.assign(
                gate_up_proj_batched
            )
            decoder_layer.sparse_moe.expert_bank._expert_feedforward_output_dense.assign(
                down_proj_batched
            )
        else:
            _port(
                keras_variable=decoder_layer.dense_mlp._feedforward_intermediate_dense.kernel,
                hf_weight_key=f"model.layers.{i}.mlp.up_proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=decoder_layer.dense_mlp._feedforward_output_dense.kernel,
                hf_weight_key=f"model.layers.{i}.mlp.down_proj.weight",
                hook_fn=_transpose_2d,
            )
            _port(
                keras_variable=decoder_layer.dense_mlp._feedforward_gate_dense.kernel,
                hf_weight_key=f"model.layers.{i}.mlp.gate_proj.weight",
                hook_fn=_transpose_2d,
            )

        # Feedforward layernorm
        _port(
            keras_variable=decoder_layer.post_attention_layernorm.scale,
            hf_weight_key=f"model.layers.{i}.post_attention_layernorm.weight",
        )

    # ------------------------------------------------------------------
    # Final normalization layer
    _port(
        keras_variable=backbone.get_layer("sequence_output_layernorm").scale,
        hf_weight_key="model.norm.weight",
    )

    _audit_weights(backbone, loader, ported_hf_keys)


def _checkpoint_keys(loader):
    if loader.safetensor_config is not None:
        return set(loader.safetensor_config["weight_map"])
    # Porting opened the single safetensors file, which cached its keys.
    return set().union(*loader.safetensor_keys.values())


def _audit_weights(backbone, loader, ported_hf_keys):
    """Verify every expected HF Thinker weight was ported.

    Compares ported keys against the safetensors weight map. Known
    non-Thinker prefixes are skipped:

    - ``mtp.*``      multi-token prediction training heads
    - ``talker.*``   Talker speech decoder (not implemented in KerasHub)
    - ``code2wav.*`` Talker-side vocoder
    """
    all_hf_keys = _checkpoint_keys(loader)

    skip_prefixes = ("mtp.", "talker.", "code2wav.")
    skipped_keys = {
        k for k in all_hf_keys if any(k.startswith(p) for p in skip_prefixes)
    }
    expected_keys = all_hf_keys - skipped_keys

    # Normalize: account for any prefix the loader may have discovered.
    normalized_ported = set(ported_hf_keys)
    if hasattr(loader, "prefix") and loader.prefix:
        for key in ported_hf_keys:
            if not key.startswith(loader.prefix):
                normalized_ported.add(loader.prefix + key)

    unported = expected_keys - normalized_ported
    if unported:
        raise ValueError(
            f"{len(unported)} HF checkpoint key(s) were not ported into "
            f"the backbone: {sorted(unported)[:20]}"
        )


def load_image_converter_config(preset, transformers_config):
    """Return kwargs for `Qwen2VLImageConverter`, or None for text-only.

    Hugging Face processes Qwen3-Omni images with `Qwen2VLImageProcessor`,
    whose keys sit at the top level of `preprocessor_config.json`.
    """
    thinker_config = transformers_config["thinker_config"]
    vision_config = thinker_config.get("vision_config")
    if vision_config is None:
        return None
    preprocessor_config = load_json(preset, "preprocessor_config.json")
    return {
        "patch_size": vision_config["patch_size"],
        "temporal_patch_size": vision_config["temporal_patch_size"],
        "merge_size": vision_config["spatial_merge_size"],
        "min_pixels": preprocessor_config["min_pixels"],
        "max_pixels": preprocessor_config["max_pixels"],
        "image_mean": preprocessor_config["image_mean"],
        "image_std": preprocessor_config["image_std"],
    }


def _build_image_converter(preset, transformers_config):
    """The image converter instance shared with the video converter."""
    from keras_hub.src.models.qwen3_omni.qwen3_omni_image_converter import (
        Qwen3OmniImageConverter,
    )

    config = load_image_converter_config(preset, transformers_config)
    if config is None:
        return None
    return Qwen3OmniImageConverter(**config)


def load_video_converter_config(preset, transformers_config):
    """Return kwargs for `Qwen3OmniVideoConverter`, or None for text-only.

    The video processor shares the image resize logic but uses its own
    per-frame pixel budget, read from `video_preprocessor_config.json`
    when the preset ships one.
    """
    thinker_config = transformers_config["thinker_config"]
    vision_config = thinker_config.get("vision_config")
    if vision_config is None:
        return None
    image_converter = _build_image_converter(preset, transformers_config)
    try:
        video_cfg = load_json(preset, "video_preprocessor_config.json")
    except FileNotFoundError:
        # The released checkpoints ship no `video_preprocessor_config.json`;
        # the bounds then are the HF processor class defaults.
        video_cfg = {}
    return {
        "image_converter": image_converter,
        "min_pixels": video_cfg.get("min_pixels", 128 * 32 * 32),
        "max_pixels": video_cfg.get("max_pixels", 768 * 32 * 32),
    }


def load_audio_converter_config(preset, transformers_config):
    """Return kwargs for `Qwen3ASRAudioConverter`, or None for text-only."""
    thinker_config = transformers_config["thinker_config"]
    audio_config = thinker_config.get("audio_config")
    if audio_config is None:
        return None
    preprocessor_config = load_json(preset, "preprocessor_config.json")
    return {
        "num_mels": preprocessor_config["feature_size"],
        "num_fft_bins": preprocessor_config["n_fft"],
        "stride": preprocessor_config["hop_length"],
        "sampling_rate": preprocessor_config["sampling_rate"],
        "n_window": audio_config["n_window"],
    }


def load_preprocessor_config(preset, transformers_config):
    """Return kwargs for `Qwen3OmniCausalLMPreprocessor`."""
    thinker_config = transformers_config["thinker_config"]
    return {
        "position_id_per_seconds": float(
            thinker_config["position_id_per_seconds"]
        ),
    }


def convert_tokenizer(cls, preset, **kwargs):
    vocab = load_json(preset, "vocab.json")
    merges_file = get_file(preset, "merges.txt")
    with open(merges_file, "r") as f:
        merges = [line.strip() for line in f if line.strip()]
    tokenizer_config = load_json(preset, "tokenizer_config.json")
    special_tokens = []
    if "added_tokens_decoder" in tokenizer_config:
        for token_id, token_info in tokenizer_config[
            "added_tokens_decoder"
        ].items():
            content = token_info["content"]
            if not content.startswith("<|reserved_special_token_"):
                special_tokens.append(content)
                if content not in vocab:
                    vocab[content] = int(token_id)
    caller_tokens = kwargs.pop("unsplittable_tokens", None) or []
    unsplittable_tokens = list(dict.fromkeys(caller_tokens))
    unsplittable_tokens.extend(
        token for token in special_tokens if token not in unsplittable_tokens
    )
    kwargs["unsplittable_tokens"] = unsplittable_tokens
    return cls(vocabulary=vocab, merges=merges, **kwargs)
