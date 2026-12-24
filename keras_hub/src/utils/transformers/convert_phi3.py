import numpy as np

from keras_hub.src.models.phi3.phi3_backbone import Phi3Backbone
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = Phi3Backbone


def convert_backbone_config(transformers_config):
    rope_parameters = transformers_config.get("rope_parameters") or {}
    rope_theta = rope_parameters.get("rope_theta")
    if rope_theta is None:
        rope_theta = transformers_config.get("rope_theta", 10000.0)

    max_sequence_length = transformers_config["max_position_embeddings"]
    backbone_config = {
        "vocabulary_size": transformers_config["vocab_size"],
        "num_layers": transformers_config["num_hidden_layers"],
        "num_query_heads": transformers_config["num_attention_heads"],
        "num_key_value_heads": transformers_config["num_key_value_heads"],
        "hidden_dim": transformers_config["hidden_size"],
        "intermediate_dim": transformers_config["intermediate_size"],
        "dropout": transformers_config.get("attention_dropout", 0.0),
        "layer_norm_epsilon": transformers_config["rms_norm_eps"],
        "max_sequence_length": max_sequence_length,
        "pretraining_sequence_length": transformers_config.get(
            "original_max_position_embeddings", max_sequence_length
        ),
        "rope_max_wavelength": rope_theta,
        "sliding_window": transformers_config.get("sliding_window"),
    }

    rope_scaling = _get_rope_scaling(transformers_config)
    if rope_scaling is not None:
        backbone_config["rope_scaling_type"] = "su"
        backbone_config["rope_scaling_short_factor"] = rope_scaling[0]
        backbone_config["rope_scaling_long_factor"] = rope_scaling[1]
    return backbone_config


def transpose_and_reshape(hf_tensor, shape):
    return np.reshape(np.transpose(hf_tensor, axes=(1, 0)), shape)


def _get_rope_scaling(transformers_config):
    rope_scaling = transformers_config.get("rope_scaling")
    if rope_scaling:
        rope_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
        short_factor = rope_scaling.get("short_factor")
        long_factor = rope_scaling.get("long_factor")
    else:
        rope_parameters = transformers_config.get("rope_parameters") or {}
        rope_type = rope_parameters.get("rope_type")
        short_factor = rope_parameters.get("short_factor")
        long_factor = rope_parameters.get("long_factor")

    if rope_type in (None, "default"):
        return None
    if rope_type not in ("su", "longrope"):
        raise ValueError(
            "`convert_phi3` only supports the `su`/`longrope` rope scaling. "
            f"Received: rope_type={rope_type}"
        )
    if short_factor is None or long_factor is None:
        raise ValueError(
            "`short_factor` and `long_factor` are required for Su-scaled rope."
        )
    return short_factor, long_factor


def convert_weights(backbone, loader, transformers_config):
    hidden_dim = backbone.hidden_dim
    intermediate_dim = backbone.intermediate_dim
    num_query_heads = backbone.num_query_heads
    num_key_value_heads = backbone.num_key_value_heads
    head_dim = hidden_dim // num_query_heads
    query_dim = num_query_heads * head_dim
    key_value_dim = num_key_value_heads * head_dim

    loader.port_weight(
        keras_variable=backbone.token_embedding.embeddings,
        hf_weight_key="model.embed_tokens.weight",
    )
    if transformers_config.get("tie_word_embeddings", False):
        backbone.token_embedding.reverse_embeddings.assign(
            np.transpose(backbone.token_embedding.embeddings.numpy())
        )
    else:
        loader.port_weight(
            keras_variable=backbone.token_embedding.reverse_embeddings,
            hf_weight_key="lm_head.weight",
            hook_fn=transpose_and_reshape,
        )
    loader.port_weight(
        keras_variable=backbone.layer_norm.scale,
        hf_weight_key="model.norm.weight",
    )

    for index in range(backbone.num_layers):
        decoder_layer = backbone.transformer_layers[index]
        hf_prefix = f"model.layers.{index}"

        loader.port_weight(
            keras_variable=decoder_layer.pre_attention_layernorm.scale,
            hf_weight_key=f"{hf_prefix}.input_layernorm.weight",
        )
        loader.port_weight(
            keras_variable=decoder_layer.post_attention_layernorm.scale,
            hf_weight_key=f"{hf_prefix}.post_attention_layernorm.weight",
        )

        loader.port_weight(
            keras_variable=decoder_layer.attention.query_dense.kernel,
            hf_weight_key=f"{hf_prefix}.self_attn.qkv_proj.weight",
            hook_fn=lambda hf_tensor, shape: np.reshape(
                np.transpose(hf_tensor, axes=(1, 0))[:, :query_dim], shape
            ),
        )
        loader.port_weight(
            keras_variable=decoder_layer.attention.key_dense.kernel,
            hf_weight_key=f"{hf_prefix}.self_attn.qkv_proj.weight",
            hook_fn=lambda hf_tensor, shape: np.reshape(
                np.transpose(hf_tensor, axes=(1, 0))[
                    :, query_dim : query_dim + key_value_dim
                ],
                shape,
            ),
        )
        loader.port_weight(
            keras_variable=decoder_layer.attention.value_dense.kernel,
            hf_weight_key=f"{hf_prefix}.self_attn.qkv_proj.weight",
            hook_fn=lambda hf_tensor, shape: np.reshape(
                np.transpose(hf_tensor, axes=(1, 0))[
                    :, query_dim + key_value_dim :
                ],
                shape,
            ),
        )
        loader.port_weight(
            keras_variable=decoder_layer.attention.output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.self_attn.o_proj.weight",
            hook_fn=transpose_and_reshape,
        )

        loader.port_weight(
            keras_variable=decoder_layer.feedforward_gate_dense.kernel,
            hf_weight_key=f"{hf_prefix}.mlp.gate_up_proj.weight",
            hook_fn=lambda hf_tensor, shape: np.reshape(
                np.transpose(hf_tensor, axes=(1, 0))[:, :intermediate_dim],
                shape,
            ),
        )
        loader.port_weight(
            keras_variable=decoder_layer.feedforward_intermediate_dense.kernel,
            hf_weight_key=f"{hf_prefix}.mlp.gate_up_proj.weight",
            hook_fn=lambda hf_tensor, shape: np.reshape(
                np.transpose(hf_tensor, axes=(1, 0))[:, intermediate_dim:],
                shape,
            ),
        )
        loader.port_weight(
            keras_variable=decoder_layer.feedforward_output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.mlp.down_proj.weight",
            hook_fn=transpose_and_reshape,
        )

    return backbone


def convert_tokenizer(cls, preset, **kwargs):
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2

    tokenizer_json = load_json(preset, "tokenizer.json")
    added_tokens = {
        token["content"]: token["id"]
        for token in tokenizer_json.get("added_tokens", [])
    }

    model_proto = sp_pb2.ModelProto()
    proto_path = get_file(preset, "tokenizer.model")
    if isinstance(proto_path, bytes):
        model_proto.ParseFromString(proto_path)
    else:
        with open(proto_path, "rb") as proto_file:
            model_proto.ParseFromString(proto_file.read())

    for token, token_id in sorted(added_tokens.items(), key=lambda x: x[1]):
        if token_id < len(model_proto.pieces):
            if model_proto.pieces[token_id].piece != token:
                raise ValueError(
                    f"The tokenizer has a different piece at id {token_id}. "
                    f"Expected `{token}`, got "
                    f"`{model_proto.pieces[token_id].piece}`."
                )
            continue
        if token_id != len(model_proto.pieces):
            raise ValueError(
                f"Added token `{token}` has id {token_id}, but the "
                f"sentencepiece model only has {len(model_proto.pieces)} "
                "pieces. Added token ids must be contiguous."
            )
        piece = model_proto.pieces.add()
        piece.piece = token
        piece.score = 0.0
        piece.type = sp_pb2.ModelProto.SentencePiece.USER_DEFINED

    return cls(model_proto.SerializeToString(), **kwargs)
