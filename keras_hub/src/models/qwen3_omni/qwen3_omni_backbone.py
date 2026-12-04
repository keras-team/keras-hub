import keras
from keras import ops
from keras.layers import ReversibleEmbedding

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.modeling.multimodal_rotary_embedding import (
    MultimodalRotaryEmbedding,
)
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.qwen3_omni.qwen3_omni_decoder import (
    Qwen3OmniTransformerDecoder,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_layers import (
    Qwen3OmniAudioFeatureMask,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import Qwen3VLDeepStackInject
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import (
    Qwen3VLInterleaveEmbeddings,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import Qwen3VLLayerNorm


@keras_hub_export("keras_hub.models.Qwen3OmniBackbone")
class Qwen3OmniBackbone(Backbone):
    """Qwen3-Omni thinker backbone: vision, audio and text in one graph.

    The vision tower is shared with Qwen3-VL and the audio tower with
    Qwen3-ASR. Media features are scattered into the token embeddings at
    the positions given by `vision_indices` and `audio_indices`, which are
    per-sample positions of shape `(batch, num_tokens)`; padded rows point
    at padding positions. DeepStack vision features are added after the
    first decoder layers.
    """

    def __init__(
        self,
        vocabulary_size,
        num_layers,
        num_query_heads,
        num_key_value_heads,
        head_dim,
        hidden_dim,
        intermediate_dim,
        moe_intermediate_dim,
        num_experts,
        num_experts_per_tok,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=(),
        rope_max_wavelength=1000000.0,
        layer_norm_epsilon=1e-6,
        dropout=0.0,
        tie_word_embeddings=False,
        mrope_section=(24, 20, 20),
        router_aux_loss_coefficient=0.001,
        vision_encoder=None,
        audio_encoder=None,
        audio_projector=None,
        dtype=None,
        **kwargs,
    ):
        mrope_section = list(mrope_section)
        if (
            vision_encoder is not None
            and vision_encoder.out_hidden_size != hidden_dim
        ):
            raise ValueError(
                "`vision_encoder.out_hidden_size` must equal `hidden_dim`. "
                f"Received: {vision_encoder.out_hidden_size} and {hidden_dim}"
            )
        if audio_encoder is not None and audio_projector is None:
            raise ValueError("`audio_encoder` requires an `audio_projector`.")
        if (
            audio_projector is not None
            and audio_projector.output_dim != hidden_dim
        ):
            raise ValueError(
                "`audio_projector.output_dim` must equal `hidden_dim`. "
                f"Received: {audio_projector.output_dim} and "
                f"{hidden_dim}"
            )

        # === Layers ===
        self.token_embedding = ReversibleEmbedding(
            input_dim=vocabulary_size,
            output_dim=hidden_dim,
            tie_weights=tie_word_embeddings,
            embeddings_initializer=keras.initializers.RandomNormal(stddev=0.01),
            dtype=dtype,
            name="token_embedding",
        )
        # Builds the rotary tables once per call, shared by every layer.
        self.rotary_embedding = MultimodalRotaryEmbedding(
            mrope_section=mrope_section,
            max_wavelength=rope_max_wavelength,
            dtype=dtype,
            name="rotary_embedding",
        )
        self.transformer_layers = []
        for i in range(num_layers):
            layer = Qwen3OmniTransformerDecoder(
                intermediate_dim=intermediate_dim,
                num_query_heads=num_query_heads,
                num_key_value_heads=num_key_value_heads,
                moe_intermediate_dim=moe_intermediate_dim,
                head_dim=head_dim,
                num_experts=num_experts,
                top_k=num_experts_per_tok,
                norm_top_k_prob=norm_topk_prob,
                mrope_section=tuple(mrope_section),
                rope_max_wavelength=rope_max_wavelength,
                layer_norm_epsilon=layer_norm_epsilon,
                activation=ops.silu,
                kernel_initializer=keras.initializers.RandomNormal(stddev=0.02),
                dropout=dropout,
                router_aux_loss_coefficient=router_aux_loss_coefficient,
                is_sparse_mlp=(
                    (i + 1) % decoder_sparse_step == 0
                    and i not in mlp_only_layers
                ),
                dtype=dtype,
                name=f"transformer_layer_{i}",
            )
            self.transformer_layers.append(layer)
        self.layer_norm = Qwen3VLLayerNorm(
            epsilon=layer_norm_epsilon,
            dtype=dtype,
            name="sequence_output_layernorm",
        )

        self.vision_encoder = vision_encoder
        self.audio_encoder = audio_encoder
        self.audio_projector = audio_projector
        self.has_vision = vision_encoder is not None
        self.has_audio = audio_encoder is not None
        if self.has_vision:
            self.interleave_embeddings = Qwen3VLInterleaveEmbeddings(
                hidden_dim=hidden_dim,
                dtype=dtype,
                name="interleave_embeddings",
            )
            self.deepstack_inject = Qwen3VLDeepStackInject(
                hidden_dim=hidden_dim,
                dtype=dtype,
                name="deepstack_inject",
            )
        if self.has_audio:
            self.audio_feature_mask = Qwen3OmniAudioFeatureMask(
                name="audio_feature_mask"
            )
            self.interleave_audio = Qwen3VLInterleaveEmbeddings(
                hidden_dim=hidden_dim,
                dtype=dtype,
                name="interleave_audio",
            )

        # === Functional Model ===
        token_id_input = keras.Input(
            shape=(None,), dtype="int32", name="token_ids"
        )
        padding_mask_input = keras.Input(
            shape=(None,), dtype="bool", name="padding_mask"
        )
        position_ids_input = keras.Input(
            shape=(None, 3), dtype="int32", name="position_ids"
        )
        inputs = {
            "token_ids": token_id_input,
            "padding_mask": padding_mask_input,
            "position_ids": position_ids_input,
        }

        x = self.token_embedding(token_id_input)
        deepstack_features = []
        vision_indices_input = None
        if self.has_vision:
            pixel_values_input = keras.Input(
                shape=(
                    None,
                    None,
                    vision_encoder.patch_size,
                    vision_encoder.patch_size,
                    vision_encoder.in_channels,
                ),
                name="pixel_values",
            )
            image_grid_thw_input = keras.Input(
                shape=(None, 3), dtype="int32", name="image_grid_thw"
            )
            vision_indices_input = keras.Input(
                shape=(None,), dtype="int32", name="vision_indices"
            )
            inputs.update(
                {
                    "pixel_values": pixel_values_input,
                    "image_grid_thw": image_grid_thw_input,
                    "vision_indices": vision_indices_input,
                }
            )
            image_embeddings, *deepstack_features = self.vision_encoder(
                {
                    "pixel_values": pixel_values_input,
                    "image_grid_thw": image_grid_thw_input,
                }
            )
            x = self.interleave_embeddings(
                image_embeddings=image_embeddings,
                text_embeddings=x,
                vision_indices=vision_indices_input,
            )

        audio_indices_input = None
        if self.has_audio:
            # Clips are flattened across the batch on the host, exactly
            # like vision patches: the rows of every clip are contiguous
            # in the encoder output, and `audio_indices` enumerates them
            # per sample in the same order.
            audio_features_input = keras.Input(
                shape=(None, audio_encoder.num_mel_bins),
                name="audio_features",
            )
            # Clips are flattened across the batch, so one scalar length
            # per clip: the input is rank-1 in total.
            audio_lengths_input = keras.Input(
                shape=(), dtype="int32", name="audio_lengths"
            )
            audio_indices_input = keras.Input(
                shape=(None,), dtype="int32", name="audio_indices"
            )
            inputs.update(
                {
                    "audio_features": audio_features_input,
                    "audio_lengths": audio_lengths_input,
                    "audio_indices": audio_indices_input,
                }
            )
            flat_mask = self.audio_feature_mask(
                audio_features_input, audio_lengths_input
            )
            audio_hidden = self.audio_encoder(audio_features_input, flat_mask)
            audio_embeddings = self.audio_projector(audio_hidden)
            x = self.interleave_audio(
                image_embeddings=audio_embeddings,
                text_embeddings=x,
                vision_indices=audio_indices_input,
            )

        # The decoder layers take channel-first positions.
        position_ids = ops.transpose(position_ids_input, (0, 2, 1))
        rotary_embeddings = self.rotary_embedding.compute_embeddings(
            position_ids
        )
        for i, transformer_layer in enumerate(self.transformer_layers):
            x = transformer_layer(
                x,
                decoder_padding_mask=padding_mask_input,
                position_ids=position_ids,
                rotary_embeddings=rotary_embeddings,
            )
            if self.has_vision and i < len(deepstack_features):
                x = self.deepstack_inject(
                    x, deepstack_features[i], vision_indices_input
                )
        sequence_output = self.layer_norm(x)

        super().__init__(
            inputs=inputs,
            outputs=sequence_output,
            dtype=dtype,
            **kwargs,
        )

        # === Config ===
        self.vocabulary_size = vocabulary_size
        self.num_layers = num_layers
        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.moe_intermediate_dim = moe_intermediate_dim
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.decoder_sparse_step = decoder_sparse_step
        self.mlp_only_layers = tuple(mlp_only_layers or ())
        self.rope_max_wavelength = rope_max_wavelength
        self.layer_norm_epsilon = layer_norm_epsilon
        self.dropout = dropout
        self.tie_word_embeddings = tie_word_embeddings
        self.mrope_section = mrope_section
        self.router_aux_loss_coefficient = router_aux_loss_coefficient

    def __call__(self, inputs, *args, **kwargs):
        return super().__call__(self._fill_inputs(inputs), *args, **kwargs)

    def call(self, inputs, *args, **kwargs):
        # The JAX trainer runs `predict`, `fit` and `evaluate` through
        # `stateless_call`, which skips `__call__`.
        return super().call(self._fill_inputs(inputs), *args, **kwargs)

    def _fill_inputs(self, inputs):
        """Fill in the inputs a caller left out.

        Missing `position_ids` default to plain 1D positions, and media
        keys are all-or-none, with absent media becoming zero-size inputs.
        """
        if isinstance(inputs, dict):
            inputs = {
                k: v
                if keras.backend.is_keras_tensor(v)
                else (ops.convert_to_tensor(v))
                for k, v in inputs.items()
            }
            token_ids = inputs["token_ids"]
            if "position_ids" not in inputs:
                ones = ops.ones_like(token_ids, dtype="int32")
                positions = ops.cumsum(ones, axis=1) - 1
                inputs["position_ids"] = ops.repeat(
                    positions[..., None], 3, axis=-1
                )
            if self.has_vision:
                vision_keys = (
                    "pixel_values",
                    "image_grid_thw",
                    "vision_indices",
                )
                passed = [key for key in vision_keys if key in inputs]
                if passed and len(passed) != len(vision_keys):
                    missing = [key for key in vision_keys if key not in inputs]
                    raise ValueError(
                        "Pass all of `pixel_values`, `image_grid_thw` and "
                        "`vision_indices`, or none of them. Received "
                        f"{passed} without {missing}."
                    )
                if not passed:
                    ve = self.vision_encoder
                    empty = ops.cast(token_ids[:, :0], "int32")
                    pixels = ops.cast(empty, "float32")
                    inputs["pixel_values"] = ops.tile(
                        pixels[:, :, None, None, None, None],
                        (
                            1,
                            1,
                            ve.temporal_patch_size,
                            ve.patch_size,
                            ve.patch_size,
                            ve.in_channels,
                        ),
                    )
                    inputs["image_grid_thw"] = ops.repeat(
                        empty[..., None], 3, axis=-1
                    )
                    inputs["vision_indices"] = empty
            if self.has_audio:
                audio_keys = (
                    "audio_features",
                    "audio_lengths",
                    "audio_indices",
                )
                passed = [key for key in audio_keys if key in inputs]
                if passed and len(passed) != len(audio_keys):
                    missing = [key for key in audio_keys if key not in inputs]
                    raise ValueError(
                        "Pass all of `audio_features`, `audio_lengths` and "
                        "`audio_indices`, or none of them. Received "
                        f"{passed} without {missing}."
                    )
                if not passed:
                    mel = self.audio_encoder.num_mel_bins
                    empty = ops.cast(token_ids[:, :0], "int32")
                    inputs["audio_features"] = ops.zeros(
                        (0, 0, mel), dtype=self.compute_dtype
                    )
                    inputs["audio_lengths"] = ops.zeros((0,), dtype="int32")
                    inputs["audio_indices"] = empty
        return inputs

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "vocabulary_size": self.vocabulary_size,
                "num_layers": self.num_layers,
                "num_query_heads": self.num_query_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "hidden_dim": self.hidden_dim,
                "intermediate_dim": self.intermediate_dim,
                "moe_intermediate_dim": self.moe_intermediate_dim,
                "num_experts": self.num_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "norm_topk_prob": self.norm_topk_prob,
                "decoder_sparse_step": self.decoder_sparse_step,
                "mlp_only_layers": list(self.mlp_only_layers),
                "rope_max_wavelength": self.rope_max_wavelength,
                "layer_norm_epsilon": self.layer_norm_epsilon,
                "dropout": self.dropout,
                "tie_word_embeddings": self.tie_word_embeddings,
                "mrope_section": self.mrope_section,
                "router_aux_loss_coefficient": self.router_aux_loss_coefficient,
                "vision_encoder": None
                if self.vision_encoder is None
                else keras.layers.serialize(self.vision_encoder),
                "audio_encoder": None
                if self.audio_encoder is None
                else keras.layers.serialize(self.audio_encoder),
                "audio_projector": None
                if self.audio_projector is None
                else keras.layers.serialize(self.audio_projector),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        for key in ("vision_encoder", "audio_encoder", "audio_projector"):
            sub = config[key]
            if sub is not None:
                # Nested towers share the backbone dtype policy, including
                # the `DTypePolicyMap` of a quantized backbone.
                sub = {
                    **sub,
                    "config": {
                        **sub["config"],
                        "dtype": config.get("dtype"),
                    },
                }
                config[key] = keras.layers.deserialize(sub)
        return super().from_config(config)
