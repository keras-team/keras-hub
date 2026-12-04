import keras
import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_causal_lm_preprocessor import (
    Qwen3OmniCausalLMPreprocessor,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import flat_vision_indices
from keras_hub.src.utils.tensor_utils import any_equal
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.Qwen3OmniCausalLM")
class Qwen3OmniCausalLM(CausalLM):
    """Qwen3-Omni causal language model with vision and audio.

    Generation computes the media features of the prompt once, scatters
    them into the prompt embeddings and re-feeds them when the sampler
    revisits slots of a longer prompt of the batch. Audio tokens have no
    DeepStack contributions; everything else mirrors `Qwen3VLCausalLM`.
    """

    backbone_cls = Qwen3OmniBackbone
    preprocessor_cls = Qwen3OmniCausalLMPreprocessor

    def __init__(self, backbone, preprocessor=None, **kwargs):
        # === Layers ===
        self.backbone = backbone
        self.preprocessor = preprocessor
        # === Functional model ===
        inputs = backbone.input
        outputs = backbone(inputs)
        super().__init__(
            inputs=inputs,
            outputs=outputs,
            **kwargs,
        )

    def __call__(self, inputs, *args, **kwargs):
        if isinstance(inputs, dict):
            outputs = self.backbone(inputs, *args, **kwargs)
        else:
            outputs = self.backbone(
                self._add_position_ids(inputs), *args, **kwargs
            )
        return self.backbone.token_embedding(outputs, reverse=True)

    def call(self, inputs, *args, **kwargs):
        # The JAX trainer runs `predict`, `fit` and `evaluate` through
        # `stateless_call`, which skips `__call__`.
        if isinstance(inputs, dict):
            outputs = self.backbone.call(inputs, *args, **kwargs)
        else:
            outputs = self.backbone.call(
                self._add_position_ids(inputs), *args, **kwargs
            )
        return self.backbone.token_embedding(outputs, reverse=True)

    def compute_loss(self, x, y, y_pred, sample_weight, **kwargs):
        return super().compute_loss(
            x, y, y_pred, ops.cast(sample_weight, "int32"), **kwargs
        )

    @staticmethod
    def _add_position_ids(inputs):
        return {
            "token_ids": inputs["token_ids"],
            "padding_mask": inputs["padding_mask"],
        }

    def score(
        self,
        token_ids,
        padding_mask=None,
        scoring_mode="logits",
        layer_intercept_fn=None,
        target_ids=None,
        **kwargs,
    ):
        """Score a batch of token sequences.

        `token_ids` may be a token id tensor or a dict of preprocessor
        outputs, so images, videos and audio are scored too. Media keys
        may also be passed as keyword arguments.
        """
        if scoring_mode not in ("logits", "loss"):
            raise ValueError(
                "Unsupported scoring_mode. Must be 'logits' or 'loss'."
            )
        if scoring_mode == "loss" and target_ids is None:
            raise ValueError(
                "Cannot compute loss without targets. Please provide "
                "target token ids via the target_ids parameter."
            )
        if layer_intercept_fn is None:

            def layer_intercept_fn(x, unused_i):
                return x

        inputs = token_ids
        if not isinstance(inputs, dict):
            inputs = {"token_ids": token_ids}
        inputs = {k: v for k, v in inputs.items() if v is not None}
        inputs.update({k: v for k, v in kwargs.items() if v is not None})
        if inputs.get("padding_mask") is None:
            if padding_mask is None:
                padding_mask = ops.ones(ops.shape(inputs["token_ids"])[:2])
            inputs["padding_mask"] = padding_mask
        backbone = self.backbone
        inputs = backbone._fill_inputs(inputs)

        # The same steps as the backbone's functional model.
        x = backbone.token_embedding(inputs["token_ids"])
        deepstack_features = []
        # Text-only inputs get zero-size vision inputs, which have nothing
        # to encode.
        if (
            backbone.vision_encoder is not None
            and inputs["pixel_values"].shape[1] != 0
        ):
            image_embeddings, *deepstack_features = backbone.vision_encoder(
                {
                    "pixel_values": inputs["pixel_values"],
                    "image_grid_thw": inputs["image_grid_thw"],
                }
            )
            x = backbone.interleave_embeddings(
                image_embeddings=image_embeddings,
                text_embeddings=x,
                vision_indices=inputs["vision_indices"],
            )
        if (
            backbone.audio_encoder is not None
            and inputs["audio_features"].shape[0] != 0
        ):
            flat_mask = backbone.audio_feature_mask(
                inputs["audio_features"], inputs["audio_lengths"]
            )
            audio_hidden = backbone.audio_encoder(
                inputs["audio_features"], flat_mask
            )
            audio_embeddings = backbone.audio_projector(audio_hidden)
            x = backbone.interleave_audio(
                image_embeddings=audio_embeddings,
                text_embeddings=x,
                vision_indices=inputs["audio_indices"],
            )
        x = layer_intercept_fn(x, -1)
        position_ids = ops.transpose(inputs["position_ids"], (0, 2, 1))
        rotary_embeddings = backbone.rotary_embedding.compute_embeddings(
            position_ids
        )
        for i, transformer_layer in enumerate(backbone.transformer_layers):
            x = transformer_layer(
                x,
                decoder_padding_mask=inputs["padding_mask"],
                position_ids=position_ids,
                rotary_embeddings=rotary_embeddings,
            )
            if backbone.has_vision and i < len(deepstack_features):
                x = backbone.deepstack_inject(
                    x, deepstack_features[i], inputs["vision_indices"]
                )
            x = layer_intercept_fn(x, i)
        x = backbone.layer_norm(x)
        logits = backbone.token_embedding(x, reverse=True)
        if scoring_mode == "logits":
            return logits
        per_token_loss_fn = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction="none"
        )
        return per_token_loss_fn(target_ids, logits)

    def _normalize_generate_inputs(self, inputs):
        # A single prompt owns all the other entries, so wrap each of them
        # as one per-sample entry. Only `prompts` decides whether the input
        # is a single sample.
        if self.preprocessor is None or not isinstance(inputs, dict):
            return super()._normalize_generate_inputs(inputs)
        inputs = {k: v for k, v in inputs.items() if v is not None}
        prompts = inputs.get("prompts")
        if (
            tf is not None
            and isinstance(prompts, tf.Tensor)
            and prompts.shape.rank == 0
        ):
            prompts = prompts.numpy()
        if isinstance(prompts, np.ndarray) and prompts.ndim == 0:
            prompts = prompts.item()
        if isinstance(prompts, bytes):
            prompts = prompts.decode("utf-8")
        if isinstance(prompts, str):
            inputs["prompts"] = prompts
            return [{key: [value] for key, value in inputs.items()}], True
        return [inputs], False

    def _media_features(self, inputs):
        """Run the media towers on the preprocessor output.

        Returns `(vision_embeddings, deepstack_features, vision_indices,
        audio_embeddings, audio_indices)`, all `None` when absent.
        """
        vision_indices = inputs.get("vision_indices", None)
        pixel_values = inputs.get("pixel_values", None)
        img_embeddings = deepstack_features = None
        # Text-only prompts carry zero patches. The shape is static while
        # tracing, so the vision tower stays out of the graph for them.
        if (
            self.backbone.vision_encoder is not None
            and pixel_values is not None
            and pixel_values.shape[1] != 0
        ):
            img_embeddings, *deepstack_features = self.backbone.vision_encoder(
                {
                    "pixel_values": pixel_values,
                    "image_grid_thw": inputs["image_grid_thw"],
                }
            )
        audio_indices = inputs.get("audio_indices", None)
        audio_features = inputs.get("audio_features", None)
        audio_embeddings = None
        if (
            self.backbone.audio_encoder is not None
            and audio_features is not None
            and audio_features.shape[0] != 0
        ):
            mask = self.backbone.audio_feature_mask(
                audio_features, inputs["audio_lengths"]
            )
            hidden = self.backbone.audio_encoder(audio_features, mask)
            audio_embeddings = self.backbone.audio_projector(hidden)
        return (
            img_embeddings,
            deepstack_features,
            vision_indices,
            audio_embeddings,
            audio_indices,
        )

    def _embed_prompt(
        self,
        token_ids,
        img_embeddings,
        deepstack_features,
        vision_indices,
        audio_embeddings,
        audio_indices,
    ):
        """Embed the prompt and densify its DeepStack contributions.

        Returns:
            An `(embeddings, deepstack_updates)` tuple. `embeddings` has
            shape `(batch, seq_len, hidden_dim)` with the media features
            scattered in. `deepstack_updates` holds one tensor of that
            shape per DeepStack layer, zero outside the vision tokens.
        """
        from keras_hub.src.models.qwen3_vl.qwen3_vl_layers import (
            add_vision_rows,
        )

        x = self.backbone.token_embedding(token_ids)
        if img_embeddings is not None:
            x = self.backbone.interleave_embeddings(
                image_embeddings=img_embeddings,
                text_embeddings=x,
                vision_indices=vision_indices,
            )
        if audio_embeddings is not None:
            x = self.backbone.interleave_audio(
                image_embeddings=audio_embeddings,
                text_embeddings=x,
                vision_indices=audio_indices,
            )
        if img_embeddings is None:
            return x, []
        shape = ops.shape(x)
        zeros = ops.zeros(
            (shape[0] * shape[1], self.backbone.hidden_dim), x.dtype
        )
        updates = [
            ops.reshape(
                add_vision_rows(zeros, feature, vision_indices, shape[1]),
                shape,
            )
            for feature in deepstack_features
        ]
        return x, updates

    def call_with_cache(
        self,
        token_ids,
        cache,
        cache_update_index,
        padding_mask=None,
        position_ids=None,
        embeddings=None,
        deepstack_updates=None,
    ):
        """Forward pass with cache.

        Args:
            token_ids: int Tensor `(batch, seq_len)`.
            cache: float Tensor, the key and value cache of every layer.
            cache_update_index: int or int Tensor. The index of the first
                token of `token_ids` in the cache.
            padding_mask: Optional padding mask for the prefill call.
            position_ids: Optional int Tensor `(batch, 3, seq_len)` with
                the T, H and W positions. `None` means plain 1D positions.
            embeddings: Optional float Tensor used instead of embedding
                `token_ids`.
            deepstack_updates: Optional list of float Tensors added to the
                hidden states after the first decoder layers.

        Returns:
            A `(logits, hidden_states, cache)` tuple.
        """
        hidden_states, cache = self._decode_with_cache(
            token_ids,
            cache,
            cache_update_index,
            padding_mask=padding_mask,
            position_ids=position_ids,
            embeddings=embeddings,
            deepstack_updates=deepstack_updates,
        )
        logits = self.backbone.token_embedding(hidden_states, reverse=True)
        return logits, hidden_states, cache

    def _decode_with_cache(
        self,
        token_ids,
        cache,
        cache_update_index,
        padding_mask=None,
        position_ids=None,
        embeddings=None,
        deepstack_updates=None,
    ):
        x = embeddings
        if x is None:
            x = self.backbone.token_embedding(token_ids)
        deepstack_updates = deepstack_updates or []
        updated_cache = []
        layers = self.backbone.transformer_layers
        rotary_embeddings = self.backbone.rotary_embedding.compute_embeddings(
            position_ids,
            sequence_length=ops.shape(x)[1],
            start_index=cache_update_index,
        )
        for i, transformer_layer in enumerate(layers):
            x, next_cache = transformer_layer(
                x,
                decoder_padding_mask=padding_mask,
                position_ids=position_ids,
                rotary_embeddings=rotary_embeddings,
                self_attention_cache=cache[:, i, ...],
                self_attention_cache_update_index=cache_update_index,
            )
            updated_cache.append(next_cache)
            if i < len(deepstack_updates):
                x = x + ops.cast(deepstack_updates[i], x.dtype)
        cache = ops.stack(updated_cache, axis=1)
        return self.backbone.layer_norm(x), cache

    def _build_cache(
        self,
        token_ids,
        padding_mask,
        position_ids,
        embeddings=None,
        deepstack_updates=None,
    ):
        """Build an empty cache and fill it with the prompt."""
        batch_size = ops.shape(token_ids)[0]
        max_length = ops.shape(token_ids)[1]
        shape = [
            batch_size,
            self.backbone.num_layers,
            2,
            max_length,
            self.backbone.num_key_value_heads,
            self.backbone.head_dim,
        ]
        cache = ops.zeros(shape, dtype=self.compute_dtype)
        # The prompt logits are never used, so skip the vocabulary
        # projection over every prompt position.
        hidden_states, cache = self._decode_with_cache(
            token_ids,
            cache,
            0,
            padding_mask=padding_mask,
            position_ids=position_ids,
            embeddings=embeddings,
            deepstack_updates=deepstack_updates,
        )
        return hidden_states, cache

    def generate_step(self, inputs, stop_token_ids=None):
        """A compilable generation function for a batch of prompts.

        `inputs` is the dict the preprocessor returns. Media keys are only
        used by the prefill pass.
        """
        token_ids = inputs["token_ids"]
        padding_mask = inputs["padding_mask"]
        # The pad token `<|endoftext|>` is also a stop token. Clear the
        # padding, or the sampler would stop at once.
        token_ids = ops.where(
            padding_mask, token_ids, ops.zeros_like(token_ids)
        )
        batch_size = ops.shape(token_ids)[0]
        max_length = ops.shape(token_ids)[1]
        position_ids = inputs.get("position_ids", None)
        if position_ids is None:
            position_ids = ops.broadcast_to(
                ops.arange(max_length, dtype="int32")[None, :, None],
                (batch_size, max_length, 3),
            )
        position_ids = ops.transpose(ops.cast(position_ids, "int32"), (0, 2, 1))
        (
            img_embeddings,
            deepstack_features,
            vision_indices,
            audio_embeddings,
            audio_indices,
        ) = self._media_features(inputs)
        prompt_embeddings, prompt_updates = self._embed_prompt(
            token_ids,
            img_embeddings,
            deepstack_features,
            vision_indices,
            audio_embeddings,
            audio_indices,
        )
        hidden_states, cache = self._build_cache(
            token_ids,
            padding_mask,
            position_ids,
            embeddings=prompt_embeddings,
            deepstack_updates=prompt_updates,
        )
        # HF's rope_deltas: a text token after the prompt sits at its slot
        # index plus (max prompt position + 1 - prompt length), because
        # media advances the position by less than the token count.
        row_lengths = ops.sum(ops.cast(padding_mask, "int32"), axis=-1)
        prompt_max = ops.max(
            ops.where(
                ops.cast(padding_mask, "bool")[:, None, :], position_ids, -1
            ),
            axis=(1, 2),
        )
        delta = prompt_max + 1 - row_lengths
        decode_positions = ops.arange(max_length, dtype="int32")[None, :]
        decode_positions = decode_positions + delta[:, None]
        decode_positions = ops.broadcast_to(
            decode_positions[:, None, :], (batch_size, 3, max_length)
        )
        # Slots inside a longer prompt of the batch keep their prompt
        # positions when the cache is overwritten.
        in_prompt = ops.cast(padding_mask, "bool")[:, None, :]
        position_table = ops.where(in_prompt, position_ids, decode_positions)
        index = ops.min(row_lengths)
        # `BeamSampler` repeats each prompt row `num_beams` times, so the
        # per-prompt tensors captured below need the same repetition.
        num_beams = getattr(self.sampler, "num_beams", 1)

        def per_beam(tensor):
            if num_beams == 1:
                return tensor
            return ops.repeat(tensor, num_beams, axis=0)

        # The steps only read these, so they are repeated for the beams once.
        beam_positions = per_beam(position_table)
        has_media = img_embeddings is not None or audio_embeddings is not None
        if has_media:
            beam_prompt_mask = per_beam(ops.cast(padding_mask, "bool"))
            # Index into the flattened batch, so the steps match against
            # every media token at once. Audio rows have no DeepStack
            # features, so their updates stay zero.
            media_rows = []
            if img_embeddings is not None:
                media_rows.append(
                    (
                        flat_vision_indices(vision_indices, max_length)[
                            None, :
                        ],
                        ops.reshape(
                            img_embeddings,
                            (-1, ops.shape(img_embeddings)[-1]),
                        ),
                        True,
                    )
                )
            if audio_embeddings is not None:
                media_rows.append(
                    (
                        flat_vision_indices(audio_indices, max_length)[None, :],
                        ops.reshape(
                            audio_embeddings,
                            (-1, ops.shape(audio_embeddings)[-1]),
                        ),
                        False,
                    )
                )
            deepstack_rows = [
                ops.reshape(f, (-1, ops.shape(f)[-1]))
                for f in deepstack_features or []
            ]

        def next(prompt, cache, index):
            cache_update_index = index - 1
            rows = ops.shape(prompt)[0]
            prompt = ops.slice(prompt, [0, cache_update_index], [rows, 1])
            step_positions = ops.slice(
                beam_positions, [0, 0, cache_update_index], [rows, 3, 1]
            )
            # The sampler re-feeds the slots of the longer prompts in a
            # batch. Those keep their media features and DeepStack updates
            # instead of the plain token embedding. Only the media tokens
            # carry features, so look the slot up among them rather than
            # keeping dense `(batch, seq_len, hidden_dim)` tensors around.
            embeddings = updates = None
            if has_media:
                slot_in_prompt = ops.slice(
                    beam_prompt_mask, [0, cache_update_index], [rows, 1]
                )
                row_ids = ops.arange(rows, dtype="int32") // num_beams
                flat_slot = row_ids * max_length + cache_update_index
                embeddings = self.backbone.token_embedding(prompt)
                vision_mask = None
                vision_row = None
                for flat_indices, rows_tensor, is_vision in media_rows:
                    match = ops.equal(flat_indices, flat_slot[:, None])
                    in_media = ops.logical_and(
                        ops.any(match, axis=1, keepdims=True), slot_in_prompt
                    )[:, :, None]
                    # A slot in the prompt matches at most one media token,
                    # so gather that row. Padded indices only point at
                    # padding slots, which `slot_in_prompt` masks out.
                    row = ops.argmax(match, axis=1)

                    def media_feature(feature_rows):
                        feature = ops.take(feature_rows, row, axis=0)[
                            :, None, :
                        ]
                        # The media towers may run in a different dtype than
                        # the decoder.
                        return ops.cast(feature, self.compute_dtype)

                    feature = media_feature(rows_tensor)
                    embeddings = ops.where(in_media, feature, embeddings)
                    if is_vision:
                        vision_mask = in_media
                        vision_row = row
                if vision_mask is not None and deepstack_rows:

                    def deepstack_feature(feature_rows):
                        feature = ops.take(feature_rows, vision_row, axis=0)[
                            :, None, :
                        ]
                        return ops.cast(feature, self.compute_dtype)

                    updates = [
                        ops.where(vision_mask, deepstack_feature(feature), 0.0)
                        for feature in deepstack_rows
                    ]
            logits, hidden_states, cache = self.call_with_cache(
                prompt,
                cache,
                cache_update_index,
                position_ids=step_positions,
                embeddings=embeddings,
                deepstack_updates=updates,
            )
            return (
                ops.squeeze(logits, axis=1),
                ops.squeeze(hidden_states, axis=1),
                cache,
            )

        token_ids = self.sampler(
            next=next,
            prompt=token_ids,
            cache=cache,
            index=index,
            mask=padding_mask,
            stop_token_ids=stop_token_ids,
            hidden_states=hidden_states,
            model=self,
        )
        if stop_token_ids is not None:
            end_locations = any_equal(
                token_ids,
                stop_token_ids,
                ops.logical_not(padding_mask),
            )
            end_locations = ops.cast(end_locations, "int32")
            cumsum = ops.cast(ops.cumsum(end_locations, axis=-1), "int32")
            overflow = cumsum - end_locations
            padding_mask = ops.logical_not(ops.cast(overflow, "bool"))
        else:
            padding_mask = ops.ones_like(token_ids, dtype="bool")
        return {
            "token_ids": token_ids,
            "padding_mask": padding_mask,
        }
