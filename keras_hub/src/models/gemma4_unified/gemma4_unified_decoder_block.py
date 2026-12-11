import keras
from keras import ops

from keras_hub.src.layers.modeling.transformer_layer_utils import (
    compute_causal_mask,
)
from keras_hub.src.layers.modeling.transformer_layer_utils import (
    merge_padding_and_attention_mask,
)
from keras_hub.src.models.gemma4.gemma4_decoder_block import (
    Gemma4TextDecoderBlock,
)


class Gemma4UnifiedTextDecoderBlock(Gemma4TextDecoderBlock):
    """Transformer decoder layer for Gemma4 Unified (encoder-free) model.

    Subclasses `Gemma4TextDecoderBlock` with two unified-model differences:

    1. Attention masks follow HF `create_masks_for_vision_model`: global
       layers are purely causal; local layers OR the same-image
       bidirectional overlay into the causal mask and then apply a one-sided
       sliding window. The overlay is kept during cached prefill (when
       `output_length == input_length`) and dropped on decode steps.
    2. Dense FFW calls the `EinsumDense` sublayers directly so quantization
       (e.g. `int8`) applies per-channel scales.
    """

    def __init__(
        self,
        *args,
        enable_moe_block=False,
        num_experts=None,
        expert_intermediate_dim=None,
        **kwargs,
    ):
        if enable_moe_block:
            if num_experts is None:
                raise ValueError(
                    "`num_experts` must be set when `enable_moe_block=True`."
                )
            if expert_intermediate_dim is None:
                raise ValueError(
                    "`expert_intermediate_dim` must be set when "
                    "`enable_moe_block=True`."
                )
        super().__init__(
            *args,
            enable_moe_block=enable_moe_block,
            num_experts=num_experts,
            expert_intermediate_dim=expert_intermediate_dim,
            **kwargs,
        )

    def _compute_attention_mask(
        self,
        x,
        padding_mask,
        vision_mask,
        cache,
        cache_update_index,
    ):
        decoder_mask = merge_padding_and_attention_mask(
            inputs=x, padding_mask=padding_mask, attention_mask=None
        )

        batch_size = ops.shape(x)[0]
        input_length = output_length = ops.shape(x)[1]
        if cache is not None:
            input_length = ops.shape(cache)[2]

        if self.use_bidirectional_attention:
            if decoder_mask is None:
                return None
            mask_1 = decoder_mask
            mask_2 = ops.transpose(mask_1, (0, 2, 1))
            return mask_1 * mask_2

        causal_mask = compute_causal_mask(
            batch_size=batch_size,
            input_length=input_length,
            output_length=output_length,
            cache_index=cache_update_index,
        )

        # HF `create_masks_for_vision_model`: global (full-attention) layers
        # stay purely causal. Local layers OR the same-image bidirectional
        # overlay into the causal mask first and apply the sliding window
        # after, i.e. AND(sliding_window, OR(causal, blockwise)).
        if (
            vision_mask is not None
            and self.use_vision_bidirectional_attention
            and not self.is_global_attention
        ):
            overlay = self._compute_image_bidirectional_attention_mask(
                vision_mask
            )
            if cache is not None:
                # Generate prefill (query spans the whole cache) keeps the
                # overlay; decode and `verify_next` windows stay causal.
                overlay = ops.pad(
                    overlay,
                    [(0, 0), (0, 0), (0, input_length - output_length)],
                    constant_values=0,
                )
                overlay = ops.logical_and(
                    overlay, ops.equal(output_length, input_length)
                )
            causal_mask = ops.logical_or(causal_mask, overlay)

        if self.is_sliding_attention:
            causal_mask = ops.logical_and(
                causal_mask,
                self._sliding_lower_bound(
                    output_length, input_length, cache_update_index
                ),
            )

        if decoder_mask is not None:
            causal_mask = ops.minimum(decoder_mask, causal_mask)

        return causal_mask

    def _sliding_lower_bound(
        self, output_length, input_length, cache_update_index
    ):
        """One-sided sliding window: key `k` is visible to query `q` iff
        `k > q - sliding_window_size` (HF `sliding_window_overlay`).

        Unlike `Gemma4Attention._mask_sliding_window` there is no upper bound,
        so a query may still see a later same-image key at any distance.
        """
        q_abs = ops.arange(output_length, dtype="float32") + ops.cast(
            cache_update_index, "float32"
        )
        k_abs = ops.arange(input_length, dtype="float32")
        window = ops.expand_dims(k_abs, axis=0) > (
            ops.expand_dims(q_abs, axis=1)
            - ops.cast(self.sliding_window_size, "float32")
        )
        return ops.expand_dims(window, axis=0)

    def _apply_dense_ffw(self, normalized_x):
        x1 = self.gating_ffw(normalized_x)
        x2 = self.gating_ffw_2(normalized_x)
        x = keras.activations.gelu(x1, approximate=True) * x2
        return self.ffw_linear(x)
