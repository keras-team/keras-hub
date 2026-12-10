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

    1. Vision bidirectional attention applies to every layer (global included)
       and during cached prefill (when `output_length == input_length`).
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

        # Restrict causal mask to sliding window BEFORE OR-ing vision mask.
        # HF ordering: (causal AND sliding) OR vision_bidirec.
        if self.is_sliding_attention:
            causal_mask = self.attention._mask_sliding_window(
                causal_mask,
                cache_update_index=cache_update_index,
            )

        # Vision bidirectional attention in every layer, global included: HF
        # `Gemma4UnifiedModel.forward` passes `block_sequence_ids` to both the
        # full- and sliding-attention mask builders.
        if vision_mask is not None and self.use_vision_bidirectional_attention:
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

        if decoder_mask is not None:
            causal_mask = ops.minimum(decoder_mask, causal_mask)

        return causal_mask

    def _apply_dense_ffw(self, normalized_x):
        x1 = self.gating_ffw(normalized_x)
        x2 = self.gating_ffw_2(normalized_x)
        x = keras.activations.gelu(x1, approximate=True) * x2
        return self.ffw_linear(x)
