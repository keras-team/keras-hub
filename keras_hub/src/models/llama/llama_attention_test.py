from unittest import mock

import keras
import numpy as np
from absl.testing import parameterized
from keras import ops

from keras_hub.src.layers.modeling.transformer_layer_utils import (
    compute_causal_mask,
)
from keras_hub.src.models.llama.llama_attention import LlamaAttention
from keras_hub.src.tests.test_case import TestCase

FUSED_GATE = (
    "keras_hub.src.models.llama.llama_attention.fused_attention_op_available"
)


class LlamaAttentionTest(TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.x = rng.normal(size=(2, 6, 32)).astype("float32")
        # The second sequence has one padded position at the end.
        padding_mask = np.ones((2, 6), "bool")
        padding_mask[1, -1] = False
        causal_mask = np.tril(np.ones((6, 6), "bool"))
        self.mask = causal_mask[None] & padding_mask[:, None, :]

    @parameterized.named_parameters(
        ("multi_head", 4), ("grouped_query", 2), ("multi_query", 1)
    )
    def test_fused_and_einsum_attention_match(self, num_key_value_heads):
        if keras.config.backend() not in ("jax", "torch"):
            self.skipTest("The fused path only runs on JAX and PyTorch.")
        layer = LlamaAttention(
            num_query_heads=4, num_key_value_heads=num_key_value_heads
        )
        with mock.patch(FUSED_GATE, return_value=True):
            fused = layer(self.x, attention_mask=self.mask)
        with mock.patch(FUSED_GATE, return_value=False):
            einsum = layer(self.x, attention_mask=self.mask)
        self.assertAllClose(fused, einsum, atol=1e-5)

    @parameterized.named_parameters(
        ("multi_head", 4), ("grouped_query", 2), ("multi_query", 1)
    )
    def test_cached_decoding_matches_uncached_forward_pass(
        self, num_key_value_heads
    ):
        layer = LlamaAttention(
            num_query_heads=4, num_key_value_heads=num_key_value_heads
        )
        causal_mask = np.tril(np.ones((6, 6), "bool"))[None]
        causal_mask = np.repeat(causal_mask, 2, axis=0)
        expected = layer(self.x, attention_mask=causal_mask)

        head_dim = 32 // 4
        cache = ops.zeros((2, 2, 6, num_key_value_heads, head_dim))
        outputs = []
        for i in range(6):
            mask = compute_causal_mask(2, 6, 1, i)
            output, cache = layer(
                self.x[:, i : i + 1],
                attention_mask=mask,
                cache=cache,
                cache_update_index=i,
            )
            outputs.append(output)
        self.assertAllClose(
            ops.concatenate(outputs, axis=1), expected, atol=1e-5
        )
