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
        super().setUp()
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

    @parameterized.named_parameters(
        ("multi_head", 12), ("grouped_query", 3), ("multi_query", 1)
    )
    def test_einsum_attention_matches_repeated_key_and_value(
        self, num_key_value_heads
    ):
        layer = LlamaAttention(
            num_query_heads=12, num_key_value_heads=num_key_value_heads
        )
        layer.build((2, 5, 48))
        rng = np.random.RandomState(0)
        query = rng.normal(size=(2, 5, 12, 4)).astype("float32")
        key = rng.normal(size=(2, 7, num_key_value_heads, 4)).astype("float32")
        value = rng.normal(size=key.shape).astype("float32")
        mask = rng.uniform(size=(2, 5, 7)) > 0.3
        mask[:, :, 0] = True

        with mock.patch(FUSED_GATE, return_value=False):
            output = layer._compute_attention(query, key, value, mask)

        groups = 12 // num_key_value_heads
        repeated_key = np.repeat(key, groups, axis=2)
        repeated_value = np.repeat(value, groups, axis=2)
        scores = np.einsum("bquh,bkuh->buqk", query, repeated_key) / 2.0
        scores = np.where(mask[:, None], scores, -np.inf)
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores = scores / scores.sum(axis=-1, keepdims=True)
        expected = np.einsum("buqk,bkuh->bquh", scores, repeated_value)
        self.assertAllClose(output, expected, atol=1e-5)

    def test_cache_update_writes_only_the_new_positions(self):
        layer = LlamaAttention(num_query_heads=4, num_key_value_heads=2)
        rng = np.random.RandomState(0)
        cache = rng.normal(size=(2, 2, 6, 2, 8)).astype("float32")
        mask = np.ones((2, 3, 6), "bool")
        inputs = self.x[:, 2:5]

        _, updated = layer(
            inputs, attention_mask=mask, cache=cache, cache_update_index=2
        )
        _, from_zeros = layer(
            inputs,
            attention_mask=mask,
            cache=ops.zeros(cache.shape),
            cache_update_index=2,
        )
        self.assertAllClose(updated[:, :, :2], cache[:, :, :2])
        self.assertAllClose(updated[:, :, 5:], cache[:, :, 5:])
        self.assertAllClose(updated[:, :, 2:5], from_zeros[:, :, 2:5])
        self.assertNotAllClose(updated[:, :, 2:5], cache[:, :, 2:5])

        _, reused = layer(inputs, attention_mask=mask, cache=updated)
        self.assertAllClose(reused, updated)
