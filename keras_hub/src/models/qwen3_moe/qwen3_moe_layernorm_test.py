import numpy as np

from keras_hub.src.models.qwen3_moe.qwen3_moe_layernorm import Qwen3MoeLayerNorm
from keras_hub.src.tests.test_case import TestCase


class Qwen3MoeLayerNormTest(TestCase):
    def test_head_dim_config_roundtrip_and_weight_loading(self):
        layer = Qwen3MoeLayerNorm(head_dim=8, epsilon=1e-5)
        # Attention layers build with the 3D shape of the hidden states.
        layer.build((None, None, 32))
        layer.set_weights([np.arange(1.0, 9.0)])

        restored = Qwen3MoeLayerNorm.from_config(layer.get_config())
        restored.build((None, None, 32))
        restored.set_weights(layer.get_weights())

        self.assertEqual(restored.head_dim, 8)
        self.assertEqual(restored.epsilon, 1e-5)
        inputs = np.random.uniform(size=(2, 3, 4, 8))
        self.assertAllClose(restored(inputs), layer(inputs))
