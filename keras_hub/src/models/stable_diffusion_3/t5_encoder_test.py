import numpy as np
from keras import ops

from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import gelu_approximate


class T5EncoderTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "vocabulary_size": 10,
            "num_layers": 2,
            "num_heads": 2,
            "hidden_dim": 8,
            "intermediate_dim": 16,
            "key_value_dim": 4,
            "dropout": 0.0,
            "activation": gelu_approximate,
            "tie_embedding_weights": True,
        }
        self.input_data = {
            "token_ids": np.array([[1, 2, 3, 0], [4, 5, 0, 0]], "int32"),
            "padding_mask": np.ones((2, 4), "int32"),
        }

    def test_call(self):
        # Builds on every backend, including torch.
        t5 = T5Encoder(**self.init_kwargs)
        outputs = t5(self.input_data)
        self.assertEqual(tuple(ops.shape(outputs)), (2, 4, 8))

    def test_serialization(self):
        self.run_serialization_test(T5Encoder(**self.init_kwargs))

    def test_dtype(self):
        t5 = T5Encoder(**self.init_kwargs, dtype="bfloat16")
        self.assertEqual(t5.dtype_policy.name, "bfloat16")
        self.assertEqual(t5.get_config()["dtype"]["config"]["name"], "bfloat16")
        for weight in t5.weights:
            self.assertEqual(weight.dtype, "bfloat16")
