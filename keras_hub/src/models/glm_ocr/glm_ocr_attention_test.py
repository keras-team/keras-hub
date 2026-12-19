import numpy as np

from keras_hub.src.models.glm_ocr.glm_ocr_attention import GlmOcrAttention
from keras_hub.src.models.glm_ocr.glm_ocr_attention import GlmOcrRotaryEmbedding
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


def _atol():
    return 5e-3 if running_on_gpu() else 1e-5


class GlmOcrAttentionTest(TestCase):
    def test_attention_basics(self):
        x = np.random.default_rng(42).normal(size=(2, 3, 12)).astype("float32")
        self.run_layer_test(
            cls=GlmOcrAttention,
            init_kwargs=dict(
                num_query_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                mrope_section=(2, 3, 3),
                dropout=0.1,
            ),
            input_data=x,
            expected_output_shape=x.shape,
            expected_num_trainable_weights=4,
            expected_num_non_trainable_variables=1,
        )

    def test_rotary_basics(self):
        self.run_layer_test(
            cls=GlmOcrRotaryEmbedding,
            init_kwargs=dict(mrope_section=(2, 3, 3), max_wavelength=1),
            input_data=np.ones((2, 3, 18), dtype="float32"),
            expected_output_shape=(2, 3, 18),
        )

    def test_rotary_pairs(self):
        rotary = GlmOcrRotaryEmbedding((2, 3, 3), max_wavelength=1)
        x = np.arange(1, 19, dtype="float32").reshape(1, 1, 18)
        positions = np.array([[[0], [1], [2]]], dtype="int32")
        angles = np.array([0, 0, 1, 1, 1, 2, 2, 2])
        even, odd = x[0, 0, :16:2], x[0, 0, 1:16:2]
        expected = np.concatenate(
            (
                even * np.cos(angles) - odd * np.sin(angles),
                odd * np.cos(angles) + even * np.sin(angles),
                x[0, 0, 16:],
            )
        )
        tables = rotary.compute_embeddings(positions)
        self.assertAllClose(
            rotary(x, rotary_embeddings=tables)[0, 0],
            expected,
            atol=_atol(),
        )

    def test_attention_rejects_layer_norm_epsilon(self):
        with self.assertRaisesRegex(ValueError, "layer_norm_epsilon"):
            GlmOcrAttention(
                2, 1, 16, mrope_section=(2, 3, 3), layer_norm_epsilon=1e-5
            )
