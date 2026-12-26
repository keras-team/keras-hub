import keras
import numpy as np
from keras import ops
from keras import random

from keras_hub.src.layers.modeling.sine_position_encoding import (
    SinePositionEncoding,
)
from keras_hub.src.tests.test_case import TestCase


class SinePositionEncodingTest(TestCase):
    def test_layer_behaviors(self):
        self.run_layer_test(
            cls=SinePositionEncoding,
            init_kwargs={
                "max_wavelength": 10000,
            },
            input_data=random.uniform(shape=(2, 4, 6)),
            expected_output_shape=(2, 4, 6),
        )

    def test_layer_behaviors_4d(self):
        self.run_layer_test(
            cls=SinePositionEncoding,
            init_kwargs={
                "max_wavelength": 10000,
            },
            input_data=random.uniform(shape=(1, 2, 4, 6)),
            expected_output_shape=(1, 2, 4, 6),
        )

    def _reference_encodings(self, positions, hidden_size):
        positions = np.asarray(positions, dtype="float64")[..., None]
        index = np.arange(hidden_size)
        timescales = (1 / 10000) ** (2 * (index // 2) / hidden_size)
        angles = positions * timescales
        return np.where(index % 2 == 0, np.sin(angles), np.cos(angles))

    def test_half_precision_matches_float64_reference(self):
        seq_length, hidden_size = 1024, 32
        expected = self._reference_encodings(np.arange(seq_length), hidden_size)
        for dtype in ("float16", "bfloat16"):
            layer = SinePositionEncoding(dtype=dtype)
            inputs = ops.zeros((1, seq_length, hidden_size), dtype=dtype)
            outputs = ops.convert_to_numpy(ops.cast(layer(inputs), "float32"))[
                0
            ]
            self.assertAllClose(outputs, expected, atol=1e-2)

    def test_half_precision_start_index(self):
        seq_length, hidden_size, start_index = 4, 32, 1001
        expected = self._reference_encodings(
            np.arange(seq_length) + start_index, hidden_size
        )
        for dtype in ("float16", "bfloat16"):
            layer = SinePositionEncoding(dtype=dtype)
            inputs = ops.zeros((1, seq_length, hidden_size), dtype=dtype)
            outputs = layer(inputs, start_index=start_index)
            outputs = ops.convert_to_numpy(ops.cast(outputs, "float32"))[0]
            self.assertAllClose(outputs, expected, atol=1e-2)

    def test_half_precision_positions(self):
        seq_length, hidden_size = 4, 32
        positions = np.array([[1001, 1002, 1003, 1004]])
        expected = self._reference_encodings(positions, hidden_size)
        for dtype in ("float16", "bfloat16"):
            for positions_dtype in ("int32", "float32"):
                layer = SinePositionEncoding(dtype=dtype)
                inputs = ops.zeros((1, seq_length, hidden_size), dtype=dtype)
                outputs = layer(
                    inputs, positions=positions.astype(positions_dtype)
                )
                outputs = ops.convert_to_numpy(ops.cast(outputs, "float32"))
                self.assertAllClose(outputs, expected, atol=1e-2)

    def test_large_start_index_float32(self):
        seq_length, hidden_size = 4, 32
        expected = self._reference_encodings(
            np.arange(seq_length) + 100000, hidden_size
        )
        layer = SinePositionEncoding(dtype="float32")
        inputs = ops.zeros((1, seq_length, hidden_size))
        outputs = ops.convert_to_numpy(layer(inputs, start_index=100000))[0]
        self.assertAllClose(outputs, expected, atol=1e-2)

    def test_static_layer_output_shape(self):
        pos_encoding = SinePositionEncoding()
        seq_length = 100
        hidden_size = 32
        inputs = keras.Input(shape=(seq_length, hidden_size))
        outputs = pos_encoding(inputs)

        # When using static positional encoding shapes, the output is expected
        # to be the same as the input shape in all dimensions.
        expected_output_shape = (None, seq_length, hidden_size)
        self.assertEqual(expected_output_shape, outputs.shape)

    def test_dynamic_layer_output_shape(self):
        pos_encoding = SinePositionEncoding()
        hidden_size = 32
        inputs = keras.Input(shape=(None, hidden_size))
        outputs = pos_encoding(inputs)

        # When using dynamic positional encoding shapes, the output is expected
        # to be the same as the input shape in all dimensions but may be None.
        expected_output_shape = (None, None, hidden_size)
        self.assertEqual(expected_output_shape, outputs.shape)

    # do multi dimension before sequence length
    def test_multi_dimension_layer_output_shape(self):
        pos_encoding = SinePositionEncoding()
        seq_length = 100
        hidden_size = 32
        inputs = keras.Input(shape=(None, seq_length, hidden_size))
        outputs = pos_encoding(inputs)

        # When using multiple dimensions before sequence length, the output is
        # expected to be the same as the input shape in all dimensions.
        expected_output_shape = (None, None, seq_length, hidden_size)
        self.assertEqual(expected_output_shape, outputs.shape)

    def test_output_correct_values(self):
        pos_encoding = SinePositionEncoding()
        model = keras.Sequential(
            [
                keras.Input(shape=(4, 6)),
                pos_encoding,
            ]
        )
        input = random.uniform(shape=[1, 4, 6])
        output = model(input)

        # comapre position encoding values for position 0 and 3
        expected_0 = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        expected_3 = [0.14112, -0.98999, 0.13879, 0.99032, 0.00646, 0.99997]
        self.assertAllClose(output[0, 0, :], expected_0, atol=0.01, rtol=0.01)
        self.assertAllClose(output[0, 3, :], expected_3, atol=0.01, rtol=0.01)

    def test_start_index(self):
        batch_size, seq_length, feature_size = 2, 3, 4
        layer = SinePositionEncoding()
        data = random.uniform(shape=(batch_size, seq_length, feature_size))
        full_output = layer(data)
        sequential_output = ops.zeros((batch_size, seq_length, feature_size))
        for i in range(seq_length):
            parial_output = layer(data[:, i : i + 1, :], start_index=i)
            sequential_output = ops.slice_update(
                sequential_output, (0, i, 0), parial_output
            )
        self.assertAllClose(full_output, sequential_output)

    def test_positions(self):
        batch_size, seq_length, feature_size = 2, 2, 4
        data = random.uniform(shape=(batch_size, seq_length, feature_size))
        positions = ops.array([[0, 1], [1, 0]])

        layer = SinePositionEncoding()
        output = layer(data, positions=positions)

        pos_0 = [0.0, 1.0, 0.0, 1.0]
        pos_1 = [0.84147, 0.54030, 0.009999, 0.99995]
        expected = [[pos_0, pos_1], [pos_1, pos_0]]
        self.assertAllClose(expected, output, rtol=1e-5, atol=1e-5)
