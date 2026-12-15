import keras
import numpy as np
import pytest

from keras_hub.src.metrics.edit_distance import EditDistance
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


@pytest.mark.requires_tf
class EditDistanceTest(TestCase):
    def test_initialization(self):
        edit_distance = EditDistance()
        result = edit_distance.result()

        self.assertEqual(result, 0.0)

    def test_1d_list_input_normalize(self):
        edit_distance = EditDistance()
        y_true = "the tiny little cat was found under the big funny bed".split()
        y_pred = "the cat was found under the bed".split()

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.364, delta=1e-3)

    def test_2d_list_input_normalize(self):
        edit_distance = EditDistance()
        y_true = [
            "the tiny little cat was found under the big funny bed".split(),
            "it is sunny today".split(),
        ]
        y_pred = [
            "the cat was found under the bed".split(),
            "it is sunny but with a hint of cloud cover".split(),
        ]

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.733, delta=1e-3)

    def test_1d_list_input_normalize_false(self):
        edit_distance = EditDistance(normalize=False)
        y_true = "the tiny little cat was found under the big funny bed".split()
        y_pred = "the cat was found under the bed".split()

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 4.0, delta=1e-3)

    def test_2d_list_input_normalize_false(self):
        edit_distance = EditDistance(normalize=False)
        y_true = [
            "the tiny little cat was found under the big funny bed".split(),
            "it is sunny today".split(),
        ]
        y_pred = [
            "the cat was found under the bed".split(),
            "it is sunny but with a hint of cloud cover".split(),
        ]

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 5.5, delta=1e-3)

    def test_tensor_input(self):
        edit_distance = EditDistance()
        y_true = tf.strings.split(
            [
                "the tiny little cat was found under the big funny bed",
                "it is sunny today",
            ]
        )
        y_pred = tf.strings.split(
            [
                "the cat was found under the bed",
                "it is sunny but with a hint of cloud cover",
            ]
        )

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.733, delta=1e-3)

    def test_dense_tensor_input(self):
        edit_distance = EditDistance()
        y_true = tf.constant([[1, 2], [3, 4]])
        y_pred = tf.constant([[1, 2], [3, 5]])

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.25, delta=1e-3)

    @pytest.mark.tf_only  # string model output only applies to tf.
    def test_model_compile_normalize(self):
        inputs = keras.Input(shape=(None,), dtype="string")
        outputs = keras.layers.Identity()(inputs)
        model = keras.Model(inputs, outputs)

        model.compile(metrics=[EditDistance()])

        y_pred = x = tf.strings.split(["the cat was found under the bed"])
        y = tf.strings.split(
            ["the tiny little cat was found under the big funny bed"]
        )

        output = model.compute_metrics(x, y, y_pred, sample_weight=None)
        self.assertAlmostEqual(output["edit_distance"], 0.364, delta=1e-3)

    @pytest.mark.tf_only  # string model output only applies to tf.
    def test_model_compile_normalize_false(self):
        inputs = keras.Input(shape=(None,), dtype="string")
        outputs = keras.layers.Identity()(inputs)
        model = keras.Model(inputs, outputs)

        model.compile(metrics=[EditDistance(normalize=False)])

        y_pred = x = tf.strings.split(["the cat was found under the bed"])
        y = tf.strings.split(
            ["the tiny little cat was found under the big funny bed"]
        )

        output = model.compute_metrics(x, y, y_pred, sample_weight=None)
        self.assertAlmostEqual(output["edit_distance"], 4.0, delta=1e-3)

    def test_rank_1_tensor_input_normalize(self):
        edit_distance = EditDistance()
        y_true = tf.strings.split(
            "the tiny little cat was found under the big funny bed"
        )
        y_pred = tf.strings.split("the cat was found under the bed")

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.364, delta=1e-3)

    def test_reset_state_normalize(self):
        edit_distance = EditDistance()
        y_true = [
            "the tiny little cat was found under the big funny bed".split(),
            "it is sunny today".split(),
        ]
        y_pred = [
            "the cat was found under the bed".split(),
            "it is sunny but with a hint of cloud cover".split(),
        ]

        edit_distance.update_state(y_true, y_pred)
        edit_distance_val = edit_distance.result()
        self.assertNotEqual(edit_distance_val, 0.0)

        edit_distance.reset_state()
        edit_distance_val = edit_distance.result()
        self.assertEqual(edit_distance_val, 0.0)

    def test_update_state_normalize(self):
        edit_distance = EditDistance()
        y_true_1 = [
            "the tiny little cat was found under the big funny bed".split(),
            "it is sunny today".split(),
        ]
        y_pred_1 = [
            "the cat was found under the bed".split(),
            "it is sunny but with a hint of cloud cover".split(),
        ]

        edit_distance.update_state(y_true_1, y_pred_1)
        edit_distance_val = edit_distance.result()
        self.assertAlmostEqual(edit_distance_val, 0.733, delta=1e-3)

        y_true_2 = tf.strings.split(["what is your favourite show"])
        y_pred_2 = tf.strings.split(["my favourite show is silicon valley"])

        edit_distance.update_state(y_true_2, y_pred_2)
        edit_distance_val = edit_distance.result()
        self.assertAlmostEqual(edit_distance_val, 0.85, delta=1e-3)

    def test_update_state_normalize_false(self):
        edit_distance = EditDistance(normalize=False)
        y_true_1 = [
            "the tiny little cat was found under the big funny bed".split(),
            "it is sunny today".split(),
        ]
        y_pred_1 = [
            "the cat was found under the bed".split(),
            "it is sunny but with a hint of cloud cover".split(),
        ]

        edit_distance.update_state(y_true_1, y_pred_1)
        edit_distance_val = edit_distance.result()
        self.assertAlmostEqual(edit_distance_val, 5.5, delta=1e-3)

        y_true_2 = tf.strings.split(["what is your favourite show"])
        y_pred_2 = tf.strings.split(["my favourite show is silicon valley"])

        edit_distance.update_state(y_true_2, y_pred_2)
        edit_distance_val = edit_distance.result()
        self.assertAlmostEqual(edit_distance_val, 5.667, delta=1e-3)

    def test_zero_is_a_real_token(self):
        # `tf.sparse.from_dense` dropped zeros, so a padded token id was
        # invisible to the metric.
        edit_distance = EditDistance(normalize=False)
        edit_distance_val = edit_distance([[1, 2, 0]], [[1, 2]])
        self.assertAlmostEqual(edit_distance_val, 1.0, delta=1e-3)

    def test_empty_string_is_a_real_token(self):
        edit_distance = EditDistance(normalize=False)
        edit_distance_val = edit_distance([["a", "", "b"]], [["a", "b"]])
        self.assertAlmostEqual(edit_distance_val, 1.0, delta=1e-3)

    def test_numpy_input(self):
        edit_distance = EditDistance()
        y_true = np.array([[1, 2], [3, 4]])
        y_pred = np.array([[1, 2], [3, 5]])

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.25, delta=1e-3)

    def test_backend_tensor_input(self):
        edit_distance = EditDistance()
        y_true = keras.ops.convert_to_tensor([[1, 2], [3, 4]])
        y_pred = keras.ops.convert_to_tensor([[1, 2], [3, 5]])

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.25, delta=1e-3)

    def test_list_of_per_sample_tensors_input(self):
        edit_distance = EditDistance()
        y_true = [np.array([1, 2]), tf.constant([3, 4])]
        y_pred = [np.array([1, 2]), tf.constant([3, 5])]

        edit_distance_val = edit_distance(y_true, y_pred)
        self.assertAlmostEqual(edit_distance_val, 0.25, delta=1e-3)

    def test_rank_3_input_raises(self):
        edit_distance = EditDistance()
        with self.assertRaisesRegex(ValueError, "must be of rank 1 or 2"):
            edit_distance([[[1, 2]]], [[[1, 2]]])

    def test_batch_size_mismatch_raises(self):
        edit_distance = EditDistance()
        with self.assertRaisesRegex(ValueError, "same number of samples"):
            edit_distance([[1, 2], [3, 4]], [[1, 2]])

    def test_get_config(self):
        rouge = EditDistance(
            normalize=False,
            dtype="float32",
            name="edit_distance_test",
        )

        config = rouge.get_config()
        expected_config_subset = {
            "normalize": False,
        }
        self.assertEqual(config, {**config, **expected_config_subset})
