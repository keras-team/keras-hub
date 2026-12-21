from unittest import mock

import grain
import numpy as np
import pytest
from absl.testing import parameterized
from keras import config
from keras import ops
from keras import tree

from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils import tensor_utils
from keras_hub.src.utils.tensor_utils import any_equal
from keras_hub.src.utils.tensor_utils import ascii_lower_python_strings
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import canonicalize_python_token_inputs
from keras_hub.src.utils.tensor_utils import casefold_utf8
from keras_hub.src.utils.tensor_utils import convert_preprocessing_inputs
from keras_hub.src.utils.tensor_utils import convert_preprocessing_numeric
from keras_hub.src.utils.tensor_utils import convert_preprocessing_outputs
from keras_hub.src.utils.tensor_utils import convert_preprocessing_outputs_grain
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import convert_to_ragged_batch
from keras_hub.src.utils.tensor_utils import get_decode_errors_name
from keras_hub.src.utils.tensor_utils import in_grain_data_pipeline
from keras_hub.src.utils.tensor_utils import is_float_dtype
from keras_hub.src.utils.tensor_utils import is_tensor_type
from keras_hub.src.utils.tensor_utils import no_convert_scope
from keras_hub.src.utils.tensor_utils import prepare_python_text_inputs
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import restore_outer_shape
from keras_hub.src.utils.tensor_utils import strip_to_ragged
from keras_hub.src.utils.tensor_utils import strip_to_ragged_python
from keras_hub.src.utils.tensor_utils import target_gather
from keras_hub.src.utils.tensor_utils import tensor_to_list
from keras_hub.src.utils.tensor_utils import tf


@pytest.mark.requires_tf
class ConvertHelpers(TestCase):
    def test_basics(self):
        inputs = [1, 2, 3]
        # Convert to tf.
        outputs = convert_preprocessing_inputs(inputs)
        self.assertAllEqual(outputs, ops.array(inputs))
        # Convert from tf.
        outputs = convert_preprocessing_outputs(outputs)
        self.assertTrue(is_tensor_type(outputs))
        self.assertAllEqual(outputs, inputs)

    def test_strings(self):
        inputs = ["one", "two"]
        # Convert to tf.
        outputs = convert_preprocessing_inputs(inputs)
        self.assertIsInstance(outputs, tf.Tensor)
        self.assertAllEqual(outputs, tf.constant(inputs))
        # Convert from tf.
        outputs = convert_preprocessing_outputs(outputs)
        self.assertIsInstance(outputs, list)
        self.assertEqual(outputs, inputs)

    def test_bytestrings(self):
        inputs = ["one".encode("utf-8"), "two".encode("utf-8")]
        # Convert to tf.
        outputs = convert_preprocessing_inputs(inputs)
        self.assertIsInstance(outputs, tf.Tensor)
        self.assertAllEqual(outputs, tf.constant(inputs))
        # Convert from tf.
        outputs = convert_preprocessing_outputs(outputs)
        self.assertIsInstance(outputs, list)
        self.assertEqual(outputs, [x.decode("utf-8") for x in inputs])

    def test_ragged(self):
        inputs = [np.ones((1, 3)), np.ones((1, 2))]
        # Convert to tf.
        outputs = convert_preprocessing_inputs(inputs)
        self.assertIsInstance(outputs, tf.RaggedTensor)
        print(outputs, inputs)
        self.assertAllEqual(outputs, tf.ragged.constant(inputs))
        # Convert from tf.
        outputs = convert_preprocessing_outputs(outputs)
        self.assertIsInstance(outputs, list)
        self.assertEqual(outputs, [[[1, 1, 1]], [[1, 1]]])

    def test_composite(self):
        inputs = (
            {
                "text": ["one", "two"],
                "images": [np.ones((4, 4, 3)), np.ones((2, 2, 3))],
                "ragged_ints": [[1, 2], [2, 3, 4]],
            },
            np.array([1, 2]),
            [3, 4],
        )

        outputs = convert_preprocessing_inputs(inputs)
        self.assertIsInstance(outputs[0]["text"], tf.Tensor)
        self.assertIsInstance(outputs[0]["images"], tf.RaggedTensor)
        self.assertIsInstance(outputs[0]["ragged_ints"], tf.RaggedTensor)
        self.assertTrue(is_tensor_type(outputs[1]))
        self.assertTrue(is_tensor_type(outputs[2]))

        outputs = convert_preprocessing_outputs(outputs)
        self.assertIsInstance(outputs[0]["text"], list)
        self.assertIsInstance(outputs[0]["images"], list)
        self.assertIsInstance(outputs[0]["ragged_ints"], list)
        self.assertTrue(is_tensor_type(outputs[1]))
        self.assertTrue(is_tensor_type(outputs[2]))

    def test_python_native_outputs(self):
        inputs = "hello world"
        outputs = convert_preprocessing_outputs(inputs)
        self.assertEqual(outputs, "hello world")
        self.assertIsInstance(outputs, str)
        inputs = ["hello", "world"]
        outputs = convert_preprocessing_outputs(inputs)
        self.assertEqual(outputs, ["hello", "world"])
        self.assertIsInstance(outputs, list)

        def to_list(x):
            return ops.convert_to_numpy(x).tolist() if is_tensor_type(x) else x

        outputs = tree.flatten(tree.map_structure(to_list, outputs))
        inputs = tree.flatten(tree.map_structure(to_list, inputs))
        self.assertAllEqual(outputs, inputs)

    def test_placement(self):
        # Make sure we always place preprocessing on the CPU on all backends.
        @preprocessing_function
        def test(self, inputs):
            for x in inputs:
                if isinstance(x, tf.Tensor):
                    self.assertTrue("CPU" in x.device)
                    self.assertFalse("GPU" in x.device)
            return inputs

        test(self, ([1, 2, 3], ["foo", "bar"], "foo"))


class GrainOutputsTest(TestCase):
    """Preprocessing outputs inside a Grain pipeline must be NumPy/lists.

    Grain pickles elements across worker processes, so backend tensors are
    never returned from a Grain `map`.
    """

    def assertNumpyOutputs(self, x):
        for leaf in tree.flatten(x):
            self.assertNotIsInstance(leaf, tf.Tensor)
            self.assertNotIsInstance(leaf, tf.RaggedTensor)
            if not isinstance(leaf, (str, bytes, int, float, bool)):
                self.assertIsInstance(leaf, np.ndarray)

    def run_grain(self, fn, elements):
        return list(grain.MapDataset.source(elements).map(fn))

    def test_in_grain_data_pipeline_detection(self):
        seen = []
        self.assertFalse(in_grain_data_pipeline())
        self.run_grain(lambda x: seen.append(in_grain_data_pipeline()), [0])
        self.assertEqual(seen, [True])
        self.assertFalse(in_grain_data_pipeline())

    @pytest.mark.requires_tf
    def test_convert_preprocessing_outputs_grain(self):
        inputs = {
            "dense": tf.constant([[1, 2], [3, 4]]),
            "ragged": tf.ragged.constant([[1, 2, 3], [4]]),
            "strings": tf.constant(["one", "two"]),
            "backend": ops.ones((2, 2)),
            "numpy": np.zeros((2,)),
            "scalar_string": "hi",
            "python_list": [1, 2],
            "none": None,
        }
        outputs = convert_preprocessing_outputs_grain(inputs)
        self.assertIsInstance(outputs["dense"], np.ndarray)
        self.assertAllEqual(outputs["dense"], [[1, 2], [3, 4]])
        self.assertEqual(outputs["ragged"], [[1, 2, 3], [4]])
        self.assertEqual(outputs["strings"], ["one", "two"])
        self.assertIsInstance(outputs["backend"], np.ndarray)
        self.assertIsInstance(outputs["numpy"], np.ndarray)
        self.assertEqual(outputs["scalar_string"], "hi")
        self.assertEqual(outputs["python_list"], [1, 2])
        self.assertIsNone(outputs["none"])

    @pytest.mark.requires_tf
    def test_convert_preprocessing_outputs_in_grain(self):
        # Outside grain: backend tensors.
        outputs = convert_preprocessing_outputs(tf.constant([1, 2, 3]))
        self.assertTrue(is_tensor_type(outputs))
        self.assertNotIsInstance(outputs, np.ndarray)
        # Inside grain: numpy.
        (outputs,) = self.run_grain(
            lambda x: convert_preprocessing_outputs(tf.constant(x)),
            [[1, 2, 3]],
        )
        self.assertIsInstance(outputs, np.ndarray)
        self.assertAllEqual(outputs, [1, 2, 3])
        # Ragged and string outputs stay python lists.
        (outputs,) = self.run_grain(
            lambda x: convert_preprocessing_outputs(
                (tf.ragged.constant(x), tf.constant(["a", "b"]))
            ),
            [[[1, 2], [3]]],
        )
        self.assertEqual(outputs, ([[1, 2], [3]], ["a", "b"]))

    def test_convert_preprocessing_numeric(self):
        native = ops.ones((2,), dtype="float32")
        with mock.patch.object(
            tensor_utils,
            "convert_preprocessing_inputs",
            side_effect=AssertionError("Legacy numeric conversion"),
        ):
            result = convert_preprocessing_numeric(native)
        self.assertIs(result, native)
        self.assertDTypeEqual(result, "float32")
        self.assertAllEqual(result, [1.0, 1.0])

        # Grain must observe the same precision and values as eager calls.
        for value in (
            [0.5],
            [1],
            np.array([0.5], dtype="float64"),
            np.array([3], dtype="int64"),
            ops.convert_to_tensor([3], dtype="int64"),
        ):
            eager = convert_preprocessing_numeric(value)
            (mapped,) = self.run_grain(convert_preprocessing_numeric, [value])
            self.assertTrue(ops.is_tensor(eager))
            assert_grain_safe_types(mapped)
            self.assertIsInstance(mapped, np.ndarray)
            self.assertEqual(mapped.dtype, ops.convert_to_numpy(eager).dtype)
            self.assertAllEqual(mapped, eager)
        self.assertDTypeEqual(convert_preprocessing_numeric([1]), "int32")

        for scalar, dtype in (
            (np.int32(1), "int32"),
            (np.float32(1.5), "float32"),
        ):
            eager = convert_preprocessing_numeric(scalar)
            (mapped,) = self.run_grain(convert_preprocessing_numeric, [scalar])
            self.assertTrue(ops.is_tensor(eager))
            self.assertEqual(tuple(eager.shape), ())
            self.assertDTypeEqual(eager, dtype)
            assert_grain_safe_types(mapped)
            self.assertIsInstance(mapped, (np.ndarray, np.generic))
            self.assertEqual(np.asarray(mapped).shape, ())
            self.assertDTypeEqual(mapped, dtype)
            self.assertAllEqual(mapped, scalar)

        self.assertIsNone(convert_preprocessing_numeric(None))
        for passthrough in (1, 2.0, "hi"):
            self.assertEqual(
                convert_preprocessing_numeric(passthrough), passthrough
            )
            (mapped,) = self.run_grain(
                convert_preprocessing_numeric, [passthrough]
            )
            assert_grain_safe_types(mapped)
            self.assertEqual(mapped, passthrough)

        # Dense tensor lists stack eagerly and on CPU (never GPU) in Grain.
        stack_devices = []
        orig_stack = ops.stack

        def watch_stack(values, *args, **kwargs):
            out = orig_stack(values, *args, **kwargs)
            device = getattr(out, "device", None)
            if device is not None:
                stack_devices.append(
                    str(device() if callable(device) else device)
                )
            return out

        for rows, expected in (
            ([ops.array([1]), ops.array([2])], [[1], [2]]),
            (
                [[ops.array(1), ops.array(2)], [ops.array(3), ops.array(4)]],
                [[1, 2], [3, 4]],
            ),
        ):
            stacked = convert_preprocessing_numeric(rows)
            self.assertTrue(ops.is_tensor(stacked))
            self.assertAllEqual(stacked, expected)
            with mock.patch.object(ops, "stack", side_effect=watch_stack):
                (mapped,) = self.run_grain(
                    convert_preprocessing_numeric, [rows]
                )
            assert_grain_safe_types(mapped)
            self.assertIsInstance(mapped, np.ndarray)
            self.assertAllEqual(mapped, expected)
        self.assertTrue(stack_devices)
        for dev in stack_devices:
            self.assertNotIn("cuda", dev.lower())
            self.assertNotIn("gpu", dev.lower())

        # Ragged and mixed containers stay safe eagerly and Grain-safe in Grain.
        ragged_tensors = [ops.array([1]), ops.array([2, 3])]
        for non_dense in (
            ragged_tensors,
            [ops.array([1]), None],
            [[], [ops.array(2)]],
            [ops.array(1), "hello"],
            [{"a": ops.array(1)}, {"a": ops.array(2)}],
        ):
            eager = convert_preprocessing_numeric(non_dense)
            (mapped,) = self.run_grain(
                convert_preprocessing_numeric, [non_dense]
            )
            assert_grain_safe_types(mapped)
            self.assertLen(eager, len(non_dense))
            self.assertLen(mapped, len(non_dense))
            if non_dense is ragged_tensors:
                self.assertAllEqual(mapped[0], [1])
                self.assertAllEqual(mapped[1], [2, 3])
        # Unorderable dict keys must not hit keras.tree key sorting.
        mixed_keys = [{1: "a", "b": 2}]
        self.assertTrue(convert_preprocessing_numeric(mixed_keys) == mixed_keys)
        with mock.patch.object(
            tensor_utils, "in_grain_data_pipeline", return_value=True
        ):
            self.assertTrue(
                convert_preprocessing_numeric(mixed_keys) == mixed_keys
            )

        nested = ({"labels": [[1, 2], [3, 4]]}, None, [[1], [2, 3]])
        labels, weights, ragged = convert_preprocessing_numeric(nested)
        self.assertDTypeEqual(labels["labels"], "int32")
        self.assertAllEqual(labels, nested[0])
        self.assertIsNone(weights)
        self.assertTrue(all(isinstance(row, list) for row in ragged))
        self.assertEqual(ragged, nested[2])
        (mapped_nested,) = self.run_grain(
            convert_preprocessing_numeric, [nested]
        )
        assert_grain_safe_types(mapped_nested)
        self.assertEqual(mapped_nested[2], nested[2])
        with no_convert_scope():
            self.assertIs(convert_preprocessing_numeric(nested), nested)

        if tf is not None:
            for value, expected in (
                (tf.constant([1, 2]), [1, 2]),
                ([tf.constant([1]), tf.constant([2])], [[1], [2]]),
            ):
                eager = convert_preprocessing_numeric(value)
                (mapped,) = self.run_grain(
                    convert_preprocessing_numeric, [value]
                )
                self.assertTrue(ops.is_tensor(eager))
                assert_grain_safe_types(mapped)
                self.assertAllEqual(eager, expected)
                self.assertAllEqual(mapped, expected)
            for value, expected in (
                (tf.constant("a"), "a"),
                ([tf.constant("a"), tf.constant("b")], ["a", "b"]),
                (tf.ragged.constant([[1], [2, 3]]), [[1], [2, 3]]),
            ):
                self.assertEqual(convert_preprocessing_numeric(value), expected)
                (mapped,) = self.run_grain(
                    convert_preprocessing_numeric, [value]
                )
                assert_grain_safe_types(mapped)
                self.assertEqual(mapped, expected)

    def test_convert_preprocessing_outputs_python_in_grain(self):
        # Outside grain: backend tensors.
        outputs = convert_preprocessing_outputs_python(np.array([1, 2, 3]))
        self.assertTrue(is_tensor_type(outputs))
        self.assertNotIsInstance(outputs, np.ndarray)
        # Inside grain: numpy, lists stay lists.
        (outputs,) = self.run_grain(
            lambda x: convert_preprocessing_outputs_python(
                (np.array(x), ops.array(x), [[1], [2, 3]], "hi")
            ),
            [[1, 2, 3]],
        )
        self.assertIsInstance(outputs[0], np.ndarray)
        self.assertIsInstance(outputs[1], np.ndarray)
        self.assertEqual(outputs[2], [[1], [2, 3]])
        self.assertEqual(outputs[3], "hi")

    @pytest.mark.requires_tf
    def test_preprocessing_function_in_grain(self):
        @preprocessing_function
        def fn(self, x):
            return x

        @preprocessing_function
        def fn_with_labels(self, x, y=None, sample_weight=None):
            return x, y, sample_weight

        elements = [
            {"ints": [1, 2, 3], "text": "hello", "image": np.ones((2, 2, 3))}
        ]
        # Direct call: backend tensors.
        outputs = fn(self, elements[0])
        self.assertTrue(is_tensor_type(outputs["ints"]))
        self.assertNotIsInstance(outputs["ints"], np.ndarray)
        # Grain map: numpy and python types.
        (outputs,) = self.run_grain(lambda x: fn(self, x), elements)
        self.assertNumpyOutputs(outputs)
        self.assertAllEqual(outputs["ints"], [1, 2, 3])
        self.assertEqual(outputs["text"], "hello")
        self.assertAllEqual(outputs["image"], np.ones((2, 2, 3)))
        # Grain map with labels.
        (outputs,) = self.run_grain(
            lambda x: fn_with_labels(self, x, [1], [0.5]), elements
        )
        self.assertNumpyOutputs(outputs)
        self.assertAllEqual(outputs[1], [1])
        self.assertAllClose(outputs[2], [0.5])

    @pytest.mark.requires_tf
    def test_grain_batching(self):
        # Grain batches by stacking numpy leaves; outputs must be stackable.
        @preprocessing_function
        def fn(self, x):
            return {"ints": x, "text": tf.strings.upper("hello")}

        ds = grain.MapDataset.source([[1, 2], [3, 4]]).map(
            lambda x: fn(self, x)
        )
        (batch,) = list(ds.batch(2))
        self.assertIsInstance(batch["ints"], np.ndarray)
        self.assertAllEqual(batch["ints"], [[1, 2], [3, 4]])
        self.assertEqual(batch["text"].tolist(), ["HELLO", "HELLO"])

    @pytest.mark.requires_tf
    def test_grain_iter_dataset(self):
        @preprocessing_function
        def fn(self, x):
            return x

        ds = grain.MapDataset.source([[1, 2], [3, 4]]).to_iter_dataset()
        outputs = list(ds.map(lambda x: fn(self, x)))
        self.assertLen(outputs, 2)
        for output in outputs:
            self.assertIsInstance(output, np.ndarray)


@pytest.mark.requires_tf
class TensorToListTest(TestCase):
    def test_ragged_input(self):
        input_data = tf.ragged.constant([[1, 2], [4, 5, 6]])
        list_output = tensor_to_list(input_data)
        self.assertAllEqual(list_output, [[1, 2], [4, 5, 6]])

    def test_dense_input(self):
        input_data = tf.constant([[1, 2], [3, 4]])
        list_output = tensor_to_list(input_data)
        self.assertAllEqual(list_output, [[1, 2], [3, 4]])

    def test_scalar_input(self):
        input_data = tf.constant(1)
        list_output = tensor_to_list(input_data)
        self.assertEqual(list_output, 1)

    def test_ragged_strings(self):
        input_data = tf.ragged.constant([["▀▁▂▃", "samurai"]])
        detokenize_output = tensor_to_list(input_data)
        self.assertAllEqual(detokenize_output, [["▀▁▂▃", "samurai"]])

    def test_dense_strings(self):
        input_data = tf.constant([["▀▁▂▃", "samurai"]])
        detokenize_output = tensor_to_list(input_data)
        self.assertAllEqual(detokenize_output, [["▀▁▂▃", "samurai"]])

    def test_scalar_string(self):
        input_data = tf.constant("▀▁▂▃")
        detokenize_output = tensor_to_list(input_data)
        self.assertEqual(detokenize_output, "▀▁▂▃")

    def test_string_with_utf8_error(self):
        input_data = tf.constant([b"hello\xf2\xf1\x91\xe5"])
        detokenize_output = tensor_to_list(input_data)
        self.assertEqual(detokenize_output, ["hello"])


@pytest.mark.requires_tf
class ConvertToRaggedBatch(TestCase):
    def test_convert_1d_tensor(self):
        inputs = tf.constant([1, 2, 3])
        outputs, unbatched, rectangular = convert_to_ragged_batch(inputs)
        self.assertIsInstance(outputs, tf.RaggedTensor)
        self.assertAllEqual(outputs, [[1, 2, 3]])
        self.assertTrue(unbatched)
        self.assertTrue(rectangular)

    def test_convert_2d_tensor(self):
        inputs = tf.constant([[1, 2, 3], [1, 2, 3]])
        outputs, unbatched, rectangular = convert_to_ragged_batch(inputs)
        self.assertIsInstance(outputs, tf.RaggedTensor)
        self.assertAllEqual(outputs, [[1, 2, 3], [1, 2, 3]])
        self.assertFalse(unbatched)
        self.assertTrue(rectangular)

    def test_convert_ragged(self):
        inputs = tf.ragged.constant([[1, 2], [1]])
        outputs, unbatched, rectangular = convert_to_ragged_batch(inputs)
        self.assertIsInstance(outputs, tf.RaggedTensor)
        self.assertAllEqual(outputs, [[1, 2], [1]])
        self.assertFalse(unbatched)
        self.assertFalse(rectangular)


class MaskedAnyEqualTest(TestCase):
    def test_basic_equality(self):
        inputs = ops.array([1, 2, 3, 5])
        values = [3, 5]
        padding_mask = ops.array([True, True, True, False])
        expected_output = np.array([False, False, True, False])
        result = any_equal(inputs, values, padding_mask)
        result = ops.convert_to_numpy(result)
        self.assertAllEqual(result, expected_output)

    def test_multiple_values(self):
        inputs = ops.array([2, 4, 7, 9])
        values = [5, 4, 9]
        padding_mask = ops.array([True, True, True, True])
        expected_output = np.array([False, True, False, True])
        result = any_equal(inputs, values, padding_mask)
        result = ops.convert_to_numpy(result)
        self.assertAllEqual(result, expected_output)

    def test_padding_mask(self):
        inputs = ops.array([1, 5, 3, 2])
        values = [5, 3]
        padding_mask = ops.array([True, False, True, False])
        expected_output = np.array([False, False, True, False])
        result = any_equal(inputs, values, padding_mask)
        result = ops.convert_to_numpy(result)
        self.assertAllEqual(result, expected_output)

    def test_input_shaped_values(self):
        inputs = ops.array([1, 5, 3, 2])
        values = [[5, 5, 5, 5], [3, 3, 3, 3]]
        padding_mask = ops.array([True, False, True, False])
        expected_output = np.array([False, False, True, False])
        result = any_equal(inputs, values, padding_mask)
        result = ops.convert_to_numpy(result)
        self.assertAllEqual(result, expected_output)


class TargetGatherTest(TestCase):
    def test_target_gather_boxes_batched(self):
        target_boxes = np.array(
            [[0, 0, 5, 5], [0, 5, 5, 10], [5, 0, 10, 5], [5, 5, 10, 10]]
        )
        target_boxes = ops.expand_dims(target_boxes, axis=0)
        indices = np.array([[0, 2]], dtype="int32")
        expected_boxes = np.array([[0, 0, 5, 5], [5, 0, 10, 5]])
        expected_boxes = ops.expand_dims(expected_boxes, axis=0)
        res = target_gather(target_boxes, indices)
        self.assertAllClose(expected_boxes, res)

    def test_target_gather_boxes_unbatched(self):
        target_boxes = np.array(
            [[0, 0, 5, 5], [0, 5, 5, 10], [5, 0, 10, 5], [5, 5, 10, 10]],
            "int32",
        )
        indices = np.array([0, 2], dtype="int32")
        expected_boxes = np.array([[0, 0, 5, 5], [5, 0, 10, 5]])
        res = target_gather(target_boxes, indices)
        self.assertAllClose(expected_boxes, res)

    def test_target_gather_classes_batched(self):
        target_classes = np.array([[1, 2, 3, 4]])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([[0, 2]], dtype="int32")
        expected_classes = np.array([[1, 3]])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_classes_unbatched(self):
        target_classes = np.array([1, 2, 3, 4])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([0, 2], dtype="int32")
        expected_classes = np.array([1, 3])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_classes_batched_with_mask(self):
        target_classes = np.array([[1, 2, 3, 4]])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([[0, 2]], dtype="int32")
        masks = np.array(([[False, True]]))
        masks = ops.expand_dims(masks, axis=-1)
        # the second element is masked
        expected_classes = np.array([[1, 0]])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices, masks)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_classes_batched_with_mask_val(self):
        target_classes = np.array([[1, 2, 3, 4]])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([[0, 2]], dtype="int32")
        masks = np.array(([[False, True]]))
        masks = ops.expand_dims(masks, axis=-1)
        # the second element is masked
        expected_classes = np.array([[1, -1]])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices, masks, -1)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_classes_unbatched_with_mask(self):
        target_classes = np.array([1, 2, 3, 4])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([0, 2], dtype="int32")
        masks = np.array([False, True])
        masks = ops.expand_dims(masks, axis=-1)
        expected_classes = np.array([1, 0])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices, masks)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_with_empty_targets(self):
        target_classes = np.array([])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([0, 2], dtype="int32")
        # return all 0s since input is empty
        expected_classes = np.array([0, 0])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_classes_multi_batch(self):
        target_classes = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        target_classes = ops.expand_dims(target_classes, axis=-1)
        indices = np.array([[0, 2], [1, 3]], dtype="int32")
        expected_classes = np.array([[1, 3], [6, 8]])
        expected_classes = ops.expand_dims(expected_classes, axis=-1)
        res = target_gather(target_classes, indices)
        self.assertAllClose(expected_classes, res)

    def test_target_gather_invalid_rank(self):
        targets = np.random.normal(size=[32, 2, 2, 2])
        indices = np.array([0, 1], dtype="int32")
        with self.assertRaisesRegex(ValueError, "larger than 3"):
            _ = target_gather(targets, indices)


class IsFloatDtypeTest(TestCase):
    def test_float_dtypes_return_true(self):
        float_dtypes = [
            "float16",
            "float32",
            "float64",
            "bfloat16",
        ]
        for dtype in float_dtypes:
            self.assertTrue(is_float_dtype(dtype))

    def test_non_float_dtypes_return_false(self):
        non_float_dtypes = [
            "int8",
            "int32",
            "uint8",
            "bool",
            "string",
        ]
        for dtype in non_float_dtypes:
            self.assertFalse(is_float_dtype(dtype))


class CanonicalizePythonInputsTest(TestCase):
    def test_string_inputs(self):
        self.assertEqual(
            canonicalize_python_string_inputs("a"), (["a"], False, None)
        )
        self.assertEqual(
            canonicalize_python_string_inputs(b"a"), (["a"], False, None)
        )
        self.assertEqual(
            canonicalize_python_string_inputs(np.str_("a")),
            (["a"], False, None),
        )
        self.assertEqual(
            canonicalize_python_string_inputs(["a", b"b"]),
            (["a", "b"], True, None),
        )
        self.assertEqual(
            canonicalize_python_string_inputs(("a", "b")),
            (["a", "b"], True, None),
        )
        self.assertEqual(
            canonicalize_python_string_inputs(np.array(["a", "b"])),
            (["a", "b"], True, None),
        )
        self.assertEqual(
            canonicalize_python_string_inputs(np.array("a")),
            (["a"], False, None),
        )
        # Decoding options for bytes.
        self.assertEqual(
            canonicalize_python_string_inputs(b"a\xffb", errors="ignore"),
            (["ab"], False, None),
        )
        with self.assertRaises(ValueError):
            canonicalize_python_string_inputs(b"a\xffb")
        with self.assertRaises(ValueError):
            canonicalize_python_string_inputs([1, 2])

    @pytest.mark.requires_tf
    def test_string_inputs_tf(self):
        self.assertEqual(
            canonicalize_python_string_inputs(tf.constant(["a", "b"])),
            (["a", "b"], True, None),
        )
        self.assertEqual(
            canonicalize_python_string_inputs(tf.constant("a")),
            (["a"], False, None),
        )

    def test_rank_2_string_inputs(self):
        # Rank >= 2 inputs are flattened, with the leading dimensions
        # returned so callers can regroup their results.
        self.assertEqual(
            canonicalize_python_string_inputs(np.array([["a"], ["b"]])),
            (["a", "b"], True, (2, 1)),
        )
        # Nested Python lists are routed through the same path.
        self.assertEqual(
            canonicalize_python_string_inputs([["a"], ["b"]]),
            (["a", "b"], True, (2, 1)),
        )
        self.assertEqual(
            canonicalize_python_string_inputs(
                np.array([[["a"], ["b"]], [["c"], ["d"]]])
            ),
            (["a", "b", "c", "d"], True, (2, 2, 1)),
        )

    @pytest.mark.requires_tf
    def test_rank_2_string_inputs_tf(self):
        self.assertEqual(
            canonicalize_python_string_inputs(
                tf.constant([["a", "b"], ["c", "d"]])
            ),
            (["a", "b", "c", "d"], True, (2, 2)),
        )

    def test_restore_outer_shape(self):
        # Ragged outputs stay nested lists.
        self.assertEqual(
            restore_outer_shape([[1], [2, 3], [4], [5]], (2, 2)),
            [[[1], [2, 3]], [[4], [5]]],
        )
        self.assertEqual(
            restore_outer_shape([[1], [2], [3], [4]], (2, 2, 1)),
            [[[[1]], [[2]]], [[[3]], [[4]]]],
        )
        # Dense outputs are reshaped, preserving the trailing token axis.
        restored = restore_outer_shape(np.arange(8).reshape(4, 2), (2, 2))
        self.assertEqual(restored.shape, (2, 2, 2))
        self.assertAllEqual(restored, np.arange(8).reshape(2, 2, 2))

    def test_prepare_python_text_inputs(self):
        tokenizer = mock.Mock()
        tokenizer._use_tf_workflow.return_value = False
        for prompts in (
            [np.array("A"), "B"],
            (b"A", b"B"),
            np.array(["A", "B"]),
            np.array([b"A", b"B"]),
        ):
            values, use_tf = prepare_python_text_inputs(
                prompts, tokenizer, False
            )
            self.assertFalse(use_tf)
            self.assertTrue(all(type(v) is str for v in values))
            self.assertEqual(values, ["A", "B"])
        for scalar in (np.str_("A"), b"A"):
            value, use_tf = prepare_python_text_inputs(scalar, tokenizer, False)
            self.assertFalse(use_tf)
            self.assertIs(type(value), str)
            self.assertEqual(value, "A")
        invalid_empty = [
            [],
            (),
            [[], []],
            np.array([], dtype=str),
            np.array([], dtype="int32"),
            np.zeros((0, 2), dtype="int32"),
            np.empty((0, 2), dtype=str),
            ops.zeros((0,), dtype="int32"),
        ]
        if tf is not None:
            invalid_empty.extend(
                [
                    tf.constant([], dtype=tf.int32),
                    tf.constant([], dtype=tf.string),
                    tf.zeros((0, 2), dtype=tf.int32),
                    tf.zeros((0, 2), dtype=tf.string),
                    tf.ragged.constant([], dtype=tf.int32, ragged_rank=1),
                    tf.ragged.constant([], dtype=tf.string, ragged_rank=1),
                    tf.ragged.constant([[], []], dtype=tf.string),
                ]
            )
        for forced_tf in (False, True):
            tokenizer._use_tf_workflow.return_value = forced_tf
            for prompts in invalid_empty:
                with self.assertRaises(ValueError):
                    prepare_python_text_inputs(prompts, tokenizer, forced_tf)
        with self.assertRaisesRegex(
            ValueError, r"Expected string prompts.*list"
        ):
            prepare_python_text_inputs([], tokenizer, True)
        with self.assertRaisesRegex(
            ValueError, r"Expected string prompts.*ndarray.*shape=\(0,\).*dtype"
        ):
            prepare_python_text_inputs(
                np.array([], dtype=str), tokenizer, False
            )

        class ImportErrorTokenizer:
            def _use_tf_workflow(self):
                raise ImportError("no tf")

        class DuckTokenizer:
            pass

        for bad_tok in (DuckTokenizer(), ImportErrorTokenizer()):
            for prompts in ([], np.array([], dtype="int32")):
                with self.assertRaises(ValueError):
                    prepare_python_text_inputs(prompts, bad_tok, True)
            self.assertEqual(
                prepare_python_text_inputs("HI", bad_tok, True), ("hi", False)
            )
        with self.assertRaises(UnicodeDecodeError):
            prepare_python_text_inputs(b"A\xffB", DuckTokenizer(), True)

        tokenizer._use_tf_workflow.return_value = False
        for normalize in (True, False):
            with self.assertRaises(UnicodeDecodeError):
                prepare_python_text_inputs(b"A\xffB", tokenizer, normalize)
        if tf is None:
            return

        for prompts in ((tf.constant("A"), b"B"), tf.constant(["A", "B"])):
            self.assertEqual(
                prepare_python_text_inputs(prompts, tokenizer, True),
                (["a", "b"], False),
            )
            self.assertEqual(
                prepare_python_text_inputs(prompts, tokenizer, False),
                (["A", "B"], False),
            )
        tokenizer._use_tf_workflow.return_value = True
        _, use_tf = prepare_python_text_inputs(b"A\xffB", tokenizer, True)
        self.assertTrue(use_tf)
        with no_convert_scope(), self.assertRaises(UnicodeDecodeError):
            prepare_python_text_inputs(b"A\xffB", tokenizer, True)

    def test_ascii_lower_python_strings(self):
        for raw, expected in (
            ("CAFÉ", "cafÉ"),
            ("İSTANBUL", "İstanbul"),
            ("ẞ", "ẞ"),
            ("ABC\x00DEF", "abc\x00def"),
            (b"HELLO", "hello"),
            (np.array("HI"), "hi"),
            (np.array(b"B"), "b"),
        ):
            self.assertEqual(ascii_lower_python_strings(raw), expected)
        lowered_np = ascii_lower_python_strings(np.str_("HELLO"))
        self.assertIs(type(lowered_np), str)
        self.assertEqual(lowered_np, "hello")
        for batch in ([np.array("A"), b"B"], np.array(["A", "B"])):
            self.assertEqual(ascii_lower_python_strings(batch), ["a", "b"])
        self.assertEqual(
            ascii_lower_python_strings(np.array([["A", "B"], ["C", "D"]])),
            [["a", "b"], ["c", "d"]],
        )
        self.assertEqual(
            ascii_lower_python_strings(
                [["AIR\x00", "PLANE"], ["CAT\x00", "DOG"]]
            ),
            [["air\x00", "plane"], ["cat\x00", "dog"]],
        )
        self.assertEqual(
            ascii_lower_python_strings([[np.array("A"), "B"], ["C"]]),
            [["a", "b"], ["c"]],
        )
        self.assertEqual(ascii_lower_python_strings([]), [])
        self.assertEqual(ascii_lower_python_strings([[], []]), [[], []])
        self.assertEqual(
            ascii_lower_python_strings(
                ["  A! "], transform=lambda s: s.strip(" !")
            ),
            ["a"],
        )
        with self.assertRaises(UnicodeDecodeError):
            ascii_lower_python_strings(b"a\xffb")
        with self.assertRaises(ValueError):
            ascii_lower_python_strings([1, 2])

    @pytest.mark.requires_tf
    def test_ascii_lower_python_strings_tf(self):
        for raw, expected in (
            (tf.constant("CAFÉ"), "cafÉ"),
            (tf.constant([["A", "B"], ["C", "D"]]), [["a", "b"], ["c", "d"]]),
            (tf.ragged.constant([["A", "B"], ["C"]]), [["a", "b"], ["c"]]),
            ((tf.constant("AIRPLANE"), "AIRPORT"), ["airplane", "airport"]),
            ((tf.constant("AIRPLANE"), b"AIRPORT"), ["airplane", "airport"]),
            ([[tf.constant("A"), "B"], ["C"]], [["a", "b"], ["c"]]),
        ):
            self.assertEqual(ascii_lower_python_strings(raw), expected)

    def test_token_inputs(self):
        self.assertEqual(canonicalize_python_token_inputs(1), ([[1]], False))
        self.assertEqual(
            canonicalize_python_token_inputs([1, 2]), ([[1, 2]], False)
        )
        self.assertEqual(canonicalize_python_token_inputs([]), ([[]], False))
        self.assertEqual(
            canonicalize_python_token_inputs([[1, 2], [3]]),
            ([[1, 2], [3]], True),
        )
        self.assertEqual(
            canonicalize_python_token_inputs(np.array(1)), ([[1]], False)
        )
        self.assertEqual(
            canonicalize_python_token_inputs(np.array([1, 2])),
            ([[1, 2]], False),
        )
        self.assertEqual(
            canonicalize_python_token_inputs(np.array([[1, 2], [3, 4]])),
            ([[1, 2], [3, 4]], True),
        )
        self.assertEqual(
            canonicalize_python_token_inputs(ops.array([[1, 2], [3, 4]])),
            ([[1, 2], [3, 4]], True),
        )
        with self.assertRaises(ValueError):
            canonicalize_python_token_inputs(np.zeros((1, 1, 1)))
        with self.assertRaises(ValueError):
            canonicalize_python_token_inputs("a")

    @pytest.mark.requires_tf
    def test_token_inputs_tf(self):
        self.assertEqual(
            canonicalize_python_token_inputs(tf.constant([1, 2])),
            ([[1, 2]], False),
        )
        self.assertEqual(
            canonicalize_python_token_inputs(tf.ragged.constant([[1, 2], [3]])),
            ([[1, 2], [3]], True),
        )


class CasefoldUtf8Test(TestCase):
    def test_matches_nfkc_casefold(self):
        # NFKC normalization plus full case folding.
        self.assertEqual(casefold_utf8("HeLlO"), "hello")
        self.assertEqual(casefold_utf8("ß ẞ"), "ss ss")
        self.assertEqual(casefold_utf8("ﬁsh ǅ"), "fish dž")
        self.assertEqual(casefold_utf8("ΣΑΣ"), "σασ")
        self.assertEqual(casefold_utf8("Ａ①"), "a1")
        # Default ignorable code points are removed.
        self.assertEqual(casefold_utf8("a\u200bb\u00adc\u200d d"), "abc d")
        self.assertEqual(casefold_utf8("é"), "é")


class GetDecodeErrorsNameTest(TestCase):
    def test_builtin_handlers(self):
        self.assertEqual(get_decode_errors_name("strict"), "strict")
        self.assertEqual(get_decode_errors_name("ignore"), "ignore")
        self.assertEqual(get_decode_errors_name("replace"), "replace")
        self.assertEqual(get_decode_errors_name("replace", 65533), "replace")

    def test_custom_replacement_char(self):
        errors = get_decode_errors_name("replace", 88)
        self.assertEqual(b"he\xe2\x96llo".decode("utf-8", errors), "heXllo")
        self.assertEqual(b"\xff\xff".decode("utf-8", errors), "XX")
        # The handler is registered once and reused.
        self.assertEqual(get_decode_errors_name("replace", 88), errors)


class StripToRaggedPythonTest(TestCase):
    IDS_2D = [[0, 3, 27, 18, 2, 1], [0, 3, 27, 2, 1, 1]]
    MASK_2D = [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]]
    IDS_TO_STRIP = [0, 1, 2]
    EXPECTED_2D = [[3, 27, 18], [3, 27]]
    IDS_1D = IDS_2D[0]
    MASK_1D = MASK_2D[0]
    EXPECTED_1D = [3, 27, 18]

    @parameterized.named_parameters(
        ("int32", "int32"),
        ("int64", "int64"),
        ("float32", "float32"),
    )
    def test_numpy_mask_dtypes(self, dtype):
        ids_2d = np.array(self.IDS_2D, dtype="int32")
        ids_1d = np.array(self.IDS_1D, dtype="int32")
        bool_2d = strip_to_ragged_python(
            ids_2d, np.array(self.MASK_2D, dtype="bool"), self.IDS_TO_STRIP
        )
        bool_1d = strip_to_ragged_python(
            ids_1d, np.array(self.MASK_1D, dtype="bool"), self.IDS_TO_STRIP
        )
        self.assertEqual(bool_2d, self.EXPECTED_2D)
        self.assertEqual(bool_1d, self.EXPECTED_1D)
        self.assertEqual(
            strip_to_ragged_python(
                ids_2d, np.array(self.MASK_2D, dtype=dtype), self.IDS_TO_STRIP
            ),
            bool_2d,
        )
        self.assertEqual(
            strip_to_ragged_python(
                ids_1d, np.array(self.MASK_1D, dtype=dtype), self.IDS_TO_STRIP
            ),
            bool_1d,
        )

    def test_non_binary_numpy_masks(self):
        ids_1d = np.array(self.IDS_1D, dtype="int32")
        self.assertEqual(
            strip_to_ragged_python(
                ids_1d,
                np.array([2, -1, 3, 4, 5, 0], dtype="int32"),
                self.IDS_TO_STRIP,
            ),
            self.EXPECTED_1D,
        )
        self.assertEqual(
            strip_to_ragged_python(
                ids_1d,
                np.array(
                    [np.nan, np.inf, -np.inf, 0.5, 1.0, 0.0], dtype="float32"
                ),
                self.IDS_TO_STRIP,
            ),
            self.EXPECTED_1D,
        )

    def test_list_and_backend_tensor_masks(self):
        self.assertEqual(
            strip_to_ragged_python(
                self.IDS_2D, self.MASK_2D, self.IDS_TO_STRIP
            ),
            self.EXPECTED_2D,
        )
        self.assertEqual(
            strip_to_ragged_python(
                self.IDS_1D, self.MASK_1D, self.IDS_TO_STRIP
            ),
            self.EXPECTED_1D,
        )
        self.assertEqual(
            strip_to_ragged_python(
                ops.array(self.IDS_2D),
                ops.array(self.MASK_2D),
                self.IDS_TO_STRIP,
            ),
            self.EXPECTED_2D,
        )
        self.assertEqual(
            strip_to_ragged_python(
                ops.array(self.IDS_1D),
                ops.array(self.MASK_1D),
                self.IDS_TO_STRIP,
            ),
            self.EXPECTED_1D,
        )
        self.assertEqual(
            strip_to_ragged_python(
                np.zeros((0, 6), dtype="int32"),
                np.zeros((0, 6), dtype="bool"),
                self.IDS_TO_STRIP,
            ),
            [],
        )

    @parameterized.named_parameters(
        ("int64", "int64", [0, 2**40, 27, 18, 2], [2**40, 27, 18]),
        ("uint32", "uint32", [0, 2**31 + 5, 27, 18, 2], [2**31 + 5, 27, 18]),
        (
            "float32",
            "float32",
            [0, 3.7, 27, 18, 2],
            [np.float32(3.7).item(), 27.0, 18.0],
        ),
    )
    def test_non_int32_token_ids(self, dtype, values, expected):
        mask_1d = np.array([True, True, True, True, False], dtype="bool")
        ids_np = np.array(values, dtype=dtype)
        self.assertEqual(
            strip_to_ragged_python(ids_np, mask_1d, self.IDS_TO_STRIP),
            expected,
        )
        self.assertEqual(
            strip_to_ragged_python(
                ids_np[None, :], mask_1d[None, :], self.IDS_TO_STRIP
            ),
            [expected],
        )
        # Backend tensors preserve float32 on all backends and int64 where
        # supported (JAX defaults to x64=False; torch lacks uint32).
        if dtype == "float32" or (
            dtype == "int64" and config.backend() != "jax"
        ):
            ids_tensor = ops.array(values, dtype=dtype)
            self.assertEqual(
                strip_to_ragged_python(ids_tensor, mask_1d, self.IDS_TO_STRIP),
                expected,
            )

    def test_dense_tensor_ids_to_strip(self):
        ids_2d = np.array(self.IDS_2D, dtype="int32")
        mask_2d = np.array(self.MASK_2D, dtype="bool")
        for strip_arg in (
            np.array(self.IDS_TO_STRIP, dtype="int32"),
            ops.array(self.IDS_TO_STRIP, dtype="int32"),
        ):
            self.assertEqual(
                strip_to_ragged_python(ids_2d, mask_2d, strip_arg),
                self.EXPECTED_2D,
            )

    def test_invalid_rank_and_ragged_masks(self):
        with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
            strip_to_ragged_python(
                np.array(3, dtype="int32"),
                np.array(True, dtype="bool"),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
            strip_to_ragged_python(
                np.array([self.IDS_2D], dtype="int32"),
                np.array([self.MASK_2D], dtype="bool"),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                np.array(self.IDS_1D, dtype="int32"),
                np.array(self.MASK_2D, dtype="bool"),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                np.zeros((2, 5), dtype="int32"),
                np.ones((2, 4), dtype="bool"),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                np.zeros((2, 5), dtype="int32"),
                np.ones((2, 1), dtype="bool"),
                self.IDS_TO_STRIP,
            )
        with self.assertRaises(ValueError):
            strip_to_ragged_python(
                self.IDS_2D, [[1, 1], [1]], self.IDS_TO_STRIP
            )

    @pytest.mark.requires_tf
    def test_matches_strip_to_ragged_tf(self):
        ids_2d = np.array(self.IDS_2D, dtype="int32")
        ids_1d = np.array(self.IDS_1D, dtype="int32")
        for dtype in ("bool", "int32", "int64", "float32"):
            np_mask_2d = np.array(self.MASK_2D, dtype=dtype)
            self.assertEqual(
                strip_to_ragged_python(ids_2d, np_mask_2d, self.IDS_TO_STRIP),
                strip_to_ragged(
                    ids_2d, np_mask_2d, self.IDS_TO_STRIP
                ).to_list(),
            )
            np_mask_1d = np.array(self.MASK_1D, dtype=dtype)
            self.assertEqual(
                strip_to_ragged_python(ids_1d, np_mask_1d, self.IDS_TO_STRIP),
                strip_to_ragged(ids_1d, np_mask_1d, self.IDS_TO_STRIP)
                .numpy()
                .tolist(),
            )

        for non_binary_mask in (
            np.array([2, -1, 3, 4, 5, 0], dtype="int32"),
            np.array([np.nan, np.inf, -np.inf, 0.5, 1.0, 0.0], dtype="float32"),
        ):
            self.assertEqual(
                strip_to_ragged_python(
                    ids_1d, non_binary_mask, self.IDS_TO_STRIP
                ),
                strip_to_ragged(ids_1d, non_binary_mask, self.IDS_TO_STRIP)
                .numpy()
                .tolist(),
            )

        for m2d in (
            self.MASK_2D,
            ops.array(self.MASK_2D),
            tf.constant(self.MASK_2D),
        ):
            self.assertEqual(
                strip_to_ragged_python(self.IDS_2D, m2d, self.IDS_TO_STRIP),
                strip_to_ragged(
                    tf.constant(self.IDS_2D),
                    tf.constant(self.MASK_2D),
                    self.IDS_TO_STRIP,
                ).to_list(),
            )

    @parameterized.named_parameters(
        ("bool", "bool"),
        ("int32", "int32"),
        ("int64", "int64"),
        ("float32", "float32"),
    )
    @pytest.mark.requires_tf
    def test_ragged_tensor_mask_dtypes(self, dtype):
        uneven_ids = tf.ragged.constant(
            [[0, 3, 27, 18, 2], [0, 3, 27]], dtype="int32"
        )
        uneven_mask = tf.cast(
            tf.ragged.constant([[1, 1, 1, 1, 0], [1, 1, 1]], dtype="int32"),
            dtype,
        )
        self.assertEqual(
            strip_to_ragged_python(uneven_ids, uneven_mask, self.IDS_TO_STRIP),
            strip_to_ragged(
                uneven_ids, uneven_mask, self.IDS_TO_STRIP
            ).to_list(),
        )

    @pytest.mark.requires_tf
    def test_ragged_tensor_non_binary_masks(self):
        non_bin_ids = tf.ragged.constant(
            [[0, 3, 27], [4, 5, 6, 7, 8]], dtype="int32"
        )
        for non_bin_mask in (
            tf.ragged.constant([[2, -1, 0], [2, -1, 0, 3, 0]], dtype="int32"),
            tf.ragged.constant(
                [
                    [np.nan, np.inf, 0.0],
                    [np.nan, np.inf, -np.inf, 0.5, 0.0],
                ],
                dtype="float32",
            ),
        ):
            self.assertEqual(
                strip_to_ragged_python(
                    non_bin_ids, non_bin_mask, self.IDS_TO_STRIP
                ),
                strip_to_ragged(
                    non_bin_ids, non_bin_mask, self.IDS_TO_STRIP
                ).to_list(),
            )

    @pytest.mark.requires_tf
    def test_ragged_tensor_edge_cases(self):
        # int64 token_ids and 0 not in ids_to_strip.
        ids_int64 = tf.ragged.constant([[0, 3, 27], [0, 5]], dtype="int64")
        mask_int64 = tf.ragged.constant(
            [[True, True, False], [True, True]], dtype="bool"
        )
        self.assertEqual(
            strip_to_ragged_python(ids_int64, mask_int64, [1, 2]),
            strip_to_ragged(ids_int64, mask_int64, [1, 2]).to_list(),
        )
        # Empty rows and all-masked rows.
        edge_ids = tf.ragged.constant([[], [3, 4], [5, 6]], dtype="int32")
        edge_mask = tf.ragged.constant(
            [[], [False, False], [True, True]], dtype="bool"
        )
        self.assertEqual(
            strip_to_ragged_python(edge_ids, edge_mask, self.IDS_TO_STRIP),
            strip_to_ragged(edge_ids, edge_mask, self.IDS_TO_STRIP).to_list(),
        )
        # 0-row ragged batch with empty ragged mask and empty dense mask.
        empty_batch_ids = tf.ragged.constant([], ragged_rank=1, dtype="int32")
        empty_batch_mask = tf.ragged.constant([], ragged_rank=1, dtype="bool")
        self.assertEqual(
            strip_to_ragged_python(
                empty_batch_ids, empty_batch_mask, self.IDS_TO_STRIP
            ),
            strip_to_ragged(
                empty_batch_ids, empty_batch_mask, self.IDS_TO_STRIP
            ).to_list(),
        )
        self.assertEqual(
            strip_to_ragged_python(
                empty_batch_ids,
                np.zeros((0, 5), dtype="bool"),
                self.IDS_TO_STRIP,
            ),
            [],
        )
        # 1D tensor/array ids_to_strip.
        uneven_ids = tf.ragged.constant(
            [[0, 3, 27, 18, 2], [0, 3, 27]], dtype="int32"
        )
        bool_uneven_mask = tf.ragged.constant(
            [[True, True, True, True, False], [True, True, True]], dtype="bool"
        )
        expected_uneven = strip_to_ragged(
            uneven_ids, bool_uneven_mask, self.IDS_TO_STRIP
        ).to_list()
        for strip_arg in (
            np.array(self.IDS_TO_STRIP, dtype="int32"),
            ops.array(self.IDS_TO_STRIP, dtype="int32"),
            tf.constant(self.IDS_TO_STRIP, dtype="int32"),
        ):
            self.assertEqual(
                strip_to_ragged_python(uneven_ids, bool_uneven_mask, strip_arg),
                expected_uneven,
            )

    @pytest.mark.requires_tf
    def test_ragged_tensor_mixed_dense_inputs(self):
        uniform_ragged_ids = tf.ragged.constant(self.IDS_2D, dtype="int32")
        bool_mask_2d = np.array(self.MASK_2D, dtype="bool")
        expected_uniform = strip_to_ragged(
            uniform_ragged_ids,
            tf.constant(bool_mask_2d, dtype="bool"),
            self.IDS_TO_STRIP,
        ).to_list()
        for dense_mask in (
            bool_mask_2d,
            ops.array(bool_mask_2d, dtype="bool"),
            tf.constant(bool_mask_2d, dtype="bool"),
        ):
            self.assertEqual(
                strip_to_ragged_python(
                    uniform_ragged_ids, dense_mask, self.IDS_TO_STRIP
                ),
                expected_uniform,
            )
        uniform_ragged_mask = tf.ragged.constant(
            bool_mask_2d.tolist(), dtype="bool"
        )
        dense_ids_np = np.array(self.IDS_2D, dtype="int32")
        self.assertEqual(
            strip_to_ragged_python(
                dense_ids_np, uniform_ragged_mask, self.IDS_TO_STRIP
            ),
            strip_to_ragged(
                tf.constant(self.IDS_2D, dtype="int32"),
                uniform_ragged_mask,
                self.IDS_TO_STRIP,
            ).to_list(),
        )
        for dense_ids in (dense_ids_np, ops.array(self.IDS_2D, dtype="int32")):
            self.assertEqual(
                strip_to_ragged(
                    dense_ids, uniform_ragged_mask, self.IDS_TO_STRIP
                ).to_list(),
                expected_uniform,
            )
        over_int32_ids = np.array(
            [[0, 2**40, 27, 18, 2, 1], [0, 3, 27, 2, 1, 1]], dtype="int64"
        )
        self.assertEqual(
            strip_to_ragged_python(
                over_int32_ids, uniform_ragged_mask, self.IDS_TO_STRIP
            ),
            [[2**40, 27, 18], [3, 27]],
        )
        frac_ids = np.array(
            [[0, 3.7, 27, 18, 2, 1], [0, 3, 27, 2, 1, 1]], dtype="float32"
        )
        self.assertEqual(
            strip_to_ragged_python(
                frac_ids, uniform_ragged_mask, self.IDS_TO_STRIP
            ),
            [[np.float32(3.7).item(), 27.0, 18.0], [3.0, 27.0]],
        )

    @pytest.mark.requires_tf
    def test_ragged_tensor_invalid_inputs(self):
        uneven_ids = tf.ragged.constant(
            [[0, 3, 27, 18, 2], [0, 3, 27]], dtype="int32"
        )
        uniform_ragged_mask = tf.ragged.constant(
            np.array(self.MASK_2D, dtype="bool").tolist(), dtype="bool"
        )
        ragged_3d_ids = tf.ragged.constant([[[1, 2], [3]]], dtype="int32")
        ragged_3d_mask = tf.ragged.constant(
            [[[True, True], [True]]], dtype="bool"
        )
        with self.assertRaisesRegex(ValueError, "Ragged.*rank 2"):
            strip_to_ragged_python(
                ragged_3d_ids, ragged_3d_mask, self.IDS_TO_STRIP
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                uneven_ids,
                tf.ragged.constant(
                    [[True, True, True], [True, True, True]], dtype="bool"
                ),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                uneven_ids,
                tf.ragged.constant(
                    [[True, True, True, True, False]], dtype="bool"
                ),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                uneven_ids,
                np.ones((2, 5), dtype="bool"),
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                np.array(self.IDS_1D, dtype="int32"),
                uniform_ragged_mask,
                self.IDS_TO_STRIP,
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            strip_to_ragged_python(
                uneven_ids, ragged_3d_mask, self.IDS_TO_STRIP
            )

    @pytest.mark.requires_tf
    def test_strip_to_ragged_backend_tensors(self):
        ids_tensor = ops.array(self.IDS_2D, dtype="int32")
        mask_bf16 = ops.cast(
            ops.convert_to_tensor(np.array(self.MASK_2D, dtype="float32")),
            "bfloat16",
        )
        eager_out = strip_to_ragged(ids_tensor, mask_bf16, self.IDS_TO_STRIP)
        self.assertEqual(eager_out.to_list(), self.EXPECTED_2D)

        @tf.function
        def run_strip():
            return strip_to_ragged(ids_tensor, mask_bf16, self.IDS_TO_STRIP)

        self.assertEqual(run_strip().to_list(), self.EXPECTED_2D)

        if config.backend() == "torch":
            grad_mask = ops.convert_to_tensor(
                np.array(self.MASK_2D, dtype="float32")
            ).requires_grad_(True)
            grad_out = strip_to_ragged(ids_tensor, grad_mask, self.IDS_TO_STRIP)
            self.assertEqual(grad_out.to_list(), self.EXPECTED_2D)

        ids_np = np.array(self.IDS_2D, dtype="int32")
        mask_np = np.array(self.MASK_2D, dtype="bool")
        with mock.patch.object(
            tf.ragged, "boolean_mask", wraps=tf.ragged.boolean_mask
        ) as mock_bm:
            np_out = strip_to_ragged(ids_np, mask_np, self.IDS_TO_STRIP)
        self.assertTrue(tf.is_tensor(mock_bm.call_args[0][0]))
        self.assertEqual(np_out.to_list(), self.EXPECTED_2D)

        @tf.function(input_signature=[tf.TensorSpec([], tf.bool)])
        def run_nested(s):
            mask = [[s, s, s], ops.array([True, True, False])]
            ids = np.array([[1, 0, 5], [4, 2, 9]], dtype="int32")
            return strip_to_ragged(ids, mask, [0, 2])

        self.assertEqual(run_nested(tf.constant(True)).to_list(), [[1, 5], [4]])

        bf16_rows = [
            ops.cast(ops.array([1.0, 1.0, 1.0], dtype="float32"), "bfloat16"),
            ops.cast(ops.array([1.0, 1.0, 0.0], dtype="float32"), "bfloat16"),
        ]
        bf16_out = strip_to_ragged(
            np.array([[1, 0, 5], [4, 2, 9]], dtype="int32"),
            bf16_rows,
            [0, 2],
        )
        self.assertEqual(bf16_out.to_list(), [[1, 5], [4]])
