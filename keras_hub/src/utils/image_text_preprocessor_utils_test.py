from types import SimpleNamespace
from unittest import mock

import grain
import numpy as np
import pytest
from keras import ops

from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils import image_text_preprocessor_utils
from keras_hub.src.utils.image_text_preprocessor_utils import (
    convert_preprocessing_numeric,
)
from keras_hub.src.utils.image_text_preprocessor_utils import (
    pack_image_text_inputs,
)
from keras_hub.src.utils.image_text_preprocessor_utils import (
    prepare_python_text_inputs,
)
from keras_hub.src.utils.tensor_utils import no_convert_scope
from keras_hub.src.utils.tensor_utils import tf


class ImageTextPreprocessorUtilsTest(TestCase):
    def run_grain(self, fn, elements):
        return list(grain.MapDataset.source(elements).map(fn))

    def test_convert_preprocessing_numeric(self):
        native = ops.ones((2,), dtype="float32")
        result = convert_preprocessing_numeric(native)
        self.assertIs(result, native)
        self.assertDTypeEqual(result, "float32")
        self.assertAllEqual(result, [1.0, 1.0])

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
        mixed_keys = [{1: "a", "b": 2}]
        self.assertTrue(convert_preprocessing_numeric(mixed_keys) == mixed_keys)
        with mock.patch.object(
            image_text_preprocessor_utils,
            "in_grain_data_pipeline",
            return_value=True,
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

    @pytest.mark.requires_tf
    def test_convert_preprocessing_numeric_tf(self):
        for value, expected in (
            (tf.constant([1, 2]), [1, 2]),
            ([tf.constant([1]), tf.constant([2])], [[1], [2]]),
        ):
            eager = convert_preprocessing_numeric(value)
            (mapped,) = self.run_grain(convert_preprocessing_numeric, [value])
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
            (mapped,) = self.run_grain(convert_preprocessing_numeric, [value])
            assert_grain_safe_types(mapped)
            self.assertEqual(mapped, expected)

    def test_prepare_python_text_inputs(self):
        for prompts in (
            [np.array("A"), "B"],
            (b"A", b"B"),
            np.array(["A", "B"]),
            np.array([b"A", b"B"]),
        ):
            values = prepare_python_text_inputs(prompts, False)
            self.assertTrue(all(type(v) is str for v in values))
            self.assertEqual(values, ["A", "B"])
            self.assertEqual(
                prepare_python_text_inputs(prompts, True), ["a", "b"]
            )
        for scalar in (np.str_("A"), b"A"):
            value = prepare_python_text_inputs(scalar, False)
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
        for normalize in (False, True):
            for prompts in invalid_empty:
                with self.assertRaises(ValueError):
                    prepare_python_text_inputs(prompts, normalize)
        with self.assertRaisesRegex(
            ValueError, r"Expected string prompts.*list"
        ):
            prepare_python_text_inputs([], True)
        with self.assertRaisesRegex(
            ValueError, r"Expected string prompts.*ndarray.*shape=\(0,\).*dtype"
        ):
            prepare_python_text_inputs(np.array([], dtype=str), False)
        for normalize in (True, False):
            with self.assertRaises(UnicodeDecodeError):
                prepare_python_text_inputs(b"A\xffB", normalize)

    @pytest.mark.requires_tf
    def test_prepare_python_text_inputs_tf(self):
        invalid_empty = [
            tf.constant([], dtype=tf.int32),
            tf.constant([], dtype=tf.string),
            tf.zeros((0, 2), dtype=tf.int32),
            tf.zeros((0, 2), dtype=tf.string),
            tf.ragged.constant([], dtype=tf.int32, ragged_rank=1),
            tf.ragged.constant([], dtype=tf.string, ragged_rank=1),
            tf.ragged.constant([[], []], dtype=tf.string),
        ]
        for normalize in (False, True):
            for prompts in invalid_empty:
                with self.assertRaises(ValueError):
                    prepare_python_text_inputs(prompts, normalize)
        for prompts in ((tf.constant("A"), b"B"), tf.constant(["A", "B"])):
            self.assertEqual(
                prepare_python_text_inputs(prompts, True), ["a", "b"]
            )
            self.assertEqual(
                prepare_python_text_inputs(prompts, False), ["A", "B"]
            )

    def test_pack_image_text_inputs_skips_image_preconversion(self):
        def make_layer(image_converter):
            return SimpleNamespace(
                tokenizer=lambda p: [[1, 2]],
                image_converter=image_converter,
                packer=lambda tokens, **kwargs: (
                    np.array(tokens, dtype="int32"),
                    np.ones((1, 2), dtype="bool"),
                ),
                sequence_length=2,
                add_start_token=False,
                add_end_token=False,
            )

        images = np.zeros((1, 4, 4, 3), dtype="float32")
        converter_seen = []

        def fake_converter(x):
            converter_seen.append(x)
            return x

        seen_numeric = []
        real_convert = (
            image_text_preprocessor_utils.convert_preprocessing_numeric
        )

        def spy_convert(value):
            seen_numeric.append(value)
            return real_convert(value)

        layer_with_converter = make_layer(fake_converter)
        with mock.patch.object(
            image_text_preprocessor_utils,
            "convert_preprocessing_numeric",
            side_effect=spy_convert,
        ):
            pack_image_text_inputs(
                layer_with_converter, ["hi"], images, [1], [1.0], 2
            )
            self.run_grain(
                lambda _: pack_image_text_inputs(
                    layer_with_converter, ["hi"], images, [1], [1.0], 2
                ),
                [0],
            )
        self.assertLen(converter_seen, 2)
        self.assertIs(converter_seen[0], images)
        self.assertIs(converter_seen[1], images)
        for value in seen_numeric:
            self.assertIsNot(value, images)
            if isinstance(value, tuple):
                for item in value:
                    self.assertIsNot(item, images)

        seen_numeric.clear()
        layer_without_converter = make_layer(None)
        with mock.patch.object(
            image_text_preprocessor_utils,
            "convert_preprocessing_numeric",
            side_effect=spy_convert,
        ):
            out = pack_image_text_inputs(
                layer_without_converter, ["hi"], images, None, None, 2
            )
        self.assertTrue(ops.is_tensor(out["images"]))
        self.assertTrue(any(val is images for val in seen_numeric))
