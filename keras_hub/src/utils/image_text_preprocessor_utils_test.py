from types import SimpleNamespace

import numpy as np
import pytest
from keras import ops

from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.image_text_preprocessor_utils import (
    pack_image_text_inputs,
)
from keras_hub.src.utils.image_text_preprocessor_utils import (
    prepare_python_text_inputs,
)
from keras_hub.src.utils.tensor_utils import tf


class ImageTextPreprocessorUtilsTest(TestCase):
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

    def test_pack_image_text_inputs(self):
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
        converted = np.ones((1, 4, 4, 3), dtype="float32")
        y = np.array([1, 0], dtype="int32")
        sw = ops.cast(ops.array([0.5, 1.0]), "bfloat16")
        converter_seen = []

        def fake_converter(x):
            converter_seen.append(x)
            return converted

        layer_with_converter = make_layer(fake_converter)
        x_out, y_out, sw_out = pack_image_text_inputs(
            layer_with_converter, ["hi"], images, y, sw, 2
        )
        self.assertLen(converter_seen, 1)
        self.assertIs(converter_seen[0], images)
        self.assertIs(x_out["images"], converted)
        self.assertIs(y_out, y)
        self.assertIs(sw_out, sw)

        none_out = pack_image_text_inputs(
            layer_with_converter, ["hi"], None, None, None, 2
        )
        self.assertIsNone(none_out["images"])
        self.assertLen(converter_seen, 1)

        layer_without_converter = make_layer(None)
        x_plain, y_plain, sw_plain = pack_image_text_inputs(
            layer_without_converter, ["hi"], images, y, sw, 2
        )
        self.assertIs(x_plain["images"], images)
        self.assertIs(y_plain, y)
        self.assertIs(sw_plain, sw)
