from unittest import mock

import grain
import keras
import numpy as np
import pytest

from keras_hub.src.models.sam3.sam3_image_converter import SAM3ImageConverter
from keras_hub.src.models.sam3.sam3_pc_image_segmenter_preprocessor import (
    SAM3PromptableConceptImageSegmenterPreprocessor,
)
from keras_hub.src.models.sam3.sam3_tokenizer import SAM3Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import tf


class SAM3PromptableConceptImageSegmenterPreprocessorTest(TestCase):
    def setUp(self):
        merges = ["v i", "s u", "a l</w>", "e a"]
        vocab = [
            "!",
            "!</w>",
            "a",
            "e",
            "i",
            "l</w>",
            "r</w>",
            "s",
            "u",
            "v",
            "vi",
            "su",
            "al</w>",
            "ea",
            "<|endoftext|>",
            "<|startoftext|>",
        ]
        vocab = sorted(set(vocab))
        self.vocab = {token: i for i, token in enumerate(vocab)}
        self.tokenizer = SAM3Tokenizer(vocabulary=self.vocab, merges=merges)
        self.image_converter = SAM3ImageConverter(
            image_size=(28, 28),
            scale=[1.0 / 255.0 / 0.5] * 3,
            offset=[-1.0] * 3,
            crop_to_aspect_ratio=False,
            antialias=True,
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.input_data = {
            "images": np.zeros((1, 28, 28, 3), dtype="float32"),
            "prompts": ["ear"],
            "boxes": np.array([[[0.0, 0.0, 14.0, 28.0]]], dtype="float32"),
            "box_labels": np.array([[1]], dtype="int32"),
        }

    def test_preprocessor_basics(self):
        expected_ids = [
            self.vocab["<|startoftext|>"],
            self.vocab["ea"],
            self.vocab["r</w>"],
            self.vocab["<|endoftext|>"],
            self.vocab["<|endoftext|>"],
            self.vocab["<|endoftext|>"],
            self.vocab["<|endoftext|>"],
            self.vocab["<|endoftext|>"],
        ]
        expected_mask = [True, True, True, True, False, False, False, False]
        self.run_preprocessing_layer_test(
            cls=SAM3PromptableConceptImageSegmenterPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output={
                "pixel_values": np.full((1, 28, 28, 3), -1.0, dtype="float32"),
                "token_ids": [expected_ids],
                "padding_mask": [expected_mask],
                "boxes": np.array(
                    [[[0.0, 0.25, 0.5, 0.5, 1.0]]], dtype="float32"
                ),
                "box_labels": np.array([[1]], dtype="int32"),
            },
        )

    def test_unbatched_and_batched_inputs(self):
        preprocessor = SAM3PromptableConceptImageSegmenterPreprocessor(
            **self.init_kwargs
        )
        image = np.zeros((28, 28, 3), dtype="float32")
        # Unbatched with scalar str, bytes, and 0-D array prompts.
        for prompt in ("ear", b"ear", np.array("ear")):
            out = preprocessor(
                {
                    "images": image,
                    "prompts": prompt,
                    "boxes": np.array(
                        [[0.0, 0.0, 14.0, 28.0]], dtype="float32"
                    ),
                    "box_labels": np.array([1], dtype="int32"),
                }
            )
            self.assertEqual(tuple(out["pixel_values"].shape), (28, 28, 3))
            self.assertEqual(tuple(out["token_ids"].shape), (8,))
            self.assertEqual(tuple(out["padding_mask"].shape), (8,))
            self.assertAllClose(
                out["boxes"],
                np.array([[0.0, 0.25, 0.5, 0.5, 1.0]], dtype="float32"),
            )
            self.assertAllEqual(out["box_labels"], [1])

        # Unbatched Python list boxes (docstring example).
        out_py_list = preprocessor(
            {
                "images": image,
                "prompts": "ear",
                "boxes": [[0, 0, 14, 28]],
                "box_labels": [1],
            }
        )
        self.assertEqual(tuple(out_py_list["pixel_values"].shape), (28, 28, 3))
        self.assertAllClose(
            out_py_list["boxes"],
            np.array([[0.0, 0.25, 0.5, 0.5, 1.0]], dtype="float32"),
        )
        self.assertAllEqual(out_py_list["box_labels"], [1])

        # Unbatched backend-tensor image (reaches `ops.expand_dims`).
        out_tensor_img = preprocessor(
            {"images": keras.ops.zeros((28, 28, 3), dtype="float32")}
        )
        self.assertEqual(
            tuple(out_tensor_img["pixel_values"].shape), (28, 28, 3)
        )
        self.assertEqual(tuple(out_tensor_img["boxes"].shape), (0, 5))

        # Mismatched batched prompts with unbatched image raises ValueError.
        with self.assertRaises(ValueError):
            preprocessor(
                {
                    "images": image,
                    "prompts": ["ear", "visual"],
                }
            )

        # Batched with dense (B, N, 4) and 5-column (B, N, 5) boxes.
        images = [
            np.zeros((28, 28, 3), dtype="float32"),
            np.zeros((28, 28, 3), dtype="float32"),
        ]
        batched = preprocessor(
            {
                "images": images,
                "prompts": np.array(["ear", "visual"]),
                "boxes": np.array(
                    [
                        [[0.0, 0.0, 14.0, 28.0]],
                        [[14.0, 0.0, 28.0, 14.0]],
                    ],
                    dtype="float32",
                ),
                "box_labels": np.array([[1], [0]], dtype="int32"),
            }
        )
        self.assertAllClose(
            batched["boxes"],
            np.array(
                [
                    [[0.0, 0.25, 0.5, 0.5, 1.0]],
                    [[1.0, 0.75, 0.25, 0.5, 0.5]],
                ],
                dtype="float32",
            ),
        )
        self.assertAllEqual(batched["box_labels"], [[1], [0]])

        # Explicit float64 / int64 box and label inputs.
        out_64 = preprocessor(
            {
                "images": np.zeros((2, 28, 28, 3), dtype="float32"),
                "prompts": ["ear", "visual"],
                "boxes": np.array(
                    [
                        [[0.0, 0.0, 14.0, 28.0]],
                        [[14.0, 0.0, 28.0, 14.0]],
                    ],
                    dtype="float64",
                ),
                "box_labels": np.array([[1], [0]], dtype="int64"),
            }
        )
        self.assertAllClose(out_64["boxes"], batched["boxes"])
        self.assertAllEqual(out_64["box_labels"], batched["box_labels"])
        if keras.backend.backend() != "jax":
            self.assertEqual(
                keras.backend.standardize_dtype(out_64["boxes"].dtype),
                "float64",
            )
            self.assertEqual(
                keras.backend.standardize_dtype(out_64["box_labels"].dtype),
                "int64",
            )

        # Dense 5-column boxes (e.g. from sam3_pc_image_segmenter_test.py).
        boxes_5col = np.array(
            [
                [[0.0, 0.0, 14.0, 28.0, 99.0]],
                [[14.0, 0.0, 28.0, 14.0, 99.0]],
            ],
            dtype="float32",
        )
        out_5col = preprocessor(
            {
                "images": np.zeros((2, 28, 28, 3), dtype="float32"),
                "prompts": ["ear", "visual"],
                "boxes": boxes_5col,
                "box_labels": np.array([[1], [0]], dtype="int32"),
            }
        )
        self.assertAllClose(out_5col["boxes"], batched["boxes"])

        # Multi-sample batched Grain pipeline preserves batch_indices [0, 1].
        grain_batch = {
            "images": np.zeros((2, 28, 28, 3), dtype="float32"),
            "prompts": ["ear", "visual"],
            "boxes": np.array(
                [
                    [[0.0, 0.0, 14.0, 28.0]],
                    [[14.0, 0.0, 28.0, 14.0]],
                ],
                dtype="float32",
            ),
            "box_labels": np.array([[1], [0]], dtype="int32"),
        }
        (grain_out,) = list(
            grain.MapDataset.source([grain_batch]).map(preprocessor)
        )
        assert_grain_safe_types(grain_out)
        self.assertAllClose(grain_out["boxes"], batched["boxes"])
        self.assertAllEqual(grain_out["box_labels"], batched["box_labels"])

    def test_optional_prompts_and_boxes(self):
        preprocessor = SAM3PromptableConceptImageSegmenterPreprocessor(
            **self.init_kwargs
        )
        images_batched = np.zeros((2, 28, 28, 3), dtype="float32")
        out_default = preprocessor({"images": images_batched})
        out_explicit = preprocessor(
            {"images": images_batched, "prompts": ["visual", "visual"]}
        )
        self.assertAllEqual(out_default["token_ids"], out_explicit["token_ids"])
        self.assertAllEqual(
            out_default["padding_mask"], out_explicit["padding_mask"]
        )
        self.assertEqual(tuple(out_default["boxes"].shape), (2, 0, 5))
        self.assertEqual(
            keras.backend.standardize_dtype(out_default["boxes"].dtype),
            "float32",
        )
        self.assertEqual(tuple(out_default["box_labels"].shape), (2, 0))
        self.assertEqual(
            keras.backend.standardize_dtype(out_default["box_labels"].dtype),
            "int32",
        )

        # Unbatched defaults.
        out_unbatched = preprocessor(
            {"images": np.zeros((28, 28, 3), dtype="float32")}
        )
        self.assertEqual(tuple(out_unbatched["boxes"].shape), (0, 5))
        self.assertEqual(tuple(out_unbatched["box_labels"].shape), (0,))

        # Empty batch (batch_size=0).
        out_empty_batch = preprocessor(
            {"images": np.zeros((0, 28, 28, 3), dtype="float32")}
        )
        self.assertEqual(
            tuple(out_empty_batch["pixel_values"].shape), (0, 28, 28, 3)
        )
        self.assertEqual(tuple(out_empty_batch["token_ids"].shape), (0, 8))
        self.assertEqual(tuple(out_empty_batch["padding_mask"].shape), (0, 8))
        self.assertEqual(tuple(out_empty_batch["boxes"].shape), (0, 0, 5))
        self.assertEqual(tuple(out_empty_batch["box_labels"].shape), (0, 0))

        # Custom sequence_length override.
        out_short = preprocessor(
            {"images": images_batched, "prompts": ["ear", "visual"]},
            sequence_length=5,
        )
        self.assertEqual(tuple(out_short["token_ids"].shape), (2, 5))
        self.assertEqual(tuple(out_short["padding_mask"].shape), (2, 5))

        # y and sample_weight passthrough (positional, keyword, tuple).
        x_out, y_out, sw_out = preprocessor(
            {"images": images_batched}, y=[1, 0], sample_weight=[0.5, 1.5]
        )
        self.assertEqual(tuple(x_out["pixel_values"].shape), (2, 28, 28, 3))
        self.assertAllEqual(y_out, [1, 0])
        self.assertAllEqual(sw_out, [0.5, 1.5])

        x_t, y_t, sw_t = preprocessor(
            ({"images": images_batched}, [1, 0], [0.5, 1.5])
        )
        self.assertAllEqual(y_t, [1, 0])
        self.assertAllEqual(sw_t, [0.5, 1.5])

        # boxes without box_labels raises ValueError (batched & unbatched).
        with self.assertRaises(ValueError):
            preprocessor(
                {
                    "images": images_batched,
                    "boxes": [[[0.0, 0.0, 14.0, 14.0]], [[0.0, 0.0, 7.0, 7.0]]],
                }
            )
        with self.assertRaises(ValueError):
            preprocessor(
                {
                    "images": np.zeros((28, 28, 3), dtype="float32"),
                    "boxes": [[0.0, 0.0, 14.0, 14.0]],
                }
            )

    def test_ragged_boxes_and_point_pad_value(self):
        preprocessor = SAM3PromptableConceptImageSegmenterPreprocessor(
            **self.init_kwargs, point_pad_value=-5
        )
        images = np.zeros((2, 28, 28, 3), dtype="float32")

        # Variable-length ragged Python lists (float).
        out = preprocessor(
            {
                "images": images,
                "boxes": [
                    [[0.0, 0.0, 14.0, 28.0]],
                    [[0.0, 0.0, 28.0, 28.0], [14.0, 14.0, 28.0, 28.0]],
                ],
                "box_labels": [[1], [1, 0]],
            }
        )
        self.assertAllClose(
            out["boxes"],
            np.array(
                [
                    [
                        [0.0, 0.25, 0.5, 0.5, 1.0],
                        [0.0, -5.0, -5.0, 0.0, 0.0],
                    ],
                    [
                        [1.0, 0.5, 0.5, 1.0, 1.0],
                        [1.0, 0.75, 0.75, 0.5, 0.5],
                    ],
                ],
                dtype="float32",
            ),
        )
        self.assertAllEqual(out["box_labels"], [[1, -5], [1, 0]])
        self.assertEqual(
            keras.backend.standardize_dtype(out["boxes"].dtype), "float32"
        )
        self.assertEqual(
            keras.backend.standardize_dtype(out["box_labels"].dtype), "int32"
        )

        # Ragged batch with an empty row.
        out_empty_row = preprocessor(
            {
                "images": images,
                "boxes": [[], [[0.0, 0.0, 14.0, 28.0]]],
                "box_labels": [[], [1]],
            }
        )
        self.assertAllClose(
            out_empty_row["boxes"],
            np.array(
                [
                    [[0.0, -5.0, -5.0, 0.0, 0.0]],
                    [[1.0, 0.25, 0.5, 0.5, 1.0]],
                ],
                dtype="float32",
            ),
        )
        self.assertAllEqual(out_empty_row["box_labels"], [[-5], [1]])

        # All-empty ragged rows.
        out_all_empty = preprocessor(
            {
                "images": images,
                "boxes": [[], []],
                "box_labels": [[], []],
            }
        )
        self.assertEqual(tuple(out_all_empty["boxes"].shape), (2, 0, 5))
        self.assertEqual(tuple(out_all_empty["box_labels"].shape), (2, 0))

        # List of variable-length np.ndarrays and Python int lists.
        out_np_list = preprocessor(
            {
                "images": images,
                "boxes": [
                    np.array([[0.0, 0.0, 14.0, 28.0]], dtype="float32"),
                    np.array(
                        [[0.0, 0.0, 28.0, 28.0], [14.0, 14.0, 28.0, 28.0]],
                        dtype="float32",
                    ),
                ],
                "box_labels": [
                    np.array([1], dtype="int32"),
                    np.array([1, 0], dtype="int32"),
                ],
            }
        )
        self.assertAllClose(out_np_list["boxes"], out["boxes"])
        self.assertAllEqual(out_np_list["box_labels"], out["box_labels"])

        out_int = preprocessor(
            {
                "images": images,
                "boxes": [
                    [[0, 0, 14, 28]],
                    [[0, 0, 28, 28], [14, 14, 28, 28]],
                ],
                "box_labels": [[1], [1, 0]],
            }
        )
        self.assertAllClose(out_int["boxes"], out["boxes"])
        self.assertAllEqual(out_int["box_labels"], out["box_labels"])

        # Ragged 5-column boxes match 4-column ragged boxes.
        out_ragged_5col = preprocessor(
            {
                "images": images,
                "boxes": [
                    [[0.0, 0.0, 14.0, 28.0, 99.0]],
                    [
                        [0.0, 0.0, 28.0, 28.0, 99.0],
                        [14.0, 14.0, 28.0, 28.0, 99.0],
                    ],
                ],
                "box_labels": [[1], [1, 0]],
            }
        )
        self.assertAllClose(out_ragged_5col["boxes"], out["boxes"])
        self.assertAllEqual(out_ragged_5col["box_labels"], out["box_labels"])

    def test_config_round_trip(self):
        preprocessor = SAM3PromptableConceptImageSegmenterPreprocessor(
            **self.init_kwargs, point_pad_value=-5
        )
        config = preprocessor.get_config()
        self.assertEqual(config["point_pad_value"], -5)
        restored = SAM3PromptableConceptImageSegmenterPreprocessor.from_config(
            config
        )
        self.assertEqual(restored.point_pad_value, -5)
        temp_dir = self.get_temp_dir()
        preprocessor.tokenizer.save_assets(temp_dir)
        restored.tokenizer.load_assets(temp_dir)
        sample = {
            "images": np.zeros((2, 28, 28, 3), dtype="float32"),
            "boxes": [
                [[0.0, 0.0, 14.0, 28.0]],
                [[0.0, 0.0, 28.0, 28.0], [14.0, 14.0, 28.0, 28.0]],
            ],
            "box_labels": [[1], [1, 0]],
        }
        self.assertAllClose(restored(sample), preprocessor(sample))

    @pytest.mark.requires_tf
    def test_dispatcher_routing(self):
        # Eager default uses `_call_python`.
        py_layer = SAM3PromptableConceptImageSegmenterPreprocessor(
            **self.init_kwargs
        )
        with mock.patch.object(
            py_layer, "_call_tf", side_effect=AssertionError("should not call")
        ):
            py_out = py_layer(self.input_data)

        # `_allow_python_workflow=False` uses `_call_tf` (batched & unbatched).
        tf_layer = SAM3PromptableConceptImageSegmenterPreprocessor(
            **self.init_kwargs, _allow_python_workflow=False
        )
        unbatched = {
            "images": np.zeros((28, 28, 3), dtype="float32"),
            "prompts": "ear",
            "boxes": np.array([[0.0, 0.0, 14.0, 28.0]], dtype="float32"),
            "box_labels": np.array([1], dtype="int32"),
        }
        with mock.patch.object(
            tf_layer,
            "_call_python",
            side_effect=AssertionError("should not call"),
        ):
            tf_out = tf_layer(self.input_data)
            tf_unbatched = tf_layer(unbatched)
        self.assertAllClose(py_out, tf_out)
        self.assertAllClose(py_layer(unbatched), tf_unbatched)

        # `@tf.function` and `tf.data.Dataset.map` route to `_call_tf`.
        with mock.patch.object(
            py_layer,
            "_call_python",
            side_effect=AssertionError("should not call"),
        ):
            fn = tf.function(lambda inp: py_layer(inp))
            fn_out = fn(
                {
                    "images": tf.zeros((1, 28, 28, 3), dtype=tf.float32),
                    "prompts": tf.constant(["ear"]),
                    "boxes": tf.constant(
                        [[[0.0, 0.0, 14.0, 28.0]]], dtype=tf.float32
                    ),
                    "box_labels": tf.constant([[1]], dtype=tf.int32),
                }
            )
            self.assertAllClose(fn_out, py_out)

            ds = tf.data.Dataset.from_tensor_slices(self.input_data)
            ds_out = ds.batch(1).map(py_layer).get_single_element()
            self.assertAllClose(ds_out, py_out)

        # `tf.RaggedTensor` boxes in both Python eager and TF workflows.
        ragged_sample = {
            "images": tf.zeros((2, 28, 28, 3), dtype=tf.float32),
            "prompts": tf.constant(["ear", "visual"]),
            "boxes": tf.ragged.constant(
                [
                    [[0.0, 0.0, 14.0, 28.0]],
                    [[0.0, 0.0, 28.0, 28.0], [14.0, 14.0, 28.0, 28.0]],
                ],
                dtype=tf.float32,
            ),
            "box_labels": tf.ragged.constant([[1], [1, 0]], dtype=tf.int32),
        }
        self.assertAllClose(py_layer(ragged_sample), tf_layer(ragged_sample))

        # Tuple prompts match across Python eager and TF workflows.
        tuple_prompts = {
            "images": np.zeros((2, 28, 28, 3), dtype="float32"),
            "prompts": ("ear", "visual"),
        }
        self.assertAllClose(py_layer(tuple_prompts), tf_layer(tuple_prompts))
