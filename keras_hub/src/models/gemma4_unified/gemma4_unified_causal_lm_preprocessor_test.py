import os

import keras
import numpy as np
import pytest

from keras_hub.src.models.gemma4.gemma4_causal_lm_preprocessor import (
    Gemma4CausalLMPreprocessor,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_converter import (
    Gemma4UnifiedAudioConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm_preprocessor import (  # noqa: E501
    Gemma4UnifiedCausalLMPreprocessor,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm_preprocessor import (  # noqa: E501
    _get_num_vision_tokens,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (
    Gemma4UnifiedImageConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_tokenizer import (
    Gemma4UnifiedTokenizer,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_video_converter import (
    Gemma4UnifiedVideoConverter,
)
from keras_hub.src.tests.mocks.mock_gemma4_tokenizer import MockGemma4Tokenizer
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    raw_image_preprocessor_kwargs,
)
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    save_tiny_unified_preset,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class Gemma4UnifiedCausalLMPreprocessorTest(TestCase):
    def test_image_truncation_raises(self):
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            sequence_length=8,
            num_vision_tokens_per_image=5,
            max_images_per_prompt=1,
        )
        with self.assertRaisesRegex(
            ValueError,
            "Image placeholders were truncated. "
            "Please raise `sequence_length`.",
        ):
            preprocessor.generate_preprocess(
                {
                    "prompts": ["a b c d e f g h i j k l <|image|> text"],
                    "images": [np.zeros((1, 16, 16, 3), dtype="float32")],
                }
            )

    @pytest.mark.requires_tf
    def test_tf_data_map(self):
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            sequence_length=300,
            num_vision_tokens_per_image=10,
        )
        # Test 1: preprocessor (training mode) with prompts, responses, images
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["<|image|> text", "text <|image|>"],
                "responses": ["response 1", "response 2"],
                "images": [tf.zeros([1, 16, 16, 3]), tf.zeros([1, 16, 16, 3])],
            }
        ).batch(2)
        ds = ds.map(preprocessor)
        for batch in ds:
            self.assertIn("token_ids", batch[0])
            self.assertIsNotNone(batch[1])  # labels

        # Test 2: generate_preprocess with prompts and images only
        ds_gen = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["<|image|> text", "text <|image|>"],
                "images": [tf.zeros([1, 16, 16, 3]), tf.zeros([1, 16, 16, 3])],
            }
        ).batch(2)
        ds_gen = ds_gen.map(preprocessor.generate_preprocess)
        for batch in ds_gen:
            self.assertIn("token_ids", batch)

        # Test 3: a dataset of plain strings is a dataset of prompts, as on
        # the eager path, and trains with shifted labels.
        text_ds = tf.data.Dataset.from_tensor_slices(["hello", "world"]).batch(
            2
        )
        x, y, sw = next(iter(text_ds.map(self.text_preprocessor)))
        eager_x, eager_y, eager_sw = self.text_preprocessor(["hello", "world"])
        self.assertAllEqual(x["token_ids"], eager_x["token_ids"])
        self.assertAllEqual(y, eager_y)
        self.assertAllEqual(sw, eager_sw)

    @pytest.mark.requires_tf
    def test_tf_data_no_responses_returns_labels(self):
        # `CausalLMPreprocessor` contract on the `tf.data` path: without
        # `responses`, y is the shifted prompt and every real token counts.
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer, **raw_image_preprocessor_kwargs()
        )
        cases = {
            "prompts_only": {"prompts": ["the quick", "brown fox jumped"]},
            "prompts_and_image": {
                "prompts": ["the <|image|> quick", "<|image|> fox"],
                "images": np.ones((2, 1, 16, 16, 3), dtype="float32"),
            },
        }
        for name, data in cases.items():
            ds = tf.data.Dataset.from_tensor_slices(data).batch(2)
            x, y, sw = next(iter(ds.map(preprocessor)))
            eager_x, eager_y, eager_sw = preprocessor(data)
            # Every model input matches, not just `token_ids`.
            self._assert_outputs_equal(x, eager_x, msg=name)
            self.assertAllEqual(y, eager_y, msg=name)
            self.assertAllEqual(sw, eager_sw, msg=name)
            self.assertAllEqual(
                sw, keras.ops.convert_to_numpy(y) != 0, msg=name
            )

    @pytest.mark.requires_tf
    def test_tf_data_no_responses_vision_token_in_label_slot_raises(self):
        # Labels pack `sequence_length + 1` tokens and x drops the last one.
        # Without an end token, 59 words put the image's 4th token (of 4)
        # in that dropped slot: eager raises, and tf.data must too instead
        # of returning a truncated image.
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            add_end_token=False,
            **raw_image_preprocessor_kwargs(),
        )
        data = {
            "prompts": [" ".join(["the"] * 59) + " <|image|>"],
            "images": np.ones((1, 1, 16, 16, 3), dtype="float32"),
        }
        with self.assertRaisesRegex(ValueError, "truncated"):
            preprocessor(data)
        ds = tf.data.Dataset.from_tensor_slices(data).batch(1)
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "truncated"
        ):
            next(iter(ds.map(preprocessor)))

    def _assert_outputs_equal(self, actual, expected, msg):
        actual = {k: keras.ops.convert_to_numpy(v) for k, v in actual.items()}
        expected = {
            k: keras.ops.convert_to_numpy(v) for k, v in expected.items()
        }
        self.assertEqual(sorted(actual), sorted(expected), msg=msg)
        for key, value in expected.items():
            check = (
                self.assertAllClose
                if np.issubdtype(value.dtype, np.floating)
                else self.assertAllEqual
            )
            check(actual[key], value, msg=f"{msg}: {key}")

    @pytest.mark.requires_tf
    def test_tf_data_ragged_image_counts(self):
        # A ragged `tf.data` batch pads row 0 with an all-zero image; that
        # slot must be marked as padding, not counted as a second image.
        # 16x16 images give 4 soft tokens each with these kwargs.
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer, **raw_image_preprocessor_kwargs()
        )
        real = np.full((3, 16, 16, 3), 100.0, dtype="float32")
        images = tf.RaggedTensor.from_row_lengths(
            values=tf.constant(real), row_lengths=[1, 2]
        )
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["<|image|> a", "<|image|> b <|image|>"],
                "images": images,
            }
        ).ragged_batch(2)
        out = next(iter(ds.map(preprocessor.generate_preprocess)))
        pos = keras.ops.convert_to_numpy(out["pixel_position_ids"])
        self.assertTrue(np.all(pos[0, 1] == -1))
        self.assertTrue(np.all(pos[1, :, :, 0] >= 0))
        vision_tokens = np.sum(
            keras.ops.convert_to_numpy(out["vision_mask"]), axis=-1
        )
        self.assertAllEqual(vision_tokens, [4, 8])

        # Rank-4 ragged batch of different-size single images: one image per
        # row, so nothing is masked.
        mixed = tf.ragged.stack(
            [
                tf.ones((16, 16, 3), dtype="float32"),
                tf.ones((12, 24, 3), dtype="float32"),
            ]
        )
        ds = tf.data.Dataset.from_tensor_slices(
            {"prompts": ["<|image|> a", "<|image|> b"], "images": mixed}
        ).ragged_batch(2)
        out = next(iter(ds.map(preprocessor.generate_preprocess)))
        pos = keras.ops.convert_to_numpy(out["pixel_position_ids"])
        self.assertTrue(np.all(np.any(pos[:, 0, :, 0] >= 0, axis=-1)))

        # Two images for one placeholder is rejected.
        ds = tf.data.Dataset.from_tensor_slices(
            {"prompts": ["<|image|> a", "b <|image|>"], "images": images}
        ).ragged_batch(2)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            next(iter(ds.map(preprocessor.generate_preprocess)))

    def _check_per_sample_image_counts(self, expand):
        """`expand(preprocessor, prompts, pos)` -> (list of str, totals)."""
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            sequence_length=300,
            num_vision_tokens_per_image=50,
        )
        # 2 samples, one image each: 20 and 30 valid soft tokens.
        pixel_position_ids = np.array(
            [
                [[[1, 1]] * 20 + [[-1, -1]] * 30],
                [[[1, 1]] * 30 + [[-1, -1]] * 20],
            ],
            dtype="int32",
        )
        expanded_str, totals = expand(
            preprocessor, ["<|image|> A", "<|image|> B"], pixel_position_ids
        )

        self.assertEqual(
            expanded_str[0].count(preprocessor.image_placeholder), 20
        )
        self.assertEqual(
            expanded_str[1].count(preprocessor.image_placeholder), 30
        )
        self.assertAllEqual(totals, [20, 30])
        # text after image survives
        self.assertTrue(expanded_str[0].endswith(" A"))
        self.assertTrue(expanded_str[1].endswith(" B"))

    def test_per_sample_image_counts(self):
        self._check_per_sample_image_counts(
            lambda pre, prompts, pos: pre._expand_image_prompt_python(
                prompts, pos
            )
        )

    @pytest.mark.requires_tf
    def test_per_sample_image_counts_tf_graph(self):
        def expand(pre, prompts, pos):
            fn = tf.function(pre._expand_image_prompt)
            out, totals = fn(tf.constant(prompts), tf.constant(pos))
            return [s.decode("utf-8") for s in out.numpy()], totals.numpy()

        self._check_per_sample_image_counts(expand)

    def setUp(self):
        self.tokenizer = MockGemma4Tokenizer()

        # === Text Preprocessor ===
        self.init_text_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": None,
            "sequence_length": 8,
            "max_images_per_prompt": 0,
            "num_vision_tokens_per_image": 0,
        }
        self.text_preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=None,
            sequence_length=100,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )

        # === Text + Image Preprocessor ===
        self.image_converter = Gemma4UnifiedImageConverter(patch_size=4)
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 20,
            "max_images_per_prompt": 2,
            "num_vision_tokens_per_image": 5,
        }

    def test_text_preprocessor_basics(self):
        input_data = {
            "prompts": ["the quick brown fox"],
            "responses": ["round"],
        }
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs
        )
        self.run_serialization_test(preprocessor)

        output = preprocessor(input_data)

        expected_output_batched = (
            {
                "token_ids": [[1, 9, 14, 10, 12, 15, 2, 0]],
                "padding_mask": [[1, 1, 1, 1, 1, 1, 1, 0]],
                "position_ids": [[0, 1, 2, 3, 4, 5, 6, 7]],
            },
            [[9, 14, 10, 12, 15, 2, 0, 0]],  # Labels shifted.
            [[0, 0, 0, 0, 1, 1, 0, 0]],  # Zero out unlabeled examples.
        )

        self.assertAllClose(output, expected_output_batched)

    def test_preprocessor_basics(self):
        input_data = {
            "prompts": ["the quick brown fox <|image|>"],
            "responses": ["round"],
            "pixel_values": np.ones((1, 1, 1, 48), dtype="float32"),
            "pixel_position_ids": np.ones((1, 1, 1, 2), dtype="int32"),
        }
        output = self.run_preprocessing_layer_test(
            cls=Gemma4UnifiedCausalLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=input_data,
            return_output=True,
        )

        expected_output = [
            {
                "vision_indices": [[6] + [0] * 9],
                "vision_mask": [[0] * 6 + [1] * 1 + [0] * 13],
                "token_ids": [
                    [1, 9, 14, 10, 12, 4] + [8] * 1 + [5, 15, 2] + [0] * 10
                ],
                "padding_mask": [[1] * 10 + [0] * 10],
            },
            [
                [9, 14, 10, 12, 4] + [8] * 1 + [5, 15, 2] + [0] * 11
            ],  # Labels shifted.
            [[0] * 7 + [1] * 2 + [0] * 11],  # Zero out unlabeled examples.
        ]

        # Check pixel_values shape.
        self.assertAllEqual(output[0]["pixel_values"].shape, [1, 1, 1, 48])

        # Check the remaining values.
        del output[0]["pixel_values"]
        del output[0]["pixel_position_ids"]
        for key in expected_output[0].keys():
            self.assertAllEqual(output[0][key], expected_output[0][key])
        self.assertAllEqual(output[1], expected_output[1])
        self.assertAllEqual(output[2], expected_output[2])

    def test_text_no_start_end_token(self):
        input_data = {
            "prompts": ["the quick brown fox"] * 4,
            "responses": ["round"] * 4,
        }
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs,
            add_start_token=False,
            add_end_token=False,
        )
        x, y, sw = preprocessor(input_data)
        self.assertAllEqual(x["token_ids"], [[9, 14, 10, 12, 15, 0, 0, 0]] * 4)
        self.assertAllEqual(x["padding_mask"], [[1, 1, 1, 1, 1, 0, 0, 0]] * 4)
        self.assertAllEqual(y, [[14, 10, 12, 15, 0, 0, 0, 0]] * 4)
        self.assertAllEqual(sw, [[0, 0, 0, 1, 0, 0, 0, 0]] * 4)

    def test_text_generate_preprocess(self):
        input_data = "the quick brown fox"
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs
        )
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(x["token_ids"], [1, 9, 14, 10, 12, 0, 0, 0])
        self.assertAllEqual(x["padding_mask"], [1, 1, 1, 1, 1, 0, 0, 0])

    def test_generate_preprocess(self):
        input_data = {
            "prompts": "the quick brown fox <|image|>",
            "pixel_values": np.ones((1, 1, 48), dtype="float32"),
            "pixel_position_ids": np.ones((1, 1, 2), dtype="int32"),
        }
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(
            x["token_ids"],
            [1, 9, 14, 10, 12, 4] + [8] * 1 + [5] + [0] * 12,
        )
        self.assertAllEqual(x["padding_mask"], [1] * 8 + [0] * 12)
        self.assertAllEqual(x["vision_indices"], [6] + [0] * 9)
        self.assertAllEqual(x["vision_mask"], [0] * 6 + [1] * 1 + [0] * 13)
        self.assertAllEqual(x["pixel_values"].shape, [1, 1, 48])

    def test_text_generate_postprocess(self):
        input_data = {
            "token_ids": [1, 9, 14, 10, 12, 0, 0, 0],
            "padding_mask": [1, 1, 1, 1, 1, 0, 0, 0],
        }
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs
        )
        x = preprocessor.generate_postprocess(input_data)
        self.assertAllEqual(x, "the quick brown fox")

    def test_text_only_predict(self):
        # A training call without `responses` follows the
        # `CausalLMPreprocessor` contract: `(x, y, sample_weight)` with y the
        # shifted prompt and every real token weighted.
        x, y, sw = self.text_preprocessor({"prompts": ["hello world"]})
        seq_len = self.text_preprocessor.sequence_length
        token_ids = keras.ops.convert_to_numpy(x["token_ids"])
        padding_mask = keras.ops.convert_to_numpy(x["padding_mask"])
        y = keras.ops.convert_to_numpy(y)
        sw = keras.ops.convert_to_numpy(sw)
        self.assertEqual(token_ids.shape[-1], seq_len)
        self.assertEqual(y.shape[-1], seq_len)
        self.assertAllEqual(y[:, :-1], token_ids[:, 1:])
        self.assertAllEqual(sw[:, :-1], padding_mask[:, 1:])
        self.assertTrue(np.any(sw))

        # Prompt plus image dict, no responses.
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(**self.init_kwargs)
        out = preprocessor(
            {
                "prompts": ["the quick brown fox <|image|>"],
                "pixel_values": np.ones((1, 1, 1, 48), dtype="float32"),
                "pixel_position_ids": np.ones((1, 1, 1, 2), dtype="int32"),
            }
        )
        self.assertIsInstance(out, tuple)
        self.assertLen(out, 3)
        self.assertIn("vision_mask", out[0])

    def test_backend_tensor_images(self):
        # F5 regression: a list of backend tensors next to string prompts
        # must not trip Keras' "cannot mix tensors and non-tensors" guard
        # in `Layer.__call__`, and must reach `generate_preprocess` even
        # though its decorator calls `np.array` on lists first. On torch
        # with CUDA the tensors live on the GPU; on TensorFlow an eager
        # `tf.Tensor` is the backend tensor.
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer, **raw_image_preprocessor_kwargs()
        )
        prompts = ["<|image|> a", "<|image|> b"]
        images = [keras.ops.zeros((16, 16, 3)), keras.ops.zeros((16, 16, 3))]
        x = {"prompts": prompts, "images": images}
        # A training call without `responses` returns `(x, y, sw)`.
        out = preprocessor(x)[0]
        self.assertEqual(out["pixel_values"].shape[0], 2)
        out = preprocessor.generate_preprocess(x)
        self.assertIn("vision_mask", out)
        if keras.config.backend() == "tensorflow":
            # Every leaf eager, the form `next(iter(dataset))` yields: string
            # tensors must be coerced together with the images or the dict
            # becomes a tensor / non-tensor mix.
            x = {
                "prompts": tf.constant(prompts),
                "images": tf.zeros([2, 16, 16, 3]),
            }
            out = preprocessor(x)[0]
            self.assertEqual(out["pixel_values"].shape[0], 2)

    def test_eager_scalar_string_tensors(self):
        # TF backend: eager string tensors are handed over as Python values,
        # so a rank-0 prompt still takes the unbatched path in `call` and
        # comes back with rank-1 token ids. Keeping the 0-d object array
        # instead raises inside `call`.
        if keras.config.backend() != "tensorflow":
            self.skipTest("Eager `tf.Tensor`s are backend tensors on TF only.")
        x = {
            "prompts": tf.constant("hello world"),
            "responses": tf.constant("a b"),
        }
        out = self.text_preprocessor(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 3)
        self.assertEqual(
            tuple(out[0]["token_ids"].shape),
            (self.text_preprocessor.sequence_length,),
        )

    def test_explicit_labels_pass_through_without_responses(self):
        # Without `responses` an explicitly supplied `(x, y, sample_weight)`
        # is returned unchanged rather than silently dropped.
        y_in = np.array([[7, 8, 9, 10]], dtype="int32")
        sw_in = np.array([[0, 1, 1, 0]], dtype="int32")
        x_in = {"prompts": ["hello world"]}
        out = self.text_preprocessor((x_in, y_in, sw_in))
        self.assertIsInstance(out, tuple)
        x, y, sw = out
        self.assertIn("token_ids", x)
        self.assertAllEqual(y, y_in)
        self.assertAllEqual(sw, sw_in)

        preprocessor = Gemma4UnifiedCausalLMPreprocessor(**self.init_kwargs)
        x_in = {
            "prompts": ["the quick brown fox <|image|>"],
            "pixel_values": np.ones((1, 1, 1, 48), dtype="float32"),
            "pixel_position_ids": np.ones((1, 1, 1, 2), dtype="int32"),
        }
        # No `y`: labels are generated from the prompt.
        x, y, sw = preprocessor(x_in)
        self.assertAllEqual(
            keras.ops.convert_to_numpy(y)[:, :-1],
            keras.ops.convert_to_numpy(x["token_ids"])[:, 1:],
        )
        out = preprocessor((x_in, y_in, sw_in))
        self.assertIsInstance(out, tuple)
        x, y, sw = out
        self.assertIn("vision_mask", x)
        self.assertAllEqual(y, y_in)
        self.assertAllEqual(sw, sw_in)

        # With `responses`, labels still come from the responses even when an
        # explicit `y` is passed.
        with_resp = {"prompts": ["hello world"], "responses": ["a b"]}
        expected = self.text_preprocessor(with_resp)
        x, y, sw = self.text_preprocessor((with_resp, y_in, sw_in))
        self.assertAllEqual(x["token_ids"], expected[0]["token_ids"])
        self.assertAllEqual(y, expected[1])
        self.assertAllEqual(sw, expected[2])

    def test_generate_preprocess_positional_sequence_length(self):
        # Same signature as `CausalLMPreprocessor.generate_preprocess`.
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs
        )
        positional = preprocessor.generate_preprocess("the quick brown fox", 12)
        keyword = preprocessor.generate_preprocess(
            "the quick brown fox", sequence_length=12
        )
        self.assertEqual(positional["token_ids"].shape[-1], 12)
        self.assertAllEqual(positional["token_ids"], keyword["token_ids"])

    def test_flat_ragged_list_validation(self):
        # F6 Regression: flat ragged list with wrong prompt counts
        # should raise ValueError
        img = np.zeros([16, 16, 3])
        x = {
            "prompts": ["<|image|> a <|image|>", "b"],
            "images": [img, img],
        }
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(**self.init_kwargs)
        with self.assertRaisesRegex(
            ValueError, "Prompt 0 has 2 .*placeholders but 1 images"
        ):
            preprocessor(x)
        # More images than placeholders is rejected too (HF
        # `Gemma4UnifiedProcessor.validate_inputs`).
        with self.assertRaisesRegex(ValueError, "but 2 images were provided"):
            preprocessor({"prompts": ["<|image|> a"], "images": [[img, img]]})

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            input_data = {
                "prompts": ["hello world", "this is testing"],
                "responses": [""],
            }
            self.text_preprocessor(input_data)
        with self.assertRaises(ValueError):
            input_data = {
                "prompts": ["hello world", "this is testing"],
                "responses": ["hello", "", ""],
            }
            self.text_preprocessor(input_data)

    def test_text_input_dummy_pixel_values_shape(self):
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(**self.init_kwargs)
        model_patch_size = self.image_converter.model_patch_size
        expected_patch_dim = 3 * model_patch_size**2

        input_data = {
            "prompts": ["the quick brown fox"],
            "responses": ["round"],
        }
        output = preprocessor(input_data)
        pixel_values = output[0]["pixel_values"]
        pixel_position_ids = output[0]["pixel_position_ids"]

        self.assertEqual(pixel_values.shape[1], 0)
        self.assertEqual(pixel_values.shape[3], expected_patch_dim)
        self.assertEqual(pixel_position_ids.shape[1], 0)
        self.assertEqual(pixel_position_ids.shape[3], 2)

    def test_video_preprocessor_basics(self):
        video_converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            num_frames=2,
            max_soft_tokens=2,
        )
        init_video_kwargs = {
            "tokenizer": self.tokenizer,
            "video_converter": video_converter,
            "sequence_length": 30,
            "num_frames_per_video": 2,
            "num_vision_tokens_per_frame": 2,
        }

        input_data = {
            "prompts": ["the quick brown fox <|video|>"],
            "responses": ["round"],
            "videos": np.ones((1, 2, 4, 4, 3), dtype="float32"),
        }

        preprocessor = Gemma4UnifiedCausalLMPreprocessor(**init_video_kwargs)
        output = preprocessor(input_data)

        self.assertIn("pixel_values", output[0])
        self.assertIn("pixel_position_ids", output[0])
        self.assertIn("vision_mask", output[0])

        import keras

        vision_mask = output[0]["vision_mask"]
        self.assertEqual(int(keras.ops.sum(vision_mask)), 2)

    def _check_video_metadata_timestamps(self, expand):
        """`expand(preprocessor, prompts)` -> expanded prompt strings."""
        video_converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            num_frames=2,
            max_soft_tokens=2,
        )
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            video_converter=video_converter,
            sequence_length=100,
            num_frames_per_video=2,
            num_vision_tokens_per_frame=1,
            video_fps=1.0,
        )

        prompts = ["<|video|>"]

        # === Default (no metadata): sequential [0, 1] at fps=1.0 ===
        expanded_default_str = expand(preprocessor, prompts)[0]
        self.assertIn("00:00", expanded_default_str)
        self.assertIn("00:01", expanded_default_str)

        # === With video_metadata: frames_indices=[0, 60], fps=1.0 ===
        preprocessor.video_metadata = [{"frames_indices": [0, 60], "fps": 1.0}]
        expanded_meta_str = expand(preprocessor, prompts)[0]
        self.assertIn("00:00", expanded_meta_str)
        self.assertIn("01:00", expanded_meta_str)
        self.assertNotIn("00:01", expanded_meta_str)

        # === Fallback restores default after clearing video_metadata ===
        preprocessor.video_metadata = None
        expanded_cleared = expand(preprocessor, prompts)[0]
        self.assertEqual(expanded_cleared, expanded_default_str)

    def test_video_metadata_timestamps(self):
        """video_metadata attribute produces correct per-frame timestamps."""
        self._check_video_metadata_timestamps(
            lambda pre, prompts: pre._expand_video_prompt_python(prompts, None)
        )

    @pytest.mark.requires_tf
    def test_video_metadata_timestamps_tf_graph(self):
        # A fresh `tf.function` per call retraces, so each call sees the
        # current `video_metadata`.
        def expand(pre, prompts):
            fn = tf.function(lambda p: pre._expand_video_prompt(p, None))
            out = fn(tf.constant(prompts))
            return [s.decode("utf-8") for s in out.numpy()]

        self._check_video_metadata_timestamps(expand)

    def _sampled_video_preprocessor(self, **kwargs):
        return Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            video_converter=Gemma4UnifiedVideoConverter(
                patch_size=4,
                max_soft_tokens=4,
                pooling_kernel_size=3,
                num_frames=32,
            ),
            num_frames_per_video=32,
            num_vision_tokens_per_frame=4,
            video_fps=24.0,
            sequence_length=16,
            **kwargs,
        )

    @pytest.mark.requires_tf
    def test_video_placeholder_truncation_tf_data(self):
        # 8 frames x 4 tokens = 32 video tokens cannot fit in 16 tokens.
        preprocessor = self._sampled_video_preprocessor()
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["<|video|>"],
                "videos": np.ones((1, 8, 24, 24, 3), dtype="float32"),
            }
        ).batch(1)
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "Video placeholders were truncated"
        ):
            next(iter(ds.map(preprocessor.generate_preprocess)))

    @pytest.mark.requires_tf
    def test_video_placeholder_truncation_eager_tf_workflow(self):
        # The TF workflow outside `tf.function` raises `ValueError`, as the
        # Python path does, and names the media kind.
        preprocessor = self._sampled_video_preprocessor(
            _allow_python_workflow=False
        )
        with self.assertRaisesRegex(
            ValueError, "Video placeholders were truncated"
        ):
            preprocessor.generate_preprocess(
                {
                    "prompts": ["<|video|>"],
                    "videos": np.ones((1, 8, 24, 24, 3), dtype="float32"),
                }
            )

    @pytest.mark.requires_tf
    def test_tf_data_dynamic_batch_video_truncation_per_row(self):
        # Row 0's video fits (1 frame, 4 tokens); row 1's (8 frames, 32
        # tokens) does not. With a dynamic batch dim each row must still be
        # checked against its own count, as on the eager path.
        def make():
            preprocessor = self._sampled_video_preprocessor()
            preprocessor.video_metadata = [
                {"frames_indices": [0], "fps": 24.0},
                {"frames_indices": list(range(8)), "fps": 24.0},
            ]
            return preprocessor

        data = {
            "prompts": ["<|video|>", "<|video|>"],
            "videos": np.ones((2, 8, 24, 24, 3), dtype="float32"),
        }
        with self.assertRaisesRegex(
            ValueError, "Video placeholders were truncated"
        ):
            make().generate_preprocess(data)
        ds = tf.data.Dataset.from_tensor_slices(data).batch(2)
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "Video placeholders were truncated"
        ):
            next(iter(ds.map(make().generate_preprocess)))

    def test_video_list_sampled_timestamps_and_truncation(self):
        preprocessor = self._sampled_video_preprocessor()
        # A 1-element list holding one 4-D video is that video: 8 frames,
        # not 1.
        video_8 = np.ones((8, 24, 24, 3), dtype="float32")
        self.assertEqual(
            preprocessor._default_frame_indices([video_8]), list(range(8))
        )

        # Without metadata, timestamps come from the frames the converter
        # samples: a 120-frame clip at 24 fps reaches 00:04, not 00:01.
        clip_120 = np.zeros((120, 8, 8, 3), dtype="float32")
        expanded = preprocessor._expand_video_prompt_python(
            ["<|video|>"], [clip_120]
        )[0]
        self.assertIn("00:04", expanded)
        # Sampled frames 0, 3, 7, 11, 15, 18, 22 fall in the first second.
        self.assertEqual(expanded.count("00:00"), 7)

        # 8 frames x 4 tokens = 32 video tokens cannot fit in 16 tokens.
        with self.assertRaisesRegex(
            ValueError, "Video placeholders were truncated"
        ):
            preprocessor.generate_preprocess(
                {"prompts": ["<|video|>"], "videos": video_8[np.newaxis]}
            )

    def test_text_only_rejects_videos_and_audio_mel(self):
        for key, value in (
            ("videos", np.ones((1, 2, 8, 8, 3), dtype="float32")),
            ("audio_mel", np.ones((1, 1, 4, 8), dtype="float32")),
        ):
            with self.assertRaisesRegex(ValueError, key):
                self.text_preprocessor({"prompts": ["hello"], key: value})
            with self.assertRaisesRegex(ValueError, key):
                self.text_preprocessor.generate_preprocess(
                    {"prompts": ["hello"], key: value}
                )

    @pytest.mark.requires_tf
    def test_text_only_rejects_videos_and_audio_mel_tf_data(self):
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["hello"],
                "videos": np.ones((1, 2, 8, 8, 3), dtype="float32"),
            }
        ).batch(1)
        with self.assertRaisesRegex(ValueError, "videos"):
            ds.map(self.text_preprocessor)

    def test_subclass_tokenizer_cls_and_default_audio_feat_size(self):
        self.assertTrue(
            issubclass(
                Gemma4UnifiedCausalLMPreprocessor, Gemma4CausalLMPreprocessor
            )
        )
        self.assertIs(
            Gemma4UnifiedCausalLMPreprocessor.tokenizer_cls,
            Gemma4UnifiedTokenizer,
        )
        p = Gemma4UnifiedCausalLMPreprocessor(tokenizer=self.tokenizer)
        self.assertEqual(p.audio_input_feat_size, 640)

    @pytest.mark.requires_tf
    def test_tf_data_image_batch_with_video_converter_attached(self):
        """Image-only tf.data.map succeeds when video_converter is attached."""
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=Gemma4UnifiedImageConverter(
                patch_size=4, max_soft_tokens=4, pooling_kernel_size=2
            ),
            video_converter=Gemma4UnifiedVideoConverter(
                patch_size=4,
                max_soft_tokens=2,
                pooling_kernel_size=2,
                num_frames=2,
            ),
            sequence_length=64,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=4,
        )
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["<|image|> the", "the <|image|>"],
                "images": np.ones((2, 1, 16, 16, 3), dtype="float32"),
            }
        ).batch(2)
        for batch in ds.map(preprocessor.generate_preprocess):
            self.assertIn("vision_indices", batch)

    def test_variable_size_images_and_max_images_truncation(self):
        """Per-image conversion avoids spatial zero-pad and truncates extras."""
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=Gemma4UnifiedImageConverter(
                patch_size=4, max_soft_tokens=4, pooling_kernel_size=3
            ),
            sequence_length=64,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=4,
        )
        img_sq = np.ones((24, 24, 3), dtype="float32")
        img_wide = np.ones((12, 30, 3), dtype="float32")
        out = preprocessor._preprocess_images(
            [[img_sq, img_wide]], batched=True
        )
        pos = keras.ops.convert_to_numpy(out["pixel_position_ids"])
        counts = [int(np.sum(pos[0, i, :, 0] >= 0)) for i in range(2)]
        # target_px = 4 * 9 * 16 = 576, side_mult = 12:
        # (24, 24) -> (24, 24) = 4 soft tokens;
        # (12, 30) -> (12, 36) = 3 soft tokens (spatial zero-pad gave [2, 2]).
        self.assertEqual(counts, [4, 3])

        out_trunc = preprocessor._preprocess_images(
            [[img_sq, img_sq, img_sq]], batched=True
        )
        self.assertEqual(out_trunc["pixel_values"].shape[1], 2)

    def test_variable_length_videos_no_black_valid_frames(self):
        """Short video keeps its 2 unique valid frames; extra slots are -1."""
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            video_converter=Gemma4UnifiedVideoConverter(
                patch_size=4,
                max_soft_tokens=4,
                pooling_kernel_size=3,
                num_frames=4,
            ),
            num_frames_per_video=4,
            num_vision_tokens_per_frame=4,
            sequence_length=128,
        )
        long_vid = np.full((8, 24, 24, 3), 128.0, dtype="float32")
        short_vid = np.full((2, 24, 24, 3), 255.0, dtype="float32")
        out = preprocessor._preprocess_videos(
            [long_vid, short_vid], batched=True
        )
        pv = keras.ops.convert_to_numpy(out["pixel_values"])
        pos = keras.ops.convert_to_numpy(out["pixel_position_ids"])
        # Sample 1 (short video): first 2 frames valid & non-zero, last 2 -1.
        valid_frames = np.any(pos[1, :, :, 0] >= 0, axis=-1)
        self.assertAllEqual(valid_frames, [True, True, False, False])
        for f in range(2):
            self.assertGreater(pv[1, f].max(), 0.0)
        self.assertTrue(np.all(pos[1, 2:] == -1))

    def test_short_video_placeholders_match_valid_vision_tokens(self):
        """Short 2-frame video expands only 2 frames' worth of placeholders."""
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            video_converter=Gemma4UnifiedVideoConverter(
                patch_size=4,
                max_soft_tokens=4,
                pooling_kernel_size=3,
                num_frames=8,
            ),
            num_frames_per_video=8,
            num_vision_tokens_per_frame=4,
            sequence_length=128,
        )
        short_vid = np.ones((1, 2, 24, 24, 3), dtype="float32")
        out = preprocessor.generate_preprocess(
            {"prompts": ["the <|video|>"], "videos": short_vid}
        )
        pos = keras.ops.convert_to_numpy(out["pixel_position_ids"])
        vmask = keras.ops.convert_to_numpy(out["vision_mask"])
        valid_tokens = int(np.sum(pos[..., 0] >= 0))
        self.assertEqual(pos.shape[1], 2)
        self.assertEqual(valid_tokens, 8)
        self.assertEqual(int(np.sum(vmask)), valid_tokens)

    @pytest.mark.requires_tf
    def test_multi_video_tf_function_and_tf_data(self):
        """Multiple videos work in tf.function / tf.data without .numpy()."""
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            video_converter=Gemma4UnifiedVideoConverter(
                patch_size=4,
                max_soft_tokens=4,
                pooling_kernel_size=3,
                num_frames=2,
            ),
            num_frames_per_video=2,
            num_vision_tokens_per_frame=4,
            sequence_length=64,
        )

        @tf.function
        def expand_two(prompts, v1, v2):
            return preprocessor._expand_video_prompt(prompts, [v1, v2])

        res = expand_two(
            tf.constant(["the <|video|>", "fox <|video|>"]),
            tf.ones((2, 24, 24, 3), dtype="float32"),
            tf.ones((2, 12, 30, 3), dtype="float32"),
        )
        s0 = res[0].numpy().decode("utf-8")
        s1 = res[1].numpy().decode("utf-8")
        self.assertEqual(s0.count("<|video|>"), 8)
        self.assertEqual(s1.count("<|video|>"), 6)

        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["the <|video|>", "fox <|video|>"],
                "videos": np.ones((2, 2, 24, 24, 3), dtype="float32"),
            }
        ).batch(2)
        for batch in ds.map(preprocessor.generate_preprocess):
            self.assertEqual(int(batch["vision_mask"].shape[0]), 2)

    def test_get_num_vision_tokens_long_side_cap(self):
        self.assertEqual(_get_num_vision_tokens(10, 2000, 16, 70, 3), 70)

    def test_unbatched_text_position_ids_and_no_responses_length(self):
        out_unbatched = self.text_preprocessor(
            {"prompts": "the quick", "responses": "round"}
        )[0]
        self.assertEqual(len(out_unbatched["position_ids"].shape), 1)

        mm_p = Gemma4UnifiedCausalLMPreprocessor(**self.init_kwargs)
        x_no_resp, y_no_resp, _ = mm_p(
            {
                "prompts": ["the quick brown fox <|image|>"],
                "pixel_values": np.ones((1, 1, 1, 48), dtype="float32"),
                "pixel_position_ids": np.ones((1, 1, 1, 2), dtype="int32"),
            }
        )
        self.assertEqual(x_no_resp["token_ids"].shape[-1], 20)
        self.assertEqual(y_no_resp.shape[-1], 20)

    def test_per_sample_audio_expansion_keeps_trailing_text(self):
        aud_conv = Gemma4UnifiedAudioConverter(
            audio_samples_per_token=10, sampling_rate=100
        )
        p = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            audio_converter=aud_conv,
            audio_input_feat_size=10,
            sequence_length=16,
        )
        out = p.generate_preprocess(
            {
                "prompts": ["<|audio|> the quick", "<|audio|> round"],
                "audio": [
                    np.ones(10, dtype="float32"),
                    np.ones(200, dtype="float32"),
                ],
            }
        )
        t0 = keras.ops.convert_to_numpy(out["token_ids"])[0].tolist()
        self.assertIn(self.tokenizer.token_to_id("quick"), t0)

    def test_generate_postprocess_strips_soi_and_respects_add_start(
        self,
    ):
        p = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs, add_start_token=False
        )
        gen_in = p.generate_preprocess("the quick")
        self.assertNotEqual(
            int(keras.ops.convert_to_numpy(gen_in["token_ids"])[0]),
            self.tokenizer.start_token_id,
        )

        # SoI token must be stripped in generate_postprocess.
        soi = self.tokenizer.start_of_image_token_id
        eoi = self.tokenizer.end_of_image_token_id
        img = self.tokenizer.image_placeholder_id
        fox = self.tokenizer.token_to_id("fox")
        post = p.generate_postprocess(
            {
                "token_ids": np.array([[soi, img, eoi, fox]], dtype="int32"),
                "padding_mask": np.array([[True, True, True, True]]),
            }
        )
        text = post[0] if isinstance(post, list) else str(post)
        self.assertNotIn("<|image>", text)
        self.assertIn("fox", text)

    @pytest.mark.requires_tf
    def test_generate_postprocess_tf_data(self):
        p = Gemma4UnifiedCausalLMPreprocessor(
            **self.init_text_kwargs, add_start_token=False
        )
        fox = self.tokenizer.token_to_id("fox")
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "token_ids": np.array([[1, fox, 0]], dtype="int32"),
                "padding_mask": np.array([[True, True, False]]),
            }
        ).map(p.generate_postprocess)
        for item in ds.take(1):
            self.assertEqual(item.numpy().decode("utf-8"), "fox")

    @pytest.mark.large
    def test_local_preset(self):
        preset_dir, _, _, _, _ = save_tiny_unified_preset(
            os.path.join(self.get_temp_dir(), "local_preproc_preset"),
            self.get_test_data_dir(),
        )
        loaded = Gemma4UnifiedCausalLMPreprocessor.from_preset(preset_dir)
        self.assertIsInstance(loaded, Gemma4UnifiedCausalLMPreprocessor)
        out = loaded({"prompts": ["the quick"], "responses": ["fox"]})
        self.assertEqual(out[0]["token_ids"].shape, (1, 16))

    def test_local_multimodal_preset_reloads_video_converter(self):
        # A saved video converter serializes `image_converter` together with
        # `image_size=None` / `scale` / `offset`; reloading must accept them
        # and convert identically.
        preset_dir, _, _, preprocessor, _ = save_tiny_unified_preset(
            os.path.join(self.get_temp_dir(), "local_mm_preset"),
            self.get_test_data_dir(),
            include_multimodal=True,
        )
        loaded = Gemma4UnifiedCausalLMPreprocessor.from_preset(preset_dir)
        video = np.random.default_rng(0).integers(0, 256, (1, 2, 16, 16, 3))
        video = video.astype("float32")
        want = preprocessor.video_converter(video)["pixel_values"]
        got = loaded.video_converter(video)["pixel_values"]
        self.assertAllClose(got, want, atol=0.0)
        self.assertEqual(
            loaded.video_converter.scale, preprocessor.video_converter.scale
        )
