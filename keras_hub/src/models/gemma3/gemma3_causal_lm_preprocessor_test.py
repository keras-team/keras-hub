import contextlib
import os
from unittest import mock

import keras
import ml_dtypes
import numpy as np
import pytest

from keras_hub.src.models.gemma3.gemma3_causal_lm_preprocessor import (
    Gemma3CausalLMPreprocessor,
)
from keras_hub.src.models.gemma3.gemma3_image_converter import (
    Gemma3ImageConverter,
)
from keras_hub.src.models.gemma3.gemma3_tokenizer import Gemma3Tokenizer
from keras_hub.src.tests.mocks.mock_gemma3_tokenizer import MockGemma3Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class Gemma3CausalLMPreprocessorTest(TestCase):
    def setUp(self):
        # Easier to use a mock here, instead of trying to figure out why
        # SentencePiece cannot tokenize and detokenize special tokens
        # properly.
        self.tokenizer = MockGemma3Tokenizer()

        # === Text Preprocessor ===
        self.init_text_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": None,
            "sequence_length": 8,
            "max_images_per_prompt": 0,
            "num_vision_tokens_per_image": 0,
        }
        self.text_preprocessor = Gemma3CausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=None,
            sequence_length=100,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )

        # === Text + Image Preprocessor ===
        self.image_converter = Gemma3ImageConverter(
            image_size=(4, 4),
        )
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
        self.run_preprocessing_layer_test(
            cls=Gemma3CausalLMPreprocessor,
            init_kwargs=self.init_text_kwargs,
            input_data=input_data,
            expected_output=(
                {
                    "token_ids": [[1, 9, 14, 10, 12, 15, 2, 0]],
                    "padding_mask": [[1, 1, 1, 1, 1, 1, 1, 0]],
                },
                [[9, 14, 10, 12, 15, 2, 0, 0]],  # Labels shifted.
                [[0, 0, 0, 0, 1, 1, 0, 0]],  # Zero out unlabeled examples.
            ),
        )

    def test_preprocessor_basics(self):
        input_data = {
            "prompts": ["the quick brown fox <start_of_image>"],
            "responses": ["round"],
            "images": [[np.ones((8, 8, 3))]],
        }
        output = self.run_preprocessing_layer_test(
            cls=Gemma3CausalLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=input_data,
            return_output=True,
        )

        expected_output = [
            {
                "vision_indices": [list(range(7, 12)) + [0] * 5],
                "vision_mask": [[0] * 7 + [1] * 5 + [0] * 8],
                "token_ids": [
                    [1, 9, 14, 10, 12, 16, 4]
                    + [8] * 5
                    + [5, 16, 15, 2]
                    + [0] * 4
                ],
                "padding_mask": [[1] * 16 + [0] * 4],
            },
            [
                [9, 14, 10, 12, 16, 4] + [8] * 5 + [5, 16, 15, 2] + [0] * 5
            ],  # Labels shifted.
            [[0] * 13 + [1] * 2 + [0] * 5],  # Zero out unlabeled examples.
        ]

        # Check shape for images.
        self.assertAllEqual(output[0]["images"].shape, [1, 2, 4, 4, 3])

        # For everything else, let's check the actual values.
        del output[0]["images"]
        for key in expected_output[0].keys():
            self.assertAllEqual(output[0][key], expected_output[0][key])
        self.assertAllEqual(output[1], expected_output[1])
        self.assertAllEqual(output[2], expected_output[2])

    def test_text_no_start_end_token(self):
        input_data = {
            "prompts": ["the quick brown fox"] * 4,
            "responses": ["round"] * 4,
        }

        preprocessor = Gemma3CausalLMPreprocessor(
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
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_text_kwargs)
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(x["token_ids"], [1, 9, 14, 10, 12, 0, 0, 0])
        self.assertAllEqual(x["padding_mask"], [1, 1, 1, 1, 1, 0, 0, 0])

    def test_text_generate_preprocess_no_start_token(self):
        input_data = "the quick brown fox"
        preprocessor = Gemma3CausalLMPreprocessor(
            **self.init_text_kwargs, add_start_token=False
        )
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(x["token_ids"], [9, 14, 10, 12, 0, 0, 0, 0])
        self.assertAllEqual(x["padding_mask"], [1, 1, 1, 1, 0, 0, 0, 0])

    def test_generate_preprocess(self):
        input_data = {
            "prompts": "the quick brown fox <start_of_image>",
            "images": np.ones((8, 8, 3)),
        }
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(
            x["token_ids"],
            [1, 9, 14, 10, 12, 16, 4] + [8] * 5 + [5, 16] + [0] * 6,
        )
        self.assertAllEqual(x["padding_mask"], [1] * 14 + [0] * 6)
        self.assertAllEqual(x["vision_indices"], list(range(7, 12)) + [0] * 5)
        self.assertAllEqual(x["vision_mask"], [0] * 7 + [1] * 5 + [0] * 8)
        self.assertAllEqual(x["images"].shape, [2, 4, 4, 3])

    def test_generate_preprocess_no_start_token(self):
        input_data = {
            "prompts": "the quick brown fox <start_of_image>",
            "images": np.ones((8, 8, 3)),
        }
        preprocessor = Gemma3CausalLMPreprocessor(
            **self.init_kwargs, add_start_token=False
        )
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(
            x["token_ids"],
            [9, 14, 10, 12, 16, 4] + [8] * 5 + [5, 16] + [0] * 7,
        )
        self.assertAllEqual(x["padding_mask"], [1] * 13 + [0] * 7)
        self.assertAllEqual(x["vision_indices"], list(range(6, 11)) + [0] * 5)
        self.assertAllEqual(x["vision_mask"], [0] * 6 + [1] * 5 + [0] * 9)
        self.assertAllEqual(x["images"].shape, [2, 4, 4, 3])

    def test_text_generate_postprocess(self):
        input_data = {
            "token_ids": [1, 9, 14, 10, 12, 0, 0, 0],
            "padding_mask": [1, 1, 1, 1, 1, 0, 0, 0],
        }
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_text_kwargs)
        x = preprocessor.generate_postprocess(input_data)
        self.assertAllEqual(x, "the quick brown fox")

    def test_generate_postprocess(self):
        input_data = {
            "token_ids": [1, 9, 14, 10, 12, 16, 4]
            + [8] * 5
            + [5, 16]
            + [0] * 6,
            "padding_mask": [1] * 14 + [0] * 6,
        }
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_text_kwargs)
        orig_special_ids = list(preprocessor.tokenizer.special_token_ids)
        x = preprocessor.generate_postprocess(input_data)
        self.assertAllEqual(x, "the quick brown fox \n\n <start_of_image>")
        self.assertEqual(
            preprocessor.tokenizer.special_token_ids, orig_special_ids
        )

    def _patch_workflow(self, preprocessor, target):
        if target == "tf":
            methods = (
                "_call_tf",
                "_generate_preprocess_tf",
                "_generate_postprocess_tf",
                "_preprocess_images_tf",
                "_get_vision_indices_tf",
                "_format_output_tf",
                "_check_non_empty_prompts_tf",
                "_run_image_converter_tf",
            )
            msg = "TF path must not run"
        else:
            methods = (
                "_call_python",
                "_generate_preprocess_python",
                "_generate_postprocess_python",
                "_preprocess_images_python",
                "_get_vision_indices_python",
                "_format_output_python",
                "_format_multimodal_output_python",
            )
            msg = "Python path must not run"
        stack = contextlib.ExitStack()
        for name in methods:
            stack.enter_context(
                mock.patch.object(
                    preprocessor, name, side_effect=AssertionError(msg)
                )
            )
        return stack

    def _make_scaled_preprocessor(self, **kwargs):
        scaled_converter = Gemma3ImageConverter(
            image_size=(4, 4), scale=1 / 127.5, offset=-1.0
        )
        return Gemma3CausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=scaled_converter,
            sequence_length=20,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=5,
            **kwargs,
        )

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
        # Empty prompts / responses, rank-2 text, and batching mismatch.
        with self.assertRaisesRegex(ValueError, "`prompts` cannot be empty"):
            self.text_preprocessor({"prompts": [], "responses": []})
        with self.assertRaisesRegex(ValueError, "`prompts` cannot be empty"):
            self.text_preprocessor.generate_preprocess([])
        with self.assertRaisesRegex(ValueError, "`responses` cannot be empty"):
            self.text_preprocessor({"prompts": ["the"], "responses": []})
        with self.assertRaisesRegex(ValueError, "same rank"):
            self.text_preprocessor({"prompts": "the", "responses": ["round"]})
        with self.assertRaisesRegex(ValueError, "same rank"):
            self.text_preprocessor.generate_preprocess(
                {"prompts": "the", "responses": ["round"]}
            )
        with self.assertRaises(ValueError):
            self.text_preprocessor(
                {"prompts": [["the"]], "responses": [["round"]]}
            )
        # Text-only model with images raises ValueError.
        with self.assertRaises(ValueError):
            self.text_preprocessor(
                {
                    "prompts": ["the"],
                    "responses": ["round"],
                    "images": [[np.ones((8, 8, 3), dtype="float32")]],
                }
            )
        # Empty top-level images, grayscale, invalid image rank / type.
        mm = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "`images` cannot be empty"):
            mm.generate_preprocess({"prompts": ["the"], "images": []})
        with self.assertRaisesRegex(ValueError, "`images` cannot be empty"):
            mm.generate_preprocess({"prompts": "the", "images": []})
        with self.assertRaises(ValueError):
            mm.generate_preprocess(
                {
                    "prompts": "the <start_of_image>",
                    "images": np.ones((8, 8, 1), dtype="float32"),
                }
            )
        with self.assertRaises(ValueError):
            mm.generate_preprocess(
                {
                    "prompts": "the <start_of_image>",
                    "images": np.ones((8, 8), dtype="float32"),
                }
            )
        with self.assertRaises(ValueError):
            mm.generate_preprocess(
                {"prompts": ["the <start_of_image>"], "images": 123}
            )
        # Mismatched prompt / image batch counts raise ValueError before
        # running the image converter.
        img = np.ones((8, 8, 3), dtype="float32")
        two_prompts = ["the <start_of_image>", "quick <start_of_image>"]
        with mock.patch.object(
            mm.image_converter, "call", wraps=mm.image_converter.call
        ) as spy:
            for prompts, bad_images in (
                (["the", "quick"], [[]]),
                (["the"], [[], []]),
                (two_prompts, [img]),
                (two_prompts, img[None]),
                (two_prompts, [[img]]),
                (two_prompts, img[None, None]),
                (two_prompts, [[img], [img], [img]]),
            ):
                with self.assertRaisesRegex(ValueError, "batch size"):
                    mm.generate_preprocess(
                        {"prompts": prompts, "images": bad_images}
                    )
            for bad_images in ([[]], [img]):
                with self.assertRaisesRegex(ValueError, "batch size"):
                    mm(
                        {
                            "prompts": ["the", "quick"],
                            "responses": ["a", "b"],
                            "images": bad_images,
                        }
                    )
            self.assertEqual(spy.call_count, 0)

    def test_generate_preprocess_with_python_only_tokenizer(self):
        proto_path = os.path.join(
            self.get_test_data_dir(), "gemma3_test_vocab.spm"
        )
        tokenizer = Gemma3Tokenizer(proto=proto_path)
        image_converter = Gemma3ImageConverter(image_size=(4, 4))
        preprocessor = Gemma3CausalLMPreprocessor(
            tokenizer=tokenizer,
            image_converter=image_converter,
            sequence_length=20,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=5,
        )
        # Prompts tokenize to different lengths -> non-rectangular list.
        prompts = ["the quick brown fox", "the quick"]
        output = preprocessor.generate_preprocess(prompts, sequence_length=20)
        self.assertEqual(output["token_ids"].shape[0], 2)
        self.assertEqual(output["padding_mask"].shape[0], 2)

    def test_call_with_python_only_tokenizer(self):
        proto_path = os.path.join(
            self.get_test_data_dir(), "gemma3_test_vocab.spm"
        )
        tokenizer = Gemma3Tokenizer(proto=proto_path)
        # image_converter must be set: the text-only branch of `call()`
        # returns before `token_ids` is used to compute `batch_size`.
        image_converter = Gemma3ImageConverter(image_size=(4, 4))
        preprocessor = Gemma3CausalLMPreprocessor(
            tokenizer=tokenizer,
            image_converter=image_converter,
            sequence_length=20,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=5,
        )
        # Prompts tokenize to different lengths -> non-rectangular list.
        input_data = {
            "prompts": ["the quick brown fox", "the quick"],
            "responses": ["round", "round"],
        }
        output = preprocessor(input_data)
        self.assertEqual(output[0]["token_ids"].shape[0], 2)

    def test_tf_free_default_path(self):
        text_preprocessor = Gemma3CausalLMPreprocessor(**self.init_text_kwargs)
        with self._patch_workflow(text_preprocessor, "tf"):
            x_b, y_b, sw_b = text_preprocessor(
                {
                    "prompts": ["the quick brown fox"],
                    "responses": ["round"],
                }
            )
            self.assertEqual(keras.ops.shape(x_b["token_ids"]), (1, 8))
            self.assertEqual(keras.ops.shape(y_b), (1, 8))
            self.assertEqual(keras.ops.shape(sw_b), (1, 8))
            x_u, _, _ = text_preprocessor(
                {"prompts": "the quick brown fox", "responses": "round"}
            )
            self.assertEqual(keras.ops.shape(x_u["token_ids"]), (8,))
            gen_b = text_preprocessor.generate_preprocess(
                ["the quick brown fox"]
            )
            gen_u = text_preprocessor.generate_preprocess("the quick brown fox")
            self.assertEqual(
                text_preprocessor.generate_postprocess(gen_b),
                ["the quick brown fox"],
            )
            self.assertEqual(
                text_preprocessor.generate_postprocess(gen_u),
                "the quick brown fox",
            )

        mm_preprocessor = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        img = np.ones((8, 8, 3), dtype="float32")
        with self._patch_workflow(mm_preprocessor, "tf"):
            x_b, _, _ = mm_preprocessor(
                {
                    "prompts": ["the quick brown fox <start_of_image>"],
                    "responses": ["round"],
                    "images": [[img]],
                }
            )
            self.assertEqual(keras.ops.shape(x_b["images"]), (1, 2, 4, 4, 3))
            self.assertEqual(keras.ops.shape(x_b["vision_indices"]), (1, 10))
            x_u, _, _ = mm_preprocessor(
                {
                    "prompts": "the quick brown fox <start_of_image>",
                    "responses": "round",
                    "images": img,
                }
            )
            self.assertEqual(keras.ops.shape(x_u["images"]), (2, 4, 4, 3))
            gen_b = mm_preprocessor.generate_preprocess(
                {
                    "prompts": ["the quick brown fox <start_of_image>"],
                    "images": [[img]],
                }
            )
            gen_u = mm_preprocessor.generate_preprocess(
                {
                    "prompts": "the quick brown fox <start_of_image>",
                    "images": img,
                }
            )
            self.assertEqual(
                mm_preprocessor.generate_postprocess(gen_b),
                ["the quick brown fox \n\n <start_of_image>"],
            )
            self.assertEqual(
                mm_preprocessor.generate_postprocess(gen_u),
                "the quick brown fox \n\n <start_of_image>",
            )

    @pytest.mark.requires_tf
    def test_tf_workflow_dispatch(self):
        img = np.ones((8, 8, 3), dtype="float32")
        tf_text = Gemma3CausalLMPreprocessor(
            **self.init_text_kwargs, _allow_python_workflow=False
        )
        with self._patch_workflow(tf_text, "python"):
            x_t, _, _ = tf_text(
                {"prompts": ["the quick brown fox"], "responses": ["round"]}
            )
            self.assertEqual(keras.ops.shape(x_t["token_ids"]), (1, 8))
            gen_t = tf_text.generate_preprocess(["the quick brown fox"])
            self.assertEqual(
                tf_text.generate_postprocess(gen_t), ["the quick brown fox"]
            )

        tf_preprocessor = Gemma3CausalLMPreprocessor(
            **self.init_kwargs, _allow_python_workflow=False
        )
        with self._patch_workflow(tf_preprocessor, "python"):
            x, _, _ = tf_preprocessor(
                {
                    "prompts": ["the quick brown fox <start_of_image>"],
                    "responses": ["round"],
                    "images": [[img]],
                }
            )
            self.assertEqual(keras.ops.shape(x["images"]), (1, 2, 4, 4, 3))
            gen_out = tf_preprocessor.generate_preprocess(
                {
                    "prompts": ["the quick brown fox <start_of_image>"],
                    "images": [[img]],
                }
            )
            self.assertEqual(
                tf_preprocessor.generate_postprocess(gen_out),
                ["the quick brown fox \n\n <start_of_image>"],
            )
            with self.assertRaises(ValueError):
                tf_preprocessor({"prompts": [], "responses": []})
            with self.assertRaises(ValueError):
                tf_preprocessor.generate_preprocess([])
            # Unbatched TF path inputs remain valid.
            x_u, _, _ = tf_preprocessor(
                {
                    "prompts": "the quick brown fox <start_of_image>",
                    "responses": "round",
                    "images": img,
                }
            )
            self.assertEqual(keras.ops.shape(x_u["images"]), (2, 4, 4, 3))
            gen_u = tf_preprocessor.generate_preprocess(
                {
                    "prompts": "the quick brown fox <start_of_image>",
                    "images": img,
                }
            )
            self.assertEqual(keras.ops.shape(gen_u["images"]), (2, 4, 4, 3))
            # Eager TF path rejects mismatched prompt / image batch counts.
            for bad_images in ([[]], [img], img[None]):
                with self.assertRaisesRegex(ValueError, "batch size"):
                    tf_preprocessor.generate_preprocess(
                        {
                            "prompts": [
                                "the <start_of_image>",
                                "quick <start_of_image>",
                            ],
                            "images": bad_images,
                        }
                    )
            for bad_images in ([[]], [img]):
                with self.assertRaisesRegex(ValueError, "batch size"):
                    tf_preprocessor(
                        {
                            "prompts": [
                                "the <start_of_image>",
                                "quick <start_of_image>",
                            ],
                            "responses": ["a", "b"],
                            "images": bad_images,
                        }
                    )
            # Dense or ragged rank-3 image with batched prompts reports a rank
            # error consistently with the Python path.
            for rank3_img in (img, tf.ragged.constant(img)):
                for n_prompts in (1, 8):
                    with self.assertRaisesRegex(ValueError, "rank 4 or 5"):
                        tf_preprocessor.generate_preprocess(
                            {
                                "prompts": ["the <start_of_image>"] * n_prompts,
                                "images": rank3_img,
                            }
                        )

        default_mm = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        with self._patch_workflow(default_mm, "python"):
            ds = tf.data.Dataset.from_tensor_slices(
                {
                    "prompts": ["the quick brown fox <start_of_image>"],
                    "responses": ["round"],
                    "images": tf.ragged.constant([[img]]),
                }
            ).map(default_mm)
            x_ds, _, _ = next(iter(ds))
            self.assertEqual(tuple(x_ds["images"].shape), (2, 4, 4, 3))

            @tf.function
            def gen_fn(inputs):
                return default_mm.generate_preprocess(inputs)

            gen_traced = gen_fn(
                {
                    "prompts": tf.constant(
                        ["the quick brown fox <start_of_image>"]
                    ),
                    "images": tf.constant(img[None]),
                }
            )
            self.assertEqual(tuple(gen_traced["images"].shape), (1, 2, 4, 4, 3))

            @tf.function
            def post_fn(inputs):
                return default_mm.generate_postprocess(inputs)

            post_traced = post_fn(
                {
                    "token_ids": gen_traced["token_ids"],
                    "padding_mask": gen_traced["padding_mask"],
                }
            )
            self.assertAllEqual(
                post_traced, ["the quick brown fox \n\n <start_of_image>"]
            )

            # Dynamic unknown-length empty prompt tensor raises at runtime.
            @tf.function(input_signature=[tf.TensorSpec([None], tf.string)])
            def gen_dynamic(prompts):
                return default_mm.generate_preprocess(prompts)

            with self.assertRaises(tf.errors.InvalidArgumentError):
                gen_dynamic(tf.constant([], dtype=tf.string))

            # Dynamic unknown-batch dense and ragged mismatches raise at
            # runtime in graph mode.
            @tf.function(
                input_signature=[
                    {
                        "prompts": tf.TensorSpec([None], tf.string),
                        "images": tf.TensorSpec([None, 8, 8, 3], tf.float32),
                    }
                ]
            )
            def gen_dynamic_dense(inputs):
                return default_mm.generate_preprocess(inputs)

            with self.assertRaises(tf.errors.InvalidArgumentError):
                gen_dynamic_dense(
                    {
                        "prompts": tf.constant(
                            ["the <start_of_image>", "quick <start_of_image>"]
                        ),
                        "images": tf.constant(img[None]),
                    }
                )

            @tf.function(
                input_signature=[
                    {
                        "prompts": tf.TensorSpec([None], tf.string),
                        "images": tf.RaggedTensorSpec(
                            [None, None, None, None, 3], tf.float32
                        ),
                    }
                ]
            )
            def gen_dynamic_ragged(inputs):
                return default_mm.generate_preprocess(inputs)

            with self.assertRaises(tf.errors.InvalidArgumentError):
                gen_dynamic_ragged(
                    {
                        "prompts": tf.constant(["the <start_of_image>"]),
                        "images": tf.ragged.constant([[img], []]),
                    }
                )

    def test_mixed_image_sizes(self):
        img8 = np.ones((8, 8, 3), dtype="float32")
        img12 = np.ones((12, 12, 3), dtype="float32")
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_kwargs)

        # Mixed sizes in one prompt.
        out = preprocessor.generate_preprocess(
            {
                "prompts": ["<start_of_image> <start_of_image>"],
                "images": [[img8, img12]],
            }
        )
        imgs = keras.ops.convert_to_numpy(out["images"])
        self.assertAllClose(imgs[0, 0].mean(), 1.0)
        self.assertAllClose(imgs[0, 1].mean(), 1.0)

        # Mixed sizes across batch, with unused slots zero-filled (plain).
        out_batch = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the <start_of_image>"],
                "images": [[img8], [img12]],
            }
        )
        imgs_batch = keras.ops.convert_to_numpy(out_batch["images"])
        self.assertAllClose(imgs_batch[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_batch[0, 1].mean(), 0.0)
        self.assertAllClose(imgs_batch[1, 0].mean(), 1.0)
        self.assertAllClose(imgs_batch[1, 1].mean(), 0.0)

        # Preset-style converter: unused slots equal converter on zeros (-1.0),
        # in both generate_preprocess (nested + dense 4-D) and call().
        scaled_preprocessor = self._make_scaled_preprocessor()
        img8_255 = np.full((8, 8, 3), 255.0, dtype="float32")
        img12_255 = np.full((12, 12, 3), 255.0, dtype="float32")
        out_scaled = scaled_preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the <start_of_image>"],
                "images": [[img8_255], [img12_255]],
            }
        )
        imgs_scaled = keras.ops.convert_to_numpy(out_scaled["images"])
        self.assertAllClose(imgs_scaled[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_scaled[0, 1].mean(), -1.0)
        self.assertAllClose(imgs_scaled[1, 0].mean(), 1.0)
        self.assertAllClose(imgs_scaled[1, 1].mean(), -1.0)

        x_call, _, _ = scaled_preprocessor(
            {
                "prompts": ["<start_of_image> <start_of_image>"],
                "responses": ["round"],
                "images": [[img8_255, img12_255]],
            }
        )
        imgs_call = keras.ops.convert_to_numpy(x_call["images"])
        self.assertAllClose(imgs_call[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_call[0, 1].mean(), 1.0)

        out_dense_4d = scaled_preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the <start_of_image>"],
                "images": np.full((2, 8, 8, 3), 255.0, dtype="float32"),
            }
        )
        imgs_4d = keras.ops.convert_to_numpy(out_dense_4d["images"])
        self.assertAllClose(imgs_4d[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_4d[0, 1].mean(), -1.0)

        # Uniform-shape batch uses one batched converter call; mixed sizes keep
        # the per-image loop.
        seen_shapes = []
        orig_call = preprocessor.image_converter.call

        def record_converter(x, *args, **kwargs):
            seen_shapes.append(tuple(x.shape))
            return orig_call(x, *args, **kwargs)

        with mock.patch.object(
            preprocessor.image_converter, "call", side_effect=record_converter
        ):
            preprocessor.generate_preprocess(
                {
                    "prompts": ["<start_of_image> <start_of_image>"] * 2,
                    "images": np.ones((2, 2, 8, 8, 3), dtype="float32"),
                }
            )
            self.assertEqual(seen_shapes, [(4, 8, 8, 3)])

            seen_shapes.clear()
            preprocessor.generate_preprocess(
                {
                    "prompts": ["<start_of_image> <start_of_image>"] * 2,
                    "images": [[img8, img12], [img8, img8]],
                }
            )
            self.assertEqual(
                seen_shapes,
                [(1, 8, 8, 3), (1, 12, 12, 3), (1, 8, 8, 3), (1, 8, 8, 3)],
            )

    def test_image_dtype_parity(self):
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        u8_8 = np.full((8, 8, 3), 255, dtype="uint8")
        u8_12 = np.full((12, 12, 3), 255, dtype="uint8")

        # Uniform uint8 -> uint8; jagged uint8 -> int32; [[int64]] -> int32.
        out_u8_uniform = preprocessor.generate_preprocess(
            {"prompts": ["the <start_of_image>"], "images": [[u8_8]]}
        )
        self.assertEqual(
            keras.ops.convert_to_numpy(out_u8_uniform["images"]).dtype,
            np.uint8,
        )
        out_u8_jagged = preprocessor.generate_preprocess(
            {
                "prompts": ["<start_of_image> <start_of_image>"],
                "images": [[u8_8, u8_8, u8_12]],
            }
        )
        self.assertEqual(
            keras.ops.convert_to_numpy(out_u8_jagged["images"]).dtype,
            np.int32,
        )
        out_i64_list = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>"],
                "images": [[np.full((8, 8, 3), 255, dtype="int64")]],
            }
        )
        self.assertEqual(
            keras.ops.convert_to_numpy(out_i64_list["images"]).dtype,
            np.int32,
        )
        dense_i64 = np.full((1, 8, 8, 3), 255, dtype="int64")
        out_i64_dense = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>"],
                "images": dense_i64,
            }
        )
        expected_i64_dtype = keras.ops.convert_to_numpy(
            preprocessor.image_converter(dense_i64)
        ).dtype
        self.assertEqual(
            keras.ops.convert_to_numpy(out_i64_dense["images"]).dtype,
            expected_i64_dtype,
        )

        # Mixed uint8 + float32 promotes to float32 in both orders and sizes.
        u8_1 = np.ones((8, 8, 3), dtype="uint8")
        f32_half_8 = np.full((8, 8, 3), 0.5, dtype="float32")
        f32_half_12 = np.full((12, 12, 3), 0.5, dtype="float32")
        for pair, expected_means in (
            ([u8_1, f32_half_8], [1.0, 0.5]),
            ([f32_half_8, u8_1], [0.5, 1.0]),
            ([u8_1, f32_half_12], [1.0, 0.5]),
        ):
            out = preprocessor.generate_preprocess(
                {
                    "prompts": ["<start_of_image> <start_of_image>"],
                    "images": [pair],
                }
            )
            imgs = keras.ops.convert_to_numpy(out["images"])
            self.assertEqual(imgs.dtype, np.float32)
            self.assertAllClose(imgs[0, 0].mean(), expected_means[0])
            self.assertAllClose(imgs[0, 1].mean(), expected_means[1])

        # Non-integer bfloat16 promotes to float32 (jagged and mixed uint8).
        bf16_half = np.full((8, 8, 3), 0.5, dtype=ml_dtypes.bfloat16)
        out_bf16_jag = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the"],
                "images": [[bf16_half], []],
            }
        )
        imgs_bf16_jag = keras.ops.convert_to_numpy(out_bf16_jag["images"])
        self.assertEqual(imgs_bf16_jag.dtype, np.float32)
        self.assertAllClose(imgs_bf16_jag[0, 0].mean(), 0.5)

        out_bf16_mixed = preprocessor.generate_preprocess(
            {
                "prompts": ["<start_of_image> <start_of_image>"],
                "images": [[u8_1, bf16_half]],
            }
        )
        imgs_bf16_mixed = keras.ops.convert_to_numpy(out_bf16_mixed["images"])
        self.assertEqual(imgs_bf16_mixed.dtype, np.float32)
        self.assertAllClose(imgs_bf16_mixed[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_bf16_mixed[0, 1].mean(), 0.5)

    def test_image_containers_python(self):
        preprocessor = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        a = np.ones((8, 8, 3), dtype="float32")
        b = np.full((12, 12, 3), 2.0, dtype="float32")

        # Empty nested per-sample image lists, tuples, and backend tensor lists.
        out_empty_nested = preprocessor.generate_preprocess(
            {"prompts": ["the", "quick"], "images": [[], []]}
        )
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out_empty_nested["images"]),
            np.zeros((2, 2, 4, 4, 3), dtype="float32"),
        )
        out_tuple = preprocessor.generate_preprocess(
            {
                "prompts": "<start_of_image> <start_of_image>",
                "images": (a, b),
            }
        )
        imgs_tuple = keras.ops.convert_to_numpy(out_tuple["images"])
        self.assertAllClose(imgs_tuple[0].mean(), 1.0)
        self.assertAllClose(imgs_tuple[1].mean(), 2.0)

        out_backend_list = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the <start_of_image>"],
                "images": [
                    keras.ops.convert_to_tensor(a),
                    keras.ops.convert_to_tensor(b),
                ],
            }
        )
        imgs_bl = keras.ops.convert_to_numpy(out_backend_list["images"])
        self.assertAllClose(imgs_bl[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_bl[1, 0].mean(), 2.0)

        # Jagged [[img], []], unbatched 4-D, batched 4-D list, unbatched None.
        out_jag = preprocessor.generate_preprocess(
            {"prompts": ["the <start_of_image>", "the"], "images": [[a], []]}
        )
        imgs_jag = keras.ops.convert_to_numpy(out_jag["images"])
        self.assertAllClose(imgs_jag[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_jag[1, 0].mean(), 0.0)

        out_u4d = preprocessor.generate_preprocess(
            {
                "prompts": "<start_of_image> <start_of_image>",
                "images": np.stack([a, np.full((8, 8, 3), 2.0, "float32")]),
            }
        )
        self.assertEqual(keras.ops.shape(out_u4d["images"]), (2, 4, 4, 3))

        out_b4d_list = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the <start_of_image>"],
                "images": [a[None], a[None]],
            }
        )
        self.assertEqual(
            keras.ops.shape(out_b4d_list["images"]), (2, 2, 4, 4, 3)
        )

        x_u_none, _, _ = preprocessor(
            {"prompts": "the quick brown fox", "responses": "round"}
        )
        self.assertEqual(keras.ops.shape(x_u_none["images"]), (0, 4, 4, 3))

        # Nested Python lists of raw numbers with mixed sizes and jagged counts.
        out_raw_mixed = preprocessor.generate_preprocess(
            {
                "prompts": ["<start_of_image> <start_of_image>"],
                "images": [[a.tolist(), b.tolist()]],
            }
        )
        imgs_rm = keras.ops.convert_to_numpy(out_raw_mixed["images"])
        self.assertAllClose(imgs_rm[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_rm[0, 1].mean(), 2.0)

        out_raw_jag = preprocessor.generate_preprocess(
            {
                "prompts": ["the <start_of_image>", "the"],
                "images": [[a.tolist()], []],
            }
        )
        imgs_rj = keras.ops.convert_to_numpy(out_raw_jag["images"])
        self.assertAllClose(imgs_rj[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_rj[1, 0].mean(), 0.0)

        # Mixed row containers (4-D dense array + nested list / empty row)
        # unpack each row by its own type in either order.
        dense4 = np.stack(
            [
                np.full((8, 8, 3), 3.0, dtype="float32"),
                np.full((8, 8, 3), 4.0, dtype="float32"),
            ]
        )
        two_prompts = ["<start_of_image> <start_of_image>"] * 2
        for mixed_row_imgs, expected_means in (
            ([[a, b], dense4], [[1.0, 2.0], [3.0, 4.0]]),
            ([dense4, [a, b]], [[3.0, 4.0], [1.0, 2.0]]),
            ([dense4, []], [[3.0, 4.0], [0.0, 0.0]]),
        ):
            out_mixed_rows = preprocessor.generate_preprocess(
                {"prompts": two_prompts, "images": mixed_row_imgs}
            )
            imgs_mr = keras.ops.convert_to_numpy(out_mixed_rows["images"])
            self.assertEqual(imgs_mr.shape, (2, 2, 4, 4, 3))
            for i in range(2):
                for j in range(2):
                    self.assertAllClose(
                        imgs_mr[i, j].mean(), expected_means[i][j]
                    )

    @pytest.mark.requires_tf
    def test_mixed_image_sizes_tf_data(self):
        img8 = np.full((8, 8, 3), 255.0, dtype="float32")
        img12 = np.full((12, 12, 3), 255.0, dtype="float32")
        preprocessor = self._make_scaled_preprocessor()
        tf_preprocessor = self._make_scaled_preprocessor(
            _allow_python_workflow=False
        )

        # Forced TF workflow eagerly.
        out_eager = tf_preprocessor.generate_preprocess(
            {
                "prompts": [
                    "<start_of_image> <start_of_image>",
                    "the <start_of_image>",
                ],
                "images": [[img8, img12], [img12]],
            }
        )
        imgs_eager = keras.ops.convert_to_numpy(out_eager["images"])
        self.assertAllClose(imgs_eager[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_eager[0, 1].mean(), 1.0)
        self.assertAllClose(imgs_eager[1, 0].mean(), 1.0)
        self.assertAllClose(imgs_eager[1, 1].mean(), -1.0)

        # tf.data unbatched and batched with ragged mixed sizes.
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": [
                    "<start_of_image> <start_of_image>",
                    "the <start_of_image>",
                ],
                "responses": ["round", "round"],
                "images": tf.ragged.constant([[img8, img12], [img12]]),
            }
        )
        unbatched_out = list(ds.map(preprocessor))
        self.assertAllClose(
            keras.ops.convert_to_numpy(unbatched_out[0][0]["images"][0]).mean(),
            1.0,
        )
        self.assertAllClose(
            keras.ops.convert_to_numpy(unbatched_out[0][0]["images"][1]).mean(),
            1.0,
        )
        self.assertAllClose(
            keras.ops.convert_to_numpy(unbatched_out[1][0]["images"][0]).mean(),
            1.0,
        )
        self.assertAllClose(
            keras.ops.convert_to_numpy(unbatched_out[1][0]["images"][1]).mean(),
            -1.0,
        )

        batched_x, _, _ = next(iter(ds.batch(2).map(preprocessor)))
        imgs_ds = keras.ops.convert_to_numpy(batched_x["images"])
        self.assertAllClose(imgs_ds[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_ds[0, 1].mean(), 1.0)
        self.assertAllClose(imgs_ds[1, 0].mean(), 1.0)
        self.assertAllClose(imgs_ds[1, 1].mean(), -1.0)

        # Dense 4-D and 5-D with scaled converter under tf.data and
        # @tf.function.
        dense_ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": ["the <start_of_image>", "the <start_of_image>"],
                "responses": ["round", "round"],
                "images": np.full((2, 8, 8, 3), 255.0, dtype="float32"),
            }
        )
        dense_x, _, _ = next(iter(dense_ds.batch(2).map(preprocessor)))
        imgs_dense = keras.ops.convert_to_numpy(dense_x["images"])
        self.assertAllClose(imgs_dense[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_dense[0, 1].mean(), -1.0)

        @tf.function
        def call_dense_5d(inputs):
            return preprocessor.generate_preprocess(inputs)

        out_5d = call_dense_5d(
            {
                "prompts": tf.constant(["the <start_of_image>"]),
                "images": tf.constant(
                    np.full((1, 1, 8, 8, 3), 255.0, dtype="float32")
                ),
            }
        )
        imgs_5d = keras.ops.convert_to_numpy(out_5d["images"])
        self.assertAllClose(imgs_5d[0, 0].mean(), 1.0)
        self.assertAllClose(imgs_5d[0, 1].mean(), -1.0)

        # Dense 4-D int64 on plain converter preserves backend-specific dtype.
        plain_tf = Gemma3CausalLMPreprocessor(
            **self.init_kwargs, _allow_python_workflow=False
        )
        dense_i64 = np.full((1, 8, 8, 3), 255, dtype="int64")
        out_i64 = plain_tf.generate_preprocess(
            {
                "prompts": ["the <start_of_image>"],
                "images": dense_i64,
            }
        )
        expected_i64_dtype = keras.ops.convert_to_numpy(
            plain_tf.image_converter(dense_i64)
        ).dtype
        self.assertEqual(
            keras.ops.convert_to_numpy(out_i64["images"]).dtype,
            expected_i64_dtype,
        )

        # Batched rank-3 RaggedTensor on Python path reports rank 4 or 5.
        plain_py = Gemma3CausalLMPreprocessor(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "rank 4 or 5"):
            plain_py.generate_preprocess(
                {
                    "prompts": ["the <start_of_image>"],
                    "images": tf.ragged.constant(img8),
                }
            )

    def test_image_placeholder_mismatches(self):
        preprocessor = Gemma3CausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            sequence_length=40,
            max_images_per_prompt=2,
            num_vision_tokens_per_image=5,
        )
        a = np.ones((8, 8, 3), dtype="float32")
        b = np.full((8, 8, 3), 2.0, dtype="float32")
        c = np.full((8, 8, 3), 3.0, dtype="float32")

        # 3 images with max_images_per_prompt=2 silently drops the 3rd.
        out3 = preprocessor.generate_preprocess(
            {
                "prompts": [
                    "<start_of_image> <start_of_image> <start_of_image>"
                ],
                "images": [[a, b, c]],
            }
        )
        imgs3 = keras.ops.convert_to_numpy(out3["images"])
        self.assertEqual(imgs3.shape, (1, 2, 4, 4, 3))
        self.assertAllClose(imgs3[0, 0].mean(), 1.0)
        self.assertAllClose(imgs3[0, 1].mean(), 2.0)
        expected_vi3 = np.flatnonzero(
            keras.ops.convert_to_numpy(out3["vision_mask"][0])
        )[:10]
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out3["vision_indices"]),
            expected_vi3[None, :],
        )

        # 2 placeholders, 1 image: second slot filled with zeros.
        out2_1 = preprocessor.generate_preprocess(
            {
                "prompts": ["<start_of_image> <start_of_image>"],
                "images": [[a]],
            }
        )
        imgs2_1 = keras.ops.convert_to_numpy(out2_1["images"])
        self.assertAllClose(imgs2_1[0, 0].mean(), 1.0)
        self.assertAllClose(imgs2_1[0, 1].mean(), 0.0)

        # 0 placeholders, 1 image: vision_indices all zeros, image preserved.
        out0_1 = preprocessor.generate_preprocess(
            {"prompts": ["the quick brown fox"], "images": [[a]]}
        )
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out0_1["vision_indices"]),
            np.zeros((1, 10), dtype="int32"),
        )
        imgs0_1 = keras.ops.convert_to_numpy(out0_1["images"])
        self.assertAllClose(imgs0_1[0, 0].mean(), 1.0)
        self.assertAllClose(imgs0_1[0, 1].mean(), 0.0)

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        text_input_data = {
            "prompts": ["the quick brown fox"],
            "responses": ["round"],
        }
        vision_text_input_data = {
            "prompts": ["the quick brown fox <start_of_image>"],
            "responses": ["round"],
            "images": [[np.ones((8, 8, 3))]],
        }

        for preset in Gemma3CausalLMPreprocessor.presets:
            if "1b" in preset or "_text" in preset:
                input_data = text_input_data
            else:
                input_data = vision_text_input_data

            self.run_preset_test(
                cls=Gemma3CausalLMPreprocessor,
                preset=preset,
                input_data=input_data,
            )
