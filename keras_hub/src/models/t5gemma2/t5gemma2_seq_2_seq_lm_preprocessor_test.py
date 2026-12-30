import os
from unittest import mock

import keras
import numpy as np
import pytest

from keras_hub.src.models.t5gemma2.t5gemma2_image_converter import (
    T5Gemma2ImageConverter,
)
from keras_hub.src.models.t5gemma2.t5gemma2_seq_2_seq_lm_preprocessor import (
    T5Gemma2Seq2SeqLMPreprocessor,
)
from keras_hub.src.models.t5gemma2.t5gemma2_tokenizer import T5Gemma2Tokenizer
from keras_hub.src.tests.mocks.mock_gemma3_tokenizer import MockGemma3Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class MockT5Gemma2Tokenizer(MockGemma3Tokenizer):
    def _setup_tokens(self):
        super()._setup_tokens()
        self.vocabulary = list(self.vocabulary) + ["<image_soft_token>"]
        self._add_special_token("<image_soft_token>", "image_placeholder")
        self._space_padded_tokens = (
            *self._space_padded_tokens,
            "<image_soft_token>",
        )


class T5Gemma2Seq2SeqLMPreprocessorTest(TestCase):
    def setUp(self):
        self.tokenizer = T5Gemma2Tokenizer(
            proto=os.path.join(
                self.get_test_data_dir(), "gemma3_test_vocab.spm"
            )
        )
        self.multimodal_tokenizer = MockT5Gemma2Tokenizer()
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "encoder_sequence_length": 8,
            "decoder_sequence_length": 8,
        }
        self.input_data = (
            {
                "encoder_text": ["the quick brown fox"],
                "decoder_text": ["the earth is round"],
            },
        )

    def _make_multimodal_preprocessor(
        self,
        encoder_sequence_length=32,
        decoder_sequence_length=8,
        image_size=8,
        num_vision_tokens_per_image=4,
        **kwargs,
    ):
        return T5Gemma2Seq2SeqLMPreprocessor(
            tokenizer=self.multimodal_tokenizer,
            encoder_sequence_length=encoder_sequence_length,
            decoder_sequence_length=decoder_sequence_length,
            image_converter=T5Gemma2ImageConverter(
                image_size=(image_size, image_size)
            ),
            image_size=image_size,
            num_vision_tokens_per_image=num_vision_tokens_per_image,
            **kwargs,
        )

    def test_preprocessor_basics(self):
        output = self.run_preprocessor_test(
            cls=T5Gemma2Seq2SeqLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            token_id_key="decoder_token_ids",
        )
        x, y, sample_weight = output

        # Verify output keys.
        self.assertIn("encoder_token_ids", x)
        self.assertIn("encoder_padding_mask", x)
        self.assertIn("decoder_token_ids", x)
        self.assertIn("decoder_padding_mask", x)

        # Verify shapes.
        self.assertEqual(x["encoder_token_ids"].shape[-1], 8)
        self.assertEqual(x["decoder_token_ids"].shape[-1], 8)

    def test_generate_preprocess(self):
        preprocessor = T5Gemma2Seq2SeqLMPreprocessor(**self.init_kwargs)
        input_data = {
            "encoder_text": ["the quick brown fox"],
            "decoder_text": ["the earth is round"],
        }
        output = preprocessor.generate_preprocess(input_data)
        self.assertIn("encoder_token_ids", output)
        self.assertIn("encoder_padding_mask", output)
        self.assertIn("decoder_token_ids", output)
        self.assertIn("decoder_padding_mask", output)

    def test_generate_postprocess(self):
        preprocessor = T5Gemma2Seq2SeqLMPreprocessor(**self.init_kwargs)
        input_data = {
            "decoder_token_ids": [2, 9, 14, 10, 1],
            "decoder_padding_mask": [1, 1, 1, 1, 1],
        }
        output = preprocessor.generate_postprocess(input_data)
        self.assertIsInstance(output, str)

    def test_add_vision_inputs_multimodal(self):
        """Multimodal preprocessor should add dummy vision inputs
        when text-only is used for inference."""
        preprocessor = T5Gemma2Seq2SeqLMPreprocessor(
            **self.init_kwargs,
            image_size=64,
            num_vision_tokens_per_image=16,
        )
        x = {
            "encoder_token_ids": np.ones((2, 8), dtype="int32"),
            "encoder_padding_mask": np.ones((2, 8), dtype="int32"),
            "decoder_token_ids": np.ones((2, 8), dtype="int32"),
            "decoder_padding_mask": np.ones((2, 8), dtype="int32"),
        }
        result = preprocessor._add_vision_inputs(x)

        # Should add dummy images and vision indices.
        self.assertIn("images", result)
        self.assertIn("vision_indices", result)
        self.assertEqual(result["images"].shape, (2, 1, 64, 64, 3))
        self.assertEqual(result["vision_indices"].shape, (2, 16))
        # Dummy values should be all zeros.
        np.testing.assert_array_equal(
            result["images"], np.zeros_like(result["images"])
        )
        np.testing.assert_array_equal(
            result["vision_indices"],
            np.zeros_like(result["vision_indices"]),
        )

    def test_add_vision_inputs_skips_when_images_present(self):
        """Should not overwrite existing images."""
        preprocessor = T5Gemma2Seq2SeqLMPreprocessor(
            **self.init_kwargs,
            image_size=64,
            num_vision_tokens_per_image=16,
        )
        existing_images = np.ones((1, 1, 64, 64, 3), dtype="float32")
        x = {
            "encoder_token_ids": np.ones((1, 8), dtype="int32"),
            "images": existing_images,
        }
        result = preprocessor._add_vision_inputs(x)
        np.testing.assert_array_equal(result["images"], existing_images)

    def test_serialization(self):
        preprocessor = T5Gemma2Seq2SeqLMPreprocessor(
            **self.init_kwargs,
            image_size=128,
            num_vision_tokens_per_image=32,
        )
        config = preprocessor.get_config()
        self.assertEqual(config["image_size"], 128)
        self.assertEqual(config["num_vision_tokens_per_image"], 32)
        self.assertEqual(config["add_start_token"], False)
        self.assertEqual(config["add_end_token"], True)

    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in T5Gemma2Seq2SeqLMPreprocessor.presets:
            self.run_preset_test(
                cls=T5Gemma2Seq2SeqLMPreprocessor,
                preset=preset,
                input_data=self.input_data,
            )

    def test_construct_without_tensorflow(self):
        text_preprocessor = T5Gemma2Seq2SeqLMPreprocessor(**self.init_kwargs)
        x, y, sample_weight = text_preprocessor(self.input_data[0])
        self.assertEqual(keras.ops.shape(x["encoder_token_ids"]), (1, 8))
        self.assertEqual(keras.ops.shape(y), (1, 8))
        self.assertEqual(keras.ops.shape(sample_weight), (1, 8))

        gen_out = text_preprocessor.generate_preprocess("the quick brown fox")
        self.assertIn("encoder_token_ids", gen_out)
        self.assertIsInstance(
            text_preprocessor.generate_postprocess(gen_out), str
        )

        mm_preprocessor = self._make_multimodal_preprocessor()
        mm_x, _, _ = mm_preprocessor(self.input_data[0])
        self.assertEqual(keras.ops.shape(mm_x["images"]), (1, 1, 8, 8, 3))
        self.assertEqual(keras.ops.shape(mm_x["vision_indices"]), (1, 4))
        mm_gen = mm_preprocessor.generate_preprocess(
            {
                "encoder_text": ["the <start_of_image> fox"],
                "decoder_text": [""],
                "images": np.ones((1, 12, 12, 3), dtype="float32"),
            }
        )
        mm_vis = keras.ops.convert_to_numpy(mm_gen["vision_indices"])
        self.assertEqual(mm_vis.shape, (1, 4))
        self.assertTrue(np.all(mm_vis > 0))

    def test_multimodal_call_adds_dummy_vision_inputs(self):
        preprocessor = self._make_multimodal_preprocessor(
            encoder_sequence_length=8,
            decoder_sequence_length=8,
        )
        batch = {
            "encoder_text": ["the quick brown fox", "the earth is round"],
            "decoder_text": ["the earth is round", "the quick brown fox"],
        }
        x, y, sample_weight = preprocessor(batch)
        images = keras.ops.convert_to_numpy(x["images"])
        vision_indices = keras.ops.convert_to_numpy(x["vision_indices"])
        self.assertEqual(images.shape, (2, 1, 8, 8, 3))
        self.assertEqual(images.dtype, np.float32)
        self.assertAllEqual(images, np.zeros((2, 1, 8, 8, 3), dtype="float32"))
        self.assertEqual(vision_indices.shape, (2, 4))
        self.assertEqual(vision_indices.dtype, np.int32)
        self.assertAllEqual(vision_indices, np.zeros((2, 4), dtype="int32"))
        self.assertEqual(keras.ops.shape(y), (2, 8))
        self.assertEqual(keras.ops.shape(sample_weight), (2, 8))

        # Check decoder_sequence_length / sequence_length overrides on Python
        # path for both call and generate_preprocess.
        x_ov, y_ov, sw_ov = preprocessor(batch, decoder_sequence_length=5)
        self.assertEqual(keras.ops.shape(x_ov["decoder_token_ids"]), (2, 5))
        self.assertEqual(keras.ops.shape(y_ov), (2, 5))
        self.assertEqual(keras.ops.shape(sw_ov), (2, 5))
        gen_ov = preprocessor.generate_preprocess(batch, sequence_length=5)
        self.assertEqual(keras.ops.shape(gen_ov["decoder_token_ids"]), (2, 5))

        # Unbatched scalar strings produce unbatched dummy vision inputs.
        x_scalar, _, _ = preprocessor(
            {
                "encoder_text": "the quick brown fox",
                "decoder_text": "the earth is round",
            }
        )
        self.assertEqual(keras.ops.shape(x_scalar["images"]), (1, 8, 8, 3))
        self.assertEqual(keras.ops.shape(x_scalar["vision_indices"]), (4,))

    def test_generate_preprocess_multimodal(self):
        preprocessor = self._make_multimodal_preprocessor(
            encoder_sequence_length=32,
            decoder_sequence_length=8,
            image_size=8,
            num_vision_tokens_per_image=4,
        )
        image_soft_token_id = self.multimodal_tokenizer.token_to_id(
            "<image_soft_token>"
        )
        self.assertNotEqual(
            image_soft_token_id, self.multimodal_tokenizer.token_to_id("<unk>")
        )

        # Unbatched str and batched list of str without images.
        out_str = preprocessor.generate_preprocess("the quick brown fox")
        self.assertEqual(keras.ops.shape(out_str["images"]), (1, 8, 8, 3))
        self.assertEqual(keras.ops.shape(out_str["vision_indices"]), (4,))
        out_list = preprocessor.generate_preprocess(
            ["the quick brown fox", "the earth is round"]
        )
        self.assertEqual(keras.ops.shape(out_list["images"]), (2, 1, 8, 8, 3))
        self.assertEqual(keras.ops.shape(out_list["vision_indices"]), (2, 4))

        # Dict without images adds dummy zero vision inputs.
        out_no_img = preprocessor.generate_preprocess(
            {
                "encoder_text": ["the quick brown fox"],
                "decoder_text": [""],
            }
        )
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out_no_img["images"]),
            np.zeros((1, 1, 8, 8, 3), dtype="float32"),
        )
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out_no_img["vision_indices"]),
            np.zeros((1, 4), dtype="int32"),
        )

        # 3-D single image (H, W, C) with unbatched text containing
        # <start_of_image>.
        img_3d = np.linspace(0.0, 1.0, 12 * 12 * 3, dtype="float32").reshape(
            12, 12, 3
        )
        out_3d = preprocessor.generate_preprocess(
            {
                "encoder_text": "the <start_of_image> fox",
                "decoder_text": "",
                "images": img_3d,
            }
        )
        self.assertEqual(keras.ops.shape(out_3d["images"]), (1, 1, 8, 8, 3))
        self.assertAllClose(
            keras.ops.convert_to_numpy(out_3d["images"]),
            keras.ops.convert_to_numpy(
                preprocessor.image_converter(img_3d[None])
            )[:, None],
        )
        enc_3d = keras.ops.convert_to_numpy(out_3d["encoder_token_ids"])
        expected_3d = np.flatnonzero(enc_3d == image_soft_token_id)
        self.assertEqual(len(expected_3d), 4)
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out_3d["vision_indices"]),
            expected_3d[None, :],
        )

        # 4-D batch of images (B, H, W, C): row 0 has 1 <start_of_image>,
        # row 1 has 0 <start_of_image> (padded with 0s).
        img_4d = np.linspace(
            0.0, 1.0, 2 * 12 * 12 * 3, dtype="float32"
        ).reshape(2, 12, 12, 3)
        out_4d = preprocessor.generate_preprocess(
            {
                "encoder_text": [
                    "the <start_of_image> fox",
                    "the quick brown fox",
                ],
                "decoder_text": ["", ""],
                "images": img_4d,
            }
        )
        self.assertEqual(keras.ops.shape(out_4d["images"]), (2, 1, 8, 8, 3))
        self.assertAllClose(
            keras.ops.convert_to_numpy(out_4d["images"]),
            keras.ops.convert_to_numpy(preprocessor.image_converter(img_4d))[
                :, None
            ],
        )
        enc_4d = keras.ops.convert_to_numpy(out_4d["encoder_token_ids"])
        expected_row0 = np.flatnonzero(enc_4d[0] == image_soft_token_id)
        self.assertEqual(len(expected_row0), 4)
        vis_4d = keras.ops.convert_to_numpy(out_4d["vision_indices"])
        self.assertAllEqual(vis_4d[0], expected_row0)
        self.assertAllEqual(vis_4d[1], np.zeros((4,), dtype="int32"))

        # 5-D batch of images (B, 1, H, W, C) with 2 <start_of_image> tags
        # (8 soft tokens -> truncated to num_vision_tokens_per_image=4).
        img_5d = np.linspace(
            0.0, 1.0, 2 * 1 * 12 * 12 * 3, dtype="float32"
        ).reshape(2, 1, 12, 12, 3)
        out_5d = preprocessor.generate_preprocess(
            {
                "encoder_text": [
                    "the <start_of_image> <start_of_image> fox",
                    "the <start_of_image> fox",
                ],
                "decoder_text": ["", ""],
                "images": img_5d,
            }
        )
        self.assertEqual(keras.ops.shape(out_5d["images"]), (2, 1, 8, 8, 3))
        self.assertAllClose(
            keras.ops.convert_to_numpy(out_5d["images"]),
            keras.ops.convert_to_numpy(
                preprocessor.image_converter(img_5d.reshape(2, 12, 12, 3))
            )[:, None],
        )
        enc_5d = keras.ops.convert_to_numpy(out_5d["encoder_token_ids"])
        all_row0 = np.flatnonzero(enc_5d[0] == image_soft_token_id)
        self.assertEqual(len(all_row0), 8)
        self.assertAllEqual(
            keras.ops.convert_to_numpy(out_5d["vision_indices"][0]),
            all_row0[:4],
        )

        # Non-uniform uint8 image preserves integer dtype through
        # image_converter and returns float32.
        img_uint8 = np.random.default_rng(0).integers(
            0, 256, size=(12, 12, 3), dtype="uint8"
        )
        out_uint8 = preprocessor.generate_preprocess(
            {
                "encoder_text": "the <start_of_image> fox",
                "decoder_text": "",
                "images": img_uint8,
            }
        )
        out_uint8_np = keras.ops.convert_to_numpy(out_uint8["images"])
        self.assertEqual(out_uint8_np.dtype, np.float32)
        expected_uint8 = keras.ops.convert_to_numpy(
            preprocessor.image_converter(img_uint8[None])
        )[:, None].astype("float32")
        self.assertAllClose(out_uint8_np, expected_uint8)

        # Partial padding with 0 when fewer than num_vision_tokens_per_image
        # soft tokens exist in the encoder sequence.
        out_partial = preprocessor.generate_preprocess(
            {
                "encoder_text": [
                    "the <image_soft_token> quick <image_soft_token> fox",
                    "the quick brown fox",
                ],
                "decoder_text": ["", ""],
                "images": img_4d,
            }
        )
        enc_partial = keras.ops.convert_to_numpy(
            out_partial["encoder_token_ids"]
        )
        expected_partial = np.flatnonzero(enc_partial[0] == image_soft_token_id)
        self.assertEqual(len(expected_partial), 2)
        vis_partial = keras.ops.convert_to_numpy(out_partial["vision_indices"])
        self.assertAllEqual(
            vis_partial[0],
            np.concatenate([expected_partial, np.zeros((2,), dtype="int32")]),
        )
        self.assertAllEqual(vis_partial[1], np.zeros((4,), dtype="int32"))

    def test_python_workflow_dispatch(self):
        preprocessor = self._make_multimodal_preprocessor()
        img_4d = np.ones((1, 12, 12, 3), dtype="float32")
        with (
            mock.patch.object(
                preprocessor,
                "_call_tf",
                side_effect=AssertionError("TF path must not run"),
            ),
            mock.patch.object(
                preprocessor,
                "_generate_preprocess_tf",
                side_effect=AssertionError("TF path must not run"),
            ),
            mock.patch.object(
                preprocessor,
                "_preprocess_images_tf",
                side_effect=AssertionError("TF path must not run"),
            ),
            mock.patch.object(
                preprocessor,
                "_get_vision_indices_tf",
                side_effect=AssertionError("TF path must not run"),
            ),
        ):
            preprocessor(self.input_data[0])
            preprocessor.generate_preprocess(
                {
                    "encoder_text": ["the <start_of_image> fox"],
                    "decoder_text": [""],
                    "images": img_4d,
                }
            )

    @pytest.mark.requires_tf
    def test_tf_workflow_dispatch(self):
        preprocessor = self._make_multimodal_preprocessor(
            _allow_python_workflow=False
        )
        img_4d = np.ones((1, 12, 12, 3), dtype="float32")
        with (
            mock.patch.object(
                preprocessor,
                "_call_python",
                side_effect=AssertionError("Python path must not run"),
            ),
            mock.patch.object(
                preprocessor,
                "_generate_preprocess_python",
                side_effect=AssertionError("Python path must not run"),
            ),
            mock.patch.object(
                preprocessor,
                "_preprocess_images_python",
                side_effect=AssertionError("Python path must not run"),
            ),
            mock.patch.object(
                preprocessor,
                "_get_vision_indices_python",
                side_effect=AssertionError("Python path must not run"),
            ),
        ):
            preprocessor(self.input_data[0])
            preprocessor.generate_preprocess(
                {
                    "encoder_text": ["the <start_of_image> fox"],
                    "decoder_text": [""],
                    "images": img_4d,
                }
            )

        # Inside tf.data.Dataset.map and @tf.function, default-constructed
        # preprocessors must also route strictly to TF twins (including
        # multimodal text-only datasets via symbolic tf.zeros).
        default_mm = self._make_multimodal_preprocessor()
        with (
            mock.patch.object(
                default_mm,
                "_call_python",
                side_effect=AssertionError("Python path must not run"),
            ),
            mock.patch.object(
                default_mm,
                "_generate_preprocess_python",
                side_effect=AssertionError("Python path must not run"),
            ),
            mock.patch.object(
                default_mm,
                "_preprocess_images_python",
                side_effect=AssertionError("Python path must not run"),
            ),
            mock.patch.object(
                default_mm,
                "_get_vision_indices_python",
                side_effect=AssertionError("Python path must not run"),
            ),
        ):
            ds = tf.data.Dataset.from_tensor_slices(
                {
                    "encoder_text": [["the quick brown fox"]],
                    "decoder_text": [["the earth is round"]],
                }
            ).map(default_mm)
            (x_ds, _, _) = next(iter(ds))
            self.assertEqual(tuple(x_ds["images"].shape), (1, 1, 8, 8, 3))
            self.assertEqual(tuple(x_ds["vision_indices"].shape), (1, 4))

            ds_scalar = (
                tf.data.Dataset.from_tensor_slices(
                    {
                        "encoder_text": ["the quick brown fox"],
                        "decoder_text": ["the earth is round"],
                    }
                )
                .map(default_mm)
                .batch(1)
            )
            (x_scalar, _, _) = next(iter(ds_scalar))
            self.assertEqual(
                tuple(x_scalar["encoder_token_ids"].shape), (1, 32)
            )
            self.assertEqual(tuple(x_scalar["images"].shape), (1, 1, 8, 8, 3))
            self.assertEqual(tuple(x_scalar["vision_indices"].shape), (1, 4))

            ds_gen_scalar = (
                tf.data.Dataset.from_tensor_slices(
                    {
                        "encoder_text": ["the quick brown fox"],
                        "decoder_text": ["the earth is round"],
                    }
                )
                .map(default_mm.generate_preprocess)
                .batch(1)
            )
            gen_scalar = next(iter(ds_gen_scalar))
            self.assertEqual(tuple(gen_scalar["images"].shape), (1, 1, 8, 8, 3))
            self.assertEqual(tuple(gen_scalar["vision_indices"].shape), (1, 4))

            ds_dynamic = (
                tf.data.Dataset.from_tensor_slices(
                    {
                        "encoder_text": [
                            "the quick brown fox",
                            "the earth is round",
                        ],
                        "decoder_text": [
                            "the earth is round",
                            "the quick brown fox",
                        ],
                    }
                )
                .batch(2)
                .map(default_mm)
            )
            (x_dynamic, _, _) = next(iter(ds_dynamic))
            self.assertEqual(tuple(x_dynamic["images"].shape), (2, 1, 8, 8, 3))
            self.assertEqual(tuple(x_dynamic["vision_indices"].shape), (2, 4))

            @tf.function
            def gen_fn(x):
                return default_mm.generate_preprocess(x)

            gen_out = gen_fn(
                {
                    "encoder_text": tf.constant(["the quick brown fox"]),
                    "decoder_text": tf.constant([""]),
                }
            )
            self.assertEqual(tuple(gen_out["images"].shape), (1, 1, 8, 8, 3))

            gen_img_out = gen_fn(
                {
                    "encoder_text": tf.constant(["the <start_of_image> fox"]),
                    "decoder_text": tf.constant([""]),
                    "images": tf.constant(
                        np.linspace(
                            0.0, 1.0, 12 * 12 * 3, dtype="float32"
                        ).reshape(1, 12, 12, 3)
                    ),
                }
            )
            self.assertEqual(
                tuple(gen_img_out["images"].shape), (1, 1, 8, 8, 3)
            )
            self.assertEqual(tuple(gen_img_out["vision_indices"].shape), (1, 4))

    @pytest.mark.requires_tf
    def test_python_tf_parity(self):
        text_py = T5Gemma2Seq2SeqLMPreprocessor(**self.init_kwargs)
        text_tf = T5Gemma2Seq2SeqLMPreprocessor(
            **self.init_kwargs, _allow_python_workflow=False
        )
        py_call = text_py(self.input_data[0])
        tf_call = text_tf(self.input_data[0])
        for a, b in zip(
            keras.tree.flatten(py_call), keras.tree.flatten(tf_call)
        ):
            self.assertAllEqual(
                keras.ops.convert_to_numpy(a), keras.ops.convert_to_numpy(b)
            )

        mm_py = self._make_multimodal_preprocessor()
        mm_tf = self._make_multimodal_preprocessor(_allow_python_workflow=False)
        py_mm_call = mm_py(self.input_data[0])
        tf_mm_call = mm_tf(self.input_data[0])
        for a, b in zip(
            keras.tree.flatten(py_mm_call), keras.tree.flatten(tf_mm_call)
        ):
            self.assertAllEqual(
                keras.ops.convert_to_numpy(a), keras.ops.convert_to_numpy(b)
            )

        scalar_call_input = {
            "encoder_text": "the quick brown fox",
            "decoder_text": "the earth is round",
        }
        py_scalar_call = mm_py(scalar_call_input)
        tf_scalar_call = mm_tf(scalar_call_input)
        self.assertEqual(
            keras.ops.shape(py_scalar_call[0]["images"]), (1, 8, 8, 3)
        )
        self.assertEqual(
            keras.ops.shape(py_scalar_call[0]["vision_indices"]), (4,)
        )
        for a, b in zip(
            keras.tree.flatten(py_scalar_call),
            keras.tree.flatten(tf_scalar_call),
        ):
            self.assertAllEqual(
                keras.ops.convert_to_numpy(a), keras.ops.convert_to_numpy(b)
            )

        cases = [
            "the quick brown fox",
            ["the quick brown fox", "the earth is round"],
            {
                "encoder_text": ["the quick brown fox"],
                "decoder_text": [""],
            },
            {
                "encoder_text": "the <start_of_image> fox",
                "decoder_text": "",
                "images": np.linspace(
                    0.0, 1.0, 12 * 12 * 3, dtype="float32"
                ).reshape(12, 12, 3),
            },
            {
                "encoder_text": [
                    "the <start_of_image> fox",
                    "the quick brown fox",
                ],
                "decoder_text": ["", ""],
                "images": np.linspace(
                    0.0, 1.0, 2 * 12 * 12 * 3, dtype="float32"
                ).reshape(2, 12, 12, 3),
            },
            {
                "encoder_text": "the <start_of_image> fox",
                "decoder_text": "",
                "images": np.random.default_rng(0).integers(
                    0, 256, size=(12, 12, 3), dtype="uint8"
                ),
            },
            {
                "encoder_text": [
                    "the <start_of_image> <start_of_image> fox",
                    "the <start_of_image> fox",
                ],
                "decoder_text": ["", ""],
                "images": np.linspace(
                    0.0, 1.0, 2 * 1 * 12 * 12 * 3, dtype="float32"
                ).reshape(2, 1, 12, 12, 3),
            },
        ]
        for case in cases:
            out_py = mm_py.generate_preprocess(case)
            out_tf = mm_tf.generate_preprocess(case)
            self.assertEqual(set(out_py.keys()), set(out_tf.keys()))
            for k in out_py:
                v_py = keras.ops.convert_to_numpy(out_py[k])
                v_tf = keras.ops.convert_to_numpy(out_tf[k])
                if k == "images":
                    self.assertEqual(v_py.dtype, np.float32)
                    self.assertEqual(v_tf.dtype, np.float32)
                    self.assertAllClose(v_py, v_tf)
                else:
                    self.assertAllEqual(v_py, v_tf)
