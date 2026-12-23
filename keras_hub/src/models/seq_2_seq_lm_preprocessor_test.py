import os
from unittest import mock

import keras
import numpy as np
import pytest

from keras_hub.src.models.bart.bart_seq_2_seq_lm_preprocessor import (
    BartSeq2SeqLMPreprocessor,
)
from keras_hub.src.models.bert.bert_tokenizer import BertTokenizer
from keras_hub.src.models.seq_2_seq_lm_preprocessor import Seq2SeqLMPreprocessor
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class TestSeq2SeqLMPreprocessor(TestCase):
    def test_preset_accessors(self):
        bert_presets = set(BertTokenizer.presets.keys())
        bart_presets = set(BartSeq2SeqLMPreprocessor.presets.keys())
        all_presets = set(Seq2SeqLMPreprocessor.presets.keys())
        self.assertTrue(bert_presets.isdisjoint(all_presets))
        self.assertTrue(bart_presets.issubset(all_presets))

    @pytest.mark.large
    def test_from_preset(self):
        self.assertIsInstance(
            Seq2SeqLMPreprocessor.from_preset("bart_base_en"),
            BartSeq2SeqLMPreprocessor,
        )
        self.assertIsInstance(
            BartSeq2SeqLMPreprocessor.from_preset("bart_base_en"),
            BartSeq2SeqLMPreprocessor,
        )

    @pytest.mark.large
    def test_from_preset_with_sequence_length(self):
        preprocessor = Seq2SeqLMPreprocessor.from_preset(
            "bart_base_en", decoder_sequence_length=16
        )
        self.assertEqual(preprocessor.decoder_sequence_length, 16)

    @pytest.mark.large
    def test_from_preset_errors(self):
        with self.assertRaises(ValueError):
            # No loading on an incorrect class.
            BartSeq2SeqLMPreprocessor.from_preset("bert_tiny_en_uncased")
        with self.assertRaises(ValueError):
            # No loading on a non-keras model.
            BartSeq2SeqLMPreprocessor.from_preset("hf://spacy/en_core_web_sm")

    INPUT_1D = {
        "decoder_token_ids": [0, 4, 6, 8, 10, 1, 0, 0],
        "decoder_padding_mask": [1, 1, 1, 1, 1, 1, 0, 0],
    }
    EXPECTED_1D = "the earth is round"
    INPUT_2D = {
        "decoder_token_ids": [
            [0, 4, 6, 8, 10, 1, 0, 0],
            [0, 4, 6, 0, 0, 0, 0, 0],
        ],
        "decoder_padding_mask": [
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
        ],
    }
    EXPECTED_2D = ["the earth is round", "the earth"]

    def _make_preprocessor(self, **kwargs):
        tokenizer = T5Tokenizer(
            proto=os.path.join(self.get_test_data_dir(), "t5_test_vocab.spm")
        )
        return Seq2SeqLMPreprocessor(
            tokenizer=tokenizer,
            encoder_sequence_length=8,
            decoder_sequence_length=8,
            **kwargs,
        )

    def test_generate_postprocess_python_inputs(self):
        preprocessor = self._make_preprocessor()
        # 1-D Python list.
        out_1d = preprocessor.generate_postprocess(self.INPUT_1D)
        self.assertEqual(out_1d, self.EXPECTED_1D)
        self.assertIsInstance(out_1d, str)

        # 2-D batched int64 NumPy mask.
        out_np = preprocessor.generate_postprocess(
            {
                "decoder_token_ids": np.array(
                    self.INPUT_2D["decoder_token_ids"], dtype="int32"
                ),
                "decoder_padding_mask": np.array(
                    self.INPUT_2D["decoder_padding_mask"], dtype="int64"
                ),
            }
        )
        self.assertEqual(out_np, self.EXPECTED_2D)

        # 2-D backend tensors (matching `generate()` output).
        out_tensor = preprocessor.generate_postprocess(
            {
                "decoder_token_ids": keras.ops.array(
                    self.INPUT_2D["decoder_token_ids"], dtype="int32"
                ),
                "decoder_padding_mask": keras.ops.array(
                    self.INPUT_2D["decoder_padding_mask"], dtype="bool"
                ),
            }
        )
        self.assertEqual(out_tensor, self.EXPECTED_2D)

        # Fully padded 1-D and 2-D rows.
        self.assertEqual(
            preprocessor.generate_postprocess(
                {
                    "decoder_token_ids": [0, 0, 0],
                    "decoder_padding_mask": [0, 0, 0],
                }
            ),
            "",
        )
        self.assertEqual(
            preprocessor.generate_postprocess(
                {
                    "decoder_token_ids": [[0, 0], [0, 0]],
                    "decoder_padding_mask": [[0, 0], [0, 0]],
                }
            ),
            ["", ""],
        )

    def test_generate_postprocess_routes_to_python_by_default(self):
        preprocessor = self._make_preprocessor()
        with mock.patch.object(
            preprocessor,
            "_generate_postprocess_tf",
            side_effect=AssertionError("TF path must not run"),
        ):
            self.assertEqual(
                preprocessor.generate_postprocess(self.INPUT_1D),
                self.EXPECTED_1D,
            )
            self.assertEqual(
                preprocessor.generate_postprocess(self.INPUT_2D),
                self.EXPECTED_2D,
            )

    @pytest.mark.requires_tf
    def test_generate_postprocess_routes_to_tf_when_python_disabled(self):
        preprocessor = self._make_preprocessor(_allow_python_workflow=False)
        with mock.patch.object(
            preprocessor,
            "_generate_postprocess_python",
            side_effect=AssertionError("Python path must not run"),
        ):
            self.assertEqual(
                preprocessor.generate_postprocess(self.INPUT_1D),
                self.EXPECTED_1D,
            )
            self.assertEqual(
                preprocessor.generate_postprocess(self.INPUT_2D),
                self.EXPECTED_2D,
            )

    @pytest.mark.requires_tf
    def test_generate_postprocess_routes_to_tf_inside_tf_function(self):
        preprocessor = self._make_preprocessor()
        batched = {
            "decoder_token_ids": np.array(
                self.INPUT_2D["decoder_token_ids"], dtype="int32"
            ),
            "decoder_padding_mask": np.array(
                self.INPUT_2D["decoder_padding_mask"], dtype="bool"
            ),
        }
        with mock.patch.object(
            preprocessor,
            "_generate_postprocess_python",
            side_effect=AssertionError("Python path must not run"),
        ):

            @tf.function
            def postprocess_fn(x):
                return preprocessor.generate_postprocess(x)

            fn_out = [
                s.decode("utf-8") for s in postprocess_fn(batched).numpy()
            ]
            self.assertEqual(fn_out, self.EXPECTED_2D)

            ds = (
                tf.data.Dataset.from_tensor_slices(batched)
                .batch(2)
                .map(preprocessor.generate_postprocess)
            )
            ds_out = [s.decode("utf-8") for s in next(iter(ds)).numpy()]
            self.assertEqual(ds_out, self.EXPECTED_2D)

    @pytest.mark.requires_tf
    def test_generate_postprocess_ragged_tensor(self):
        ragged_cases = (
            {
                "decoder_token_ids": tf.ragged.constant(
                    [[0, 4, 6, 8, 10, 1, 0], [0, 4, 6]], dtype="int32"
                ),
                "decoder_padding_mask": tf.ragged.constant(
                    [
                        [True, True, True, True, True, True, False],
                        [True, True, True],
                    ],
                    dtype="bool",
                ),
            },
            {
                "decoder_token_ids": tf.ragged.constant(
                    self.INPUT_2D["decoder_token_ids"], dtype="int32"
                ),
                "decoder_padding_mask": np.array(
                    self.INPUT_2D["decoder_padding_mask"], dtype="bool"
                ),
            },
        )
        py_proc = self._make_preprocessor()
        with mock.patch.object(py_proc, "_generate_postprocess_tf") as m:
            for case in ragged_cases:
                self.assertEqual(
                    py_proc.generate_postprocess(case), self.EXPECTED_2D
                )
            m.assert_not_called()

        tf_proc = self._make_preprocessor(_allow_python_workflow=False)
        with mock.patch.object(tf_proc, "_generate_postprocess_python") as m:
            for case in ragged_cases:
                self.assertEqual(
                    tf_proc.generate_postprocess(case), self.EXPECTED_2D
                )
            m.assert_not_called()

        with mock.patch.object(py_proc, "_generate_postprocess_python") as m:

            @tf.function
            def run_ragged(batch):
                return py_proc.generate_postprocess(batch)

            traced = [
                x.decode("utf-8") for x in run_ragged(ragged_cases[0]).numpy()
            ]
            self.assertEqual(traced, self.EXPECTED_2D)

            ragged_ds = tf.data.Dataset.from_tensor_slices(ragged_cases[0])
            ragged_ds = ragged_ds.ragged_batch(2).map(
                py_proc.generate_postprocess
            )
            mapped = [x.decode("utf-8") for x in next(iter(ragged_ds)).numpy()]
            self.assertEqual(mapped, self.EXPECTED_2D)
            m.assert_not_called()

        with self.assertRaises(ValueError):
            py_proc.generate_postprocess(
                {
                    "decoder_token_ids": ragged_cases[0]["decoder_token_ids"],
                    "decoder_padding_mask": np.ones((2, 7), dtype="bool"),
                }
            )

    @pytest.mark.requires_tf
    def test_generate_postprocess_tf_backend_tensors(self):
        dec_ids = keras.ops.array(
            self.INPUT_2D["decoder_token_ids"], dtype="int32"
        )
        bf16_mask = keras.ops.cast(
            keras.ops.array(
                self.INPUT_2D["decoder_padding_mask"], dtype="float32"
            ),
            dtype="bfloat16",
        )
        tf_proc = self._make_preprocessor(_allow_python_workflow=False)
        eager_res = tf_proc.generate_postprocess(
            {"decoder_token_ids": dec_ids, "decoder_padding_mask": bf16_mask}
        )
        self.assertEqual(eager_res, self.EXPECTED_2D)

        default_proc = self._make_preprocessor()

        @tf.function
        def run_tf_closure():
            return default_proc.generate_postprocess(
                {
                    "decoder_token_ids": dec_ids,
                    "decoder_padding_mask": bf16_mask,
                }
            )

        closure_res = [x.decode("utf-8") for x in run_tf_closure().numpy()]
        self.assertEqual(closure_res, self.EXPECTED_2D)

        if keras.config.backend() == "torch":
            req_grad_mask = keras.ops.array(
                self.INPUT_2D["decoder_padding_mask"], dtype="float32"
            )
            req_grad_mask.requires_grad_(True)
            grad_res = tf_proc.generate_postprocess(
                {
                    "decoder_token_ids": dec_ids,
                    "decoder_padding_mask": req_grad_mask,
                }
            )
            self.assertEqual(grad_res, self.EXPECTED_2D)
