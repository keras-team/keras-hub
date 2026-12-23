import os
from unittest import mock

import keras
import numpy as np
import pytest

from keras_hub.src.models.bert.bert_tokenizer import BertTokenizer
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.gemma.gemma_causal_lm_preprocessor import (
    GemmaCausalLMPreprocessor,
)
from keras_hub.src.models.gemma.gemma_tokenizer import GemmaTokenizer
from keras_hub.src.models.gpt2.gpt2_causal_lm_preprocessor import (
    GPT2CausalLMPreprocessor,
)
from keras_hub.src.models.gpt2.gpt2_preprocessor import GPT2Preprocessor
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class TestCausalLMPreprocessor(TestCase):
    def test_preset_accessors(self):
        bert_presets = set(BertTokenizer.presets.keys())
        gpt2_presets = set(GPT2Preprocessor.presets.keys())
        all_presets = set(CausalLMPreprocessor.presets.keys())
        self.assertTrue(bert_presets.isdisjoint(all_presets))
        self.assertTrue(gpt2_presets.issubset(all_presets))

    @pytest.mark.large
    def test_from_preset(self):
        self.assertIsInstance(
            CausalLMPreprocessor.from_preset("gpt2_base_en"),
            GPT2CausalLMPreprocessor,
        )
        self.assertIsInstance(
            GPT2CausalLMPreprocessor.from_preset("gpt2_base_en"),
            GPT2CausalLMPreprocessor,
        )

    @pytest.mark.large
    def test_from_preset_with_sequence_length(self):
        preprocessor = CausalLMPreprocessor.from_preset(
            "gpt2_base_en", sequence_length=16
        )
        self.assertEqual(preprocessor.sequence_length, 16)

    @pytest.mark.large
    def test_from_preset_errors(self):
        with self.assertRaises(ValueError):
            # No loading on an incorrect class.
            GPT2CausalLMPreprocessor.from_preset("bert_tiny_en_uncased")
        with self.assertRaises(ValueError):
            # No loading on a non-keras model.
            GPT2CausalLMPreprocessor.from_preset("hf://spacy/en_core_web_sm")

    def test_export_supported_preprocessor(self):
        proto = os.path.join(self.get_test_data_dir(), "gemma_export_vocab.spm")
        tokenizer = GemmaTokenizer(proto=proto)
        preprocessor = GemmaCausalLMPreprocessor(tokenizer=tokenizer)
        export_path = os.path.join(self.get_temp_dir(), "export_preprocessor")
        preprocessor.export_to_transformers(export_path)
        # Basic check: tokenizer config exists
        self.assertTrue(
            os.path.exists(os.path.join(export_path, "tokenizer_config.json"))
        )

    def test_export_missing_tokenizer(self):
        preprocessor = GemmaCausalLMPreprocessor(tokenizer=None)
        export_path = os.path.join(
            self.get_temp_dir(), "export_missing_tokenizer"
        )
        with self.assertRaises(ValueError):
            preprocessor.export_to_transformers(export_path)

    IDS = [[1, 4, 9, 5, 7, 2, 0, 0], [1, 4, 9, 0, 0, 0, 0, 0]]
    MASK = [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]]
    EXPECTED = ["the quick brown fox", "the quick"]

    def _make_gemma_preprocessor(self, **kwargs):
        proto = os.path.join(self.get_test_data_dir(), "gemma_test_vocab.spm")
        tokenizer = GemmaTokenizer(proto=proto)
        return CausalLMPreprocessor(
            tokenizer=tokenizer, sequence_length=8, **kwargs
        )

    def test_generate_postprocess_int_numpy_mask(self):
        preprocessor = self._make_gemma_preprocessor()
        output = preprocessor.generate_postprocess(
            {
                "token_ids": np.array(self.IDS, dtype="int32"),
                "padding_mask": np.array(self.MASK, dtype="int64"),
            }
        )
        self.assertEqual(output, self.EXPECTED)

    @pytest.mark.requires_tf
    def test_generate_postprocess_in_tf_function_and_tf_data(self):
        preprocessor = self._make_gemma_preprocessor()
        inputs = {
            "token_ids": np.array(self.IDS, dtype="int32"),
            "padding_mask": np.array(self.MASK, dtype="bool"),
        }

        with mock.patch.object(
            preprocessor,
            "_generate_postprocess_python",
            side_effect=AssertionError("Python path must not run"),
        ):

            @tf.function
            def postprocess_fn(x):
                return preprocessor.generate_postprocess(x)

            tf_fn_output = [
                s.decode("utf-8") for s in postprocess_fn(inputs).numpy()
            ]
            self.assertEqual(tf_fn_output, self.EXPECTED)

            ds = (
                tf.data.Dataset.from_tensor_slices(inputs)
                .batch(2)
                .map(preprocessor.generate_postprocess)
            )
            ds_output = [s.decode("utf-8") for s in next(iter(ds)).numpy()]
            self.assertEqual(ds_output, self.EXPECTED)

    @pytest.mark.requires_tf
    def test_generate_postprocess_forced_tf_bfloat16_mask(self):
        # The eager TF path converts inputs to NumPy first, which is what lets
        # a torch `bfloat16` mask reach the TensorFlow ops.
        preprocessor = self._make_gemma_preprocessor(
            _allow_python_workflow=False
        )
        mask_bf16 = keras.ops.cast(
            keras.ops.convert_to_tensor(np.array(self.MASK, dtype="float32")),
            "bfloat16",
        )
        output = preprocessor.generate_postprocess(
            {
                "token_ids": np.array(self.IDS, dtype="int32"),
                "padding_mask": mask_bf16,
            }
        )
        self.assertEqual(output, self.EXPECTED)

    @pytest.mark.requires_tf
    def test_generate_postprocess_tf_function_closure_bfloat16_mask(self):
        # Concrete backend tensors captured by closure inside `tf.function`
        # still need NumPy conversion on torch.
        preprocessor = self._make_gemma_preprocessor()
        ids = keras.ops.array(self.IDS, dtype="int32")
        mask_bf16 = keras.ops.cast(
            keras.ops.convert_to_tensor(np.array(self.MASK, dtype="float32")),
            "bfloat16",
        )

        @tf.function
        def postprocess_fn():
            return preprocessor.generate_postprocess(
                {"token_ids": ids, "padding_mask": mask_bf16}
            )

        tf_fn_output = [s.decode("utf-8") for s in postprocess_fn().numpy()]
        self.assertEqual(tf_fn_output, self.EXPECTED)

    @pytest.mark.requires_tf
    def test_generate_postprocess_ragged_tensor(self):
        uneven_inputs = {
            "token_ids": tf.ragged.constant(
                [[1, 4, 9, 5, 7, 2], [1, 4, 9, 0]], dtype="int32"
            ),
            "padding_mask": tf.ragged.constant(
                [
                    [True, True, True, True, True, True],
                    [True, True, True, False],
                ],
                dtype="bool",
            ),
        }
        mixed_inputs = {
            "token_ids": tf.ragged.constant(self.IDS, dtype="int32"),
            "padding_mask": np.array(self.MASK, dtype="bool"),
        }

        py_preprocessor = self._make_gemma_preprocessor()
        with mock.patch.object(
            py_preprocessor,
            "_generate_postprocess_tf",
            side_effect=AssertionError("TF path must not run"),
        ):
            self.assertEqual(
                py_preprocessor.generate_postprocess(uneven_inputs),
                self.EXPECTED,
            )
            self.assertEqual(
                py_preprocessor.generate_postprocess(mixed_inputs),
                self.EXPECTED,
            )

        tf_preprocessor = self._make_gemma_preprocessor(
            _allow_python_workflow=False
        )
        with mock.patch.object(
            tf_preprocessor,
            "_generate_postprocess_python",
            side_effect=AssertionError("Python path must not run"),
        ):
            self.assertEqual(
                tf_preprocessor.generate_postprocess(uneven_inputs),
                self.EXPECTED,
            )
            self.assertEqual(
                tf_preprocessor.generate_postprocess(mixed_inputs),
                self.EXPECTED,
            )

        with mock.patch.object(
            py_preprocessor,
            "_generate_postprocess_python",
            side_effect=AssertionError("Python path must not run"),
        ):

            @tf.function
            def postprocess_ragged(x):
                return py_preprocessor.generate_postprocess(x)

            fn_output = [
                s.decode("utf-8")
                for s in postprocess_ragged(uneven_inputs).numpy()
            ]
            self.assertEqual(fn_output, self.EXPECTED)

            ds = (
                tf.data.Dataset.from_tensor_slices(uneven_inputs)
                .ragged_batch(2)
                .map(py_preprocessor.generate_postprocess)
            )
            ds_output = [s.decode("utf-8") for s in next(iter(ds)).numpy()]
            self.assertEqual(ds_output, self.EXPECTED)

    @pytest.mark.requires_tf
    def test_generate_postprocess_tf_list_and_tuple_closure(self):
        preprocessor = self._make_gemma_preprocessor()
        bool_mask = [[bool(v) for v in row] for row in self.MASK]
        expected_ids = [[4, 9, 5, 7], [4, 9]]
        cases = (
            (self.IDS, bool_mask),
            (
                tuple(tuple(r) for r in self.IDS),
                tuple(tuple(r) for r in bool_mask),
            ),
            (
                [keras.ops.array(r, dtype="int32") for r in self.IDS],
                [
                    keras.ops.cast(
                        keras.ops.array(r, dtype="float32"), "bfloat16"
                    )
                    for r in self.MASK
                ],
            ),
        )
        # Patch `detokenize` to inspect stripped IDs directly because
        # SentencePiece drops control tokens on decode.
        with mock.patch.object(
            preprocessor.tokenizer, "detokenize", side_effect=lambda t: t
        ):
            for ids, mask in cases:

                @tf.function
                def run_closure():
                    return preprocessor.generate_postprocess(
                        {"token_ids": ids, "padding_mask": mask}
                    )

                self.assertEqual(run_closure().to_list(), expected_ids)
