import os
from unittest.mock import MagicMock
from unittest.mock import patch

import grain
import numpy as np
import pytest
from keras.src.saving import serialization_lib

from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.sentence_piece_tokenizer import (
    SentencePieceTokenizer,
)


class SentencePieceTokenizerTest(TestCase):
    def setUp(self):
        super().setUp()
        self._allow_python_workflow = True
        self.proto = os.path.join(
            self.get_test_data_dir(), "tokenizer_test_vocab.spm"
        )
        self.tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            _allow_python_workflow=self._allow_python_workflow,
        )

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=SentencePieceTokenizer,
            init_kwargs={
                "proto": self.proto,
                "_allow_python_workflow": self._allow_python_workflow,
            },
            input_data=[
                "the quick brown fox.",
                "the quick",
                "the",
                "quick brown fox.",
            ],
            expected_output=[
                [6, 5, 3, 4],
                [6, 5],
                [6],
                [5, 3, 4],
            ],
        )

    def test_tokenize(self):
        input_data = ["the quick brown fox."]
        call_output = self.tokenizer(input_data)
        tokenize_output = self.tokenizer.tokenize(input_data)
        self.assertAllEqual(call_output, [[6, 5, 3, 4]])
        self.assertAllEqual(tokenize_output, [[6, 5, 3, 4]])

    def test_scalar_tokenize(self):
        input_data = "the quick brown fox."
        call_output = self.tokenizer(input_data)
        tokenize_output = self.tokenizer.tokenize(input_data)
        self.assertAllEqual(call_output, [6, 5, 3, 4])
        self.assertAllEqual(tokenize_output, [6, 5, 3, 4])

    def test_tokenize_scalar_dtype(self):
        # An unbatched sequence is dense, so it must come back with the
        # layer's `compute_dtype` rather than NumPy's default int64.
        output = self.tokenizer("the quick brown fox.")
        self.assertLen(output.shape, 1)
        self.assertDTypeEqual(output, "int32")

    def test_dense_output(self):
        input_data = ["the quick brown fox."]
        tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            sequence_length=10,
            _allow_python_workflow=self._allow_python_workflow,
        )
        output_data = tokenizer(input_data)
        self.assertAllEqual(output_data, [[6, 5, 3, 4, 0, 0, 0, 0, 0, 0]])

    def test_string_tokenize(self):
        input_data = ["the quick brown fox."]
        tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            dtype="string",
            _allow_python_workflow=self._allow_python_workflow,
        )
        output_data = tokenizer(input_data)
        self.assertAllEqual(
            output_data,
            [["▁the", "▁quick", "▁brown", "▁fox."]],
        )

    def test_scalar_bos_eos(self):
        input_data = "the quick brown fox."
        tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            add_bos=True,
            add_eos=True,
            _allow_python_workflow=self._allow_python_workflow,
        )
        output_data = tokenizer(input_data)
        self.assertAllEqual(output_data, [1, 6, 5, 3, 4, 2])

    def test_string_bos_eos(self):
        input_data = ["the quick brown fox."]
        tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            dtype="string",
            add_bos=True,
            add_eos=True,
            _allow_python_workflow=self._allow_python_workflow,
        )
        output_data = tokenizer(input_data)
        self.assertAllEqual(
            output_data, [["<s>", "▁the", "▁quick", "▁brown", "▁fox.", "</s>"]]
        )

    def test_grain_outputs_numpy(self):
        input_data = ["the quick brown fox.", "the quick"]
        # Ragged outputs are python lists.
        (outputs,) = list(
            grain.MapDataset.source([input_data]).map(self.tokenizer)
        )
        self.assertIsInstance(outputs, list)
        self.assertEqual(outputs, [[6, 5, 3, 4], [6, 5]])
        # Dense outputs are numpy arrays.
        tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            sequence_length=5,
            _allow_python_workflow=self._allow_python_workflow,
        )
        outputs = list(grain.MapDataset.source(input_data).map(tokenizer))
        for output in outputs:
            self.assertIsInstance(output, np.ndarray)
        (batch,) = list(
            grain.MapDataset.source(input_data).map(tokenizer).batch(2)
        )
        self.assertAllEqual(batch, [[6, 5, 3, 4, 0], [6, 5, 0, 0, 0]])

    def test_detokenize(self):
        outputs = self.tokenizer.detokenize([6, 5, 3, 4])
        self.assertAllEqual(outputs, "the quick brown fox.")
        outputs = self.tokenizer.detokenize([[6, 5, 3, 4], [6, 4]])
        self.assertAllEqual(outputs, ["the quick brown fox.", "the fox."])

    def test_detokenize_special_tokens(self):
        class SpecialTokenTokenizer(SentencePieceTokenizer):
            def __init__(self, **kwargs):
                self._add_special_token("<s>", "start_token")
                self._add_special_token("</s>", "end_token")
                super().__init__(**kwargs)

        tokenizer = SpecialTokenTokenizer(
            proto=self.proto,
            _allow_python_workflow=self._allow_python_workflow,
        )
        # `"<s>"` (1) and `"</s>"` (2) are `CONTROL` pieces in the proto, which
        # SentencePiece decodes to an empty string. Registered special tokens
        # should be kept, without dropping the whitespace that follows them.
        outputs = tokenizer.detokenize([[1, 6, 5, 3, 4, 2], [6, 5, 2, 3, 4]])
        self.assertAllEqual(
            outputs,
            ["<s> the quick brown fox.</s>", "the quick</s> brown fox."],
        )
        # Special tokens in input text are still not tokenized as such.
        self.assertAllEqual(tokenizer("the <s>"), [6, 0])
        # `CONTROL` pieces that are not special tokens are still dropped.
        outputs = self.tokenizer.detokenize([1, 6, 5, 3, 4, 2])
        self.assertAllEqual(outputs, "the quick brown fox.")

    def test_accessors(self):
        self.assertEqual(
            self.tokenizer.get_vocabulary(),
            ["<unk>", "<s>", "</s>", "▁brown", "▁fox.", "▁quick", "▁the"],
        )
        self.assertEqual(type(self.tokenizer.get_vocabulary()), list)
        self.assertEqual(self.tokenizer.vocabulary_size(), 7)
        self.assertEqual(type(self.tokenizer.vocabulary_size()), int)
        self.assertEqual(self.tokenizer.id_to_token(0), "<unk>")
        self.assertEqual(self.tokenizer.id_to_token(5), "▁quick")
        self.assertEqual(type(self.tokenizer.id_to_token(0)), str)
        self.assertEqual(self.tokenizer.token_to_id("<unk>"), 0)
        self.assertEqual(self.tokenizer.token_to_id("▁quick"), 5)
        self.assertEqual(type(self.tokenizer.token_to_id("<unk>")), int)

    def test_error_id_out_of_vocabulary(self):
        with self.assertRaises(ValueError):
            self.tokenizer.id_to_token(self.tokenizer.vocabulary_size())
        with self.assertRaises(ValueError):
            self.tokenizer.id_to_token(-1)

    def test_from_bytes(self):
        with open(self.proto, "rb") as file:
            proto = file.read()
        tokenizer = SentencePieceTokenizer(
            proto=proto,
            _allow_python_workflow=self._allow_python_workflow,
        )
        output_data = tokenizer(["the quick brown fox."])
        self.assertAllEqual(output_data, [[6, 5, 3, 4]])

    def test_attributes_match_revived_without_tensorflow(self):
        with patch("keras_hub.src.utils.tensor_utils.tf", None):
            tokenizer = SentencePieceTokenizer(
                proto=self.proto,
                _allow_python_workflow=self._allow_python_workflow,
            )
            revived = SentencePieceTokenizer.from_config(tokenizer.get_config())
            self.assertEqual(tokenizer.id_to_token(4), "▁fox.")
        self.assertEqual(set(dir(tokenizer)), set(dir(revived)))

    def test_safe_mode_proto_file_disallowed(self):
        temp_dir = self.get_temp_dir()
        proto_path = os.path.join(temp_dir, "model.spm")
        with open(proto_path, "wb") as file:
            file.write(b"dummy proto data")

        tokenizer = SentencePieceTokenizer()
        with serialization_lib.SafeModeScope(True):
            with self.assertRaisesRegex(
                ValueError,
                r"Requested the loading of a proto file outside of the "
                r"model archive.*Proto file: .*model\.spm",
            ):
                tokenizer.set_proto(proto_path)

    def test_init_with_swig_wrapper(self):
        with patch(
            "keras_hub.src.tokenizers.sentence_piece_tokenizer.spm"
        ) as mock_spm:
            # SWIG wrapper (sentencepiece < 0.2.2)
            processor = MagicMock()
            processor.vocab_size.return_value = 7
            processor.IdToPiece.return_value = ["a", "b", "c"]
            processor.unk_id.return_value = 0

            self.assertTrue(hasattr(processor, "Init"))
            mock_spm.SentencePieceProcessor.return_value = processor

            SentencePieceTokenizer(proto=self.proto)
            processor.Init.assert_called_once()
            mock_spm.SentencePieceProcessor.assert_called_with()

    def test_init_with_pybind11_wrapper(self):
        with patch(
            "keras_hub.src.tokenizers.sentence_piece_tokenizer.spm"
        ) as mock_spm:
            # pybind11 wrapper (sentencepiece >= 0.2.2)
            processor = MagicMock()
            processor.vocab_size.return_value = 7
            processor.IdToPiece.return_value = ["a", "b", "c"]
            processor.unk_id.return_value = 0

            del mock_spm.SentencePieceProcessor.Init
            del processor.Init
            self.assertFalse(hasattr(mock_spm.SentencePieceProcessor, "Init"))
            self.assertFalse(hasattr(processor, "Init"))
            mock_spm.SentencePieceProcessor.return_value = processor

            SentencePieceTokenizer(proto=self.proto)

            with open(self.proto, "rb") as f:
                expected_proto = f.read()

            mock_spm.SentencePieceProcessor.assert_called_with(
                model_proto=expected_proto,
                out_type=int,
                add_bos=False,
                add_eos=False,
                alpha=1.0,
            )


@pytest.mark.requires_tf
class SentencePieceTokenizerTFTest(SentencePieceTokenizerTest):
    """Set `_allow_python_workflow=False` to test TF execution."""

    def setUp(self):
        super().setUp()
        self._allow_python_workflow = False
        self.tokenizer = SentencePieceTokenizer(
            proto=self.proto,
            _allow_python_workflow=self._allow_python_workflow,
        )
