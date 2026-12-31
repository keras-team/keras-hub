from unittest import mock

import keras
import pytest
from keras.src.saving import serialization_lib

from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.byte_pair_tokenizer import BytePairTokenizer
from keras_hub.src.tokenizers.byte_pair_tokenizer import bytes_to_unicode
from keras_hub.src.tokenizers.byte_pair_tokenizer import split_strings_for_bpe
from keras_hub.src.utils.tensor_utils import tf

VOCAB_PATH = keras.utils.get_file(
    None,
    "https://storage.googleapis.com/keras-nlp/models/roberta_base/vocab.json",
)
MERGE_PATH = keras.utils.get_file(
    None,
    "https://storage.googleapis.com/keras-nlp/models/roberta_base/merges.txt",
)


class BytePairTokenizerTest(TestCase):
    def setUp(self):
        super().setUp()
        self._allow_python_workflow = True
        self.tokenizer = BytePairTokenizer(
            vocabulary=VOCAB_PATH,
            merges=MERGE_PATH,
            _allow_python_workflow=self._allow_python_workflow,
        )

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=BytePairTokenizer,
            init_kwargs={
                "vocabulary": VOCAB_PATH,
                "merges": MERGE_PATH,
                "_allow_python_workflow": self._allow_python_workflow,
            },
            input_data=[
                "I am just a test string",
                "I am also a test string",
            ],
            expected_output=[
                [100, 524, 95, 10, 1296, 6755],
                [100, 524, 67, 10, 1296, 6755],
            ],
        )

    def test_tokenize_list_input(self):
        input_data = ["brown.", "black."]
        call_output = self.tokenizer(input_data)
        tokenize_output = self.tokenizer.tokenize(input_data)
        expected = [[31876, 4], [14178, 4]]
        self.assertAllEqual(call_output, expected)
        self.assertAllEqual(tokenize_output, expected)

    @pytest.mark.requires_tf
    def test_tokenize_tensor_input(self):
        input_data = tf.convert_to_tensor(["brown.", "black."])
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [[31876, 4], [14178, 4]])

    def test_tokenize_string_output(self):
        input_data = ["quick brown fox.", "slow black bear."]
        tokenizer = BytePairTokenizer(
            vocabulary=VOCAB_PATH,
            merges=MERGE_PATH,
            dtype="string",
            _allow_python_workflow=self._allow_python_workflow,
        )
        call_output = tokenizer(input_data)
        expected = [
            ["quick", "Ġbrown", "Ġfox", "."],
            ["slow", "Ġblack", "Ġbear", "."],
        ]
        self.assertAllEqual(call_output, expected)

    def test_string_output_padding(self):
        vocab = {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4}
        merges = ["a b", "Ġ ab"]
        data = ["ab", "ab ab"]
        tokenizer = BytePairTokenizer(
            vocabulary=vocab,
            merges=merges,
            dtype="string",
            sequence_length=4,
            _allow_python_workflow=self._allow_python_workflow,
        )
        expected = [["ab", "", "", ""], ["ab", "Ġab", "", ""]]
        self.assertAllEqual(tokenizer(data), expected)
        self.assertAllEqual(tokenizer("ab"), expected[0])
        if tf is not None:
            dataset = tf.data.Dataset.from_tensor_slices(data).batch(2)
            self.assertAllEqual(next(iter(dataset.map(tokenizer))), expected)

    def test_int_output_empty_batch_with_sequence_length(self):
        tokenizer = BytePairTokenizer(
            vocabulary={"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4},
            merges=["a b", "Ġ ab"],
            sequence_length=4,
            _allow_python_workflow=True,
        )
        python_output = tokenizer([])
        self.assertEqual(tuple(python_output.shape), (0, 4))
        if tf is not None:
            tf_output = tf.function(tokenizer)(tf.constant([], dtype=tf.string))
            self.assertEqual(tuple(tf_output.shape), tuple(python_output.shape))

    def _check_padding_with_pad_token(self, dtype, expected):
        class PadTokenizer(BytePairTokenizer):
            def __init__(self, **kwargs):
                self._add_special_token("<pad>", "pad_token")
                super().__init__(**kwargs)

        tokenizer = PadTokenizer(
            vocabulary={"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "<pad>": 5},
            merges=["a b", "Ġ ab"],
            dtype=dtype,
            sequence_length=4,
            _allow_python_workflow=self._allow_python_workflow,
        )
        data = ["ab", "ab ab"]
        self.assertAllEqual(tokenizer(data), expected)
        self.assertAllEqual(tokenizer("ab"), expected[0])
        if tf is not None:
            dataset = tf.data.Dataset.from_tensor_slices(data).batch(2)
            self.assertAllEqual(next(iter(dataset.map(tokenizer))), expected)

    def test_int_output_padding_uses_pad_token_id(self):
        self._check_padding_with_pad_token(
            "int32", [[3, 5, 5, 5], [3, 4, 5, 5]]
        )

    def test_string_output_padding_uses_pad_token(self):
        pad = "<pad>"
        self._check_padding_with_pad_token(
            "string",
            [["ab", pad, pad, pad], ["ab", "Ġab", pad, pad]],
        )

    def test_tokenize_with_special_tokens(self):
        vocab = {"sp": 0, "s": 1, "p": 2}
        merges = ["s p"]
        tokenizer = BytePairTokenizer(
            vocabulary=vocab,
            merges=merges,
            unsplittable_tokens=["s", "p"],
            _allow_python_workflow=self._allow_python_workflow,
        )
        output = tokenizer("sp")
        self.assertAllEqual(output, [1, 2])

        # If not setting special tokens, "sp" is one token.
        tokenizer = BytePairTokenizer(
            vocabulary=vocab,
            merges=merges,
            _allow_python_workflow=self._allow_python_workflow,
        )
        output = tokenizer("sp")
        self.assertAllEqual(output, [0])

    def test_tokenize_with_many_unsplittable_tokens(self):
        # From the eleventh token on, the internal alternates share prefixes
        # (e.g. "ĴB" and "ĴBA"), which must not corrupt each other.
        special_tokens = [f"<|t{i}|>" for i in range(100)]
        vocab = {"a": 0, "b": 1, "Ġ": 2, "Ġa": 3}
        vocab.update({token: 4 + i for i, token in enumerate(special_tokens)})
        tokenizer = BytePairTokenizer(
            vocabulary=vocab,
            merges=["Ġ a"],
            unsplittable_tokens=special_tokens,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = ["<|t1|><|t10|>a", " a<|t99|>b<|t12|>", "<|t0|>"]
        expected = [[5, 14, 0], [3, 103, 1, 16], [4]]
        self.assertAllEqual(tokenizer(inputs), expected)

    @pytest.mark.requires_tf
    def test_tokenize_with_many_unsplittable_tokens_tf_data(self):
        # Tracing under `tf.data` stays fast with many unsplittable tokens.
        special_tokens = [f"<|t{i}|>" for i in range(100)]
        vocab = {"a": 0, "b": 1, "Ġ": 2, "Ġa": 3}
        vocab.update({token: 4 + i for i, token in enumerate(special_tokens)})
        tokenizer = BytePairTokenizer(
            vocabulary=vocab,
            merges=["Ġ a"],
            unsplittable_tokens=special_tokens,
            _allow_python_workflow=self._allow_python_workflow,
        )
        inputs = ["<|t1|><|t10|>a", " a<|t99|>b<|t12|>", "<|t0|>"]
        expected = [[5, 14, 0], [3, 103, 1, 16], [4]]
        ds = tf.data.Dataset.from_tensor_slices(inputs).batch(3)
        output = ds.map(tokenizer).get_single_element()
        self.assertAllEqual(output, expected)

    def test_tokenize_with_more_than_ten_special_tokens(self):
        # The TensorFlow placeholders are `ĴA`, `ĴB`, ..., `ĴBA`, so from the
        # eleventh token on a placeholder starts with an earlier one.
        tokens = [f"<|t{i}|>" for i in range(12)]
        vocab = {"sp": 0, "s": 1, "p": 2}
        for token in tokens:
            vocab[token] = len(vocab)
        tokenizer = BytePairTokenizer(
            vocabulary=vocab,
            merges=["s p"],
            unsplittable_tokens=tokens,
            _allow_python_workflow=self._allow_python_workflow,
        )
        for token in tokens:
            self.assertAllEqual(tokenizer(token), [vocab[token]])
        output = tokenizer(f"sp{tokens[10]}{tokens[1]}")
        self.assertAllEqual(output, [0, vocab[tokens[10]], vocab[tokens[1]]])

    def test_tokenize_prefix_space(self):
        input_data = ["brown.", "black."]
        tokenizer = BytePairTokenizer(
            vocabulary=VOCAB_PATH,
            merges=MERGE_PATH,
            dtype="string",
            add_prefix_space=True,
            _allow_python_workflow=self._allow_python_workflow,
        )
        call_output = tokenizer(input_data)

        expected = [["Ġbrown", "."], ["Ġblack", "."]]
        self.assertAllEqual(call_output, expected)

    def test_tokenize_scalar_input(self):
        input_data = "brown."
        encoded = self.tokenizer.tokenize(input_data)
        self.assertAllEqual(encoded, [31876, 4])

    def test_tokenize_scalar_dtype(self):
        # An unbatched sequence is dense, so it must come back with the
        # layer's `compute_dtype` rather than NumPy's default int64.
        output = self.tokenizer("brown.")
        self.assertLen(output.shape, 1)
        self.assertDTypeEqual(output, "int32")

    def test_detokenize_scalar_input(self):
        input_data = ["quick brown fox."]
        encoded = self.tokenizer.tokenize(input_data)
        decoded = self.tokenizer.detokenize(encoded)
        self.assertAllEqual(input_data, decoded)

    def test_detokenize_list_input(self):
        input_data = ["quick brown fox.", "slow bear"]
        encoded = self.tokenizer.tokenize(input_data)
        decoded = self.tokenizer.detokenize(encoded)
        self.assertAllEqual(input_data, decoded)

    def test_error_id_out_of_vocabulary(self):
        with self.assertRaises(ValueError):
            self.tokenizer.id_to_token(self.tokenizer.vocabulary_size())
        with self.assertRaises(ValueError):
            self.tokenizer.id_to_token(-1)

    def test_tf_workflow_without_tensorflow_raises(self):
        if not self._allow_python_workflow:
            self.skipTest("Already tested in BytePairTokenizerTest.")
        with mock.patch("keras_hub.src.utils.tensor_utils.tf", None):
            tokenizer = BytePairTokenizer(
                vocabulary=VOCAB_PATH,
                merges=MERGE_PATH,
                _allow_python_workflow=False,
            )
            revived = BytePairTokenizer.from_config(tokenizer.get_config())
            self.assertEqual(set(dir(tokenizer)), set(dir(revived)))
            self.run_serialization_test(tokenizer)

            stale = BytePairTokenizer(
                vocabulary={"a": 0, "b": 1, "ab": 2},
                merges=["a b"],
                _allow_python_workflow=True,
            )
            self.assertIsNotNone(stale._tokenizer)
            stale._allow_python_workflow = False
            stale.set_vocabulary_and_merges(
                {"a": 0, "b": 1, "ab": 2},
                ["a b"],
            )
            self.assertIsNone(stale._tokenizer)

            # A failed TF build must not leave partial state behind.
            vocabulary = tokenizer.vocabulary
            with self.assertRaisesRegex(ImportError, "requires `tensorflow`"):
                tokenizer._set_vocabulary_and_merges_tf({"x": 0}, [])
            self.assertIs(tokenizer.vocabulary, vocabulary)

            with self.assertRaisesRegex(ImportError, "requires `tensorflow`"):
                tokenizer.tokenize("brown.")

    def test_token_to_id(self):
        tokenizer = BytePairTokenizer(
            vocabulary={"a": 0, "b": 1, "ab": 2},
            merges=["a b"],
            _allow_python_workflow=self._allow_python_workflow,
        )
        self.assertEqual(tokenizer.token_to_id("ab"), 2)
        with self.assertRaises(ValueError):
            tokenizer.token_to_id("missing")

    def test_bpe_subclasses_tf_workflow_without_tensorflow(self):
        if not self._allow_python_workflow:
            self.skipTest("Already tested in BytePairTokenizerTest.")
        from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
        from keras_hub.src.models.gpt2.gpt2_tokenizer import GPT2Tokenizer
        from keras_hub.src.models.roberta.roberta_tokenizer import (
            RobertaTokenizer,
        )
        from keras_hub.src.models.sam3.sam3_tokenizer import SAM3Tokenizer

        cases = [
            (
                CLIPTokenizer,
                {
                    "a": 0,
                    "b": 1,
                    "ab": 2,
                    "<|startoftext|>": 3,
                    "<|endoftext|>": 4,
                },
                4,
            ),
            (
                SAM3Tokenizer,
                {
                    "a": 0,
                    "b": 1,
                    "ab": 2,
                    "<|startoftext|>": 3,
                    "<|endoftext|>": 4,
                },
                4,
            ),
            (
                GPT2Tokenizer,
                {"a": 0, "b": 1, "ab": 2, "<|endoftext|>": 3},
                3,
            ),
            (
                RobertaTokenizer,
                {
                    "a": 0,
                    "b": 1,
                    "ab": 2,
                    "<s>": 3,
                    "<pad>": 4,
                    "</s>": 5,
                    "<mask>": 6,
                },
                5,
            ),
        ]
        with mock.patch("keras_hub.src.utils.tensor_utils.tf", None):
            for cls, vocab, expected_end_id in cases:
                tok = cls(
                    vocabulary=vocab,
                    merges=["a b"],
                    _allow_python_workflow=False,
                )
                self.assertEqual(tok.end_token_id, expected_end_id)
                self.assertEqual(
                    tok.id_to_token(expected_end_id), tok.end_token
                )
                revived = cls.from_config(tok.get_config())
                self.assertEqual(set(dir(tok)), set(dir(revived)))
                with self.assertRaisesRegex(
                    ImportError, "requires `tensorflow`"
                ):
                    tok.tokenize("ab")

    def test_whitespace_split(self):
        input_data = "\n\n\n  s"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [50140, 50118, 1437, 579])

        input_data = "  \n\n\ns"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [1437, 1437, 50140, 50118, 29])

        # This is important for Llama3 which uses the \n\n sequence in chat
        # templates: \n\n must be tokenized as a single token
        input_data = "Hello\n\nHello"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [31414, 50140, 31414])

        input_data = "Hello\n\n\n\nHello"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [31414, 50140, 50140, 31414])

        input_data = "Hello\n\n"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [31414, 50140])

        input_data = "Hello\n\n\n\n"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [31414, 50140, 50140])

    def test_special_whitespace(self):
        input_data = "\xa0 \xa0 \x3000 s"
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, [50141, 50143, 12096, 579])

    def test_cjk_input(self):
        input_data = "素晴らしい！芭比Q啦～"
        # Black formats long list by one element per line, which is bad to read.
        expected = [36714, 20024, 21402, 37127, 27, 20024, 48945, 47918]
        expected += [47780, 43251, 4394, 10172, 36484, 27969, 12410, 37127]
        expected += [10965, 10674, 1864, 42393, 15722, 18164, 43251, 10809]
        expected += [17772]
        encoded = self.tokenizer(input_data)
        self.assertAllEqual(encoded, expected)

    def test_safe_mode_vocabulary_file_disallowed(self):
        import os

        temp_dir = self.get_temp_dir()
        vocab_path = os.path.join(temp_dir, "vocab.json")
        merges_path = os.path.join(temp_dir, "merges.txt")

        with open(vocab_path, "w") as file:
            file.write('{"<|endoftext|>": 0, "the": 1, "quick": 2}')
        with open(merges_path, "w") as file:
            file.write("t h\nthe quick")

        tokenizer = BytePairTokenizer()
        with serialization_lib.SafeModeScope(True):
            with self.assertRaisesRegex(
                ValueError,
                r"Requested the loading of a vocabulary file outside of the "
                r"model archive.*Vocabulary file: .*vocab\.json",
            ):
                tokenizer.set_vocabulary_and_merges(vocab_path, merges_path)


class _CharSplitBytePairTokenizer(BytePairTokenizer):
    """Splits on every non-space character in the TensorFlow workflow."""

    def _split_strings_tf(self, inputs):
        return split_strings_for_bpe(
            inputs, self.unsplittable_tokens, split_pattern_1=r"\S"
        )


@pytest.mark.requires_tf
class BytePairTokenizerTFTest(BytePairTokenizerTest):
    """Set `_allow_python_workflow=False` to test TF execution."""

    def setUp(self):
        super().setUp()
        self._allow_python_workflow = False
        self.tokenizer = BytePairTokenizer(
            vocabulary=VOCAB_PATH,
            merges=MERGE_PATH,
            _allow_python_workflow=self._allow_python_workflow,
        )

    def test_split_strings_tf_override_is_used(self):
        # A subclass can replace the TensorFlow pre-split through the
        # `_split_strings_tf` hook and its `split_pattern_1` argument.
        kwargs = {
            "vocabulary": {"sp": 0, "s": 1, "p": 2},
            "merges": ["s p"],
            "_allow_python_workflow": False,
        }
        self.assertAllEqual(BytePairTokenizer(**kwargs)("sp"), [0])
        self.assertAllEqual(_CharSplitBytePairTokenizer(**kwargs)("sp"), [1, 2])

    def test_split_strings_for_bpe_marker_after_spaces(self):
        # The `६` marker is excluded from the character after a space, so a
        # run of spaces before a literal `६` stays one piece and the marker
        # itself is dropped.
        pieces = split_strings_for_bpe(tf.constant(["a  \u096c"]))
        self.assertEqual(pieces.to_list(), [[b"a", b"  "]])


class BytePairTokenizerPreSplitTest(TestCase):
    def test_words_are_split_before_merging(self):
        # "a  b" must be pre-split into "a", " " and " b". Merges must not
        # cross these boundaries, so "ĠĠ" is never formed.
        vocab = {"a": 0, "b": 1, "Ġ": 2, "ĠĠ": 3, "Ġb": 4}
        merges = ["Ġ Ġ", "Ġ b"]
        tokenizer = BytePairTokenizer(vocabulary=vocab, merges=merges)
        self.assertAllEqual(tokenizer("a  b"), [0, 2, 4])
        self.assertAllEqual(tokenizer("a b"), [0, 4])

    def test_digits_are_not_grouped(self):
        # Digit runs are kept together (GPT-2 pre-tokenization), so the
        # merges can build the 4-digit token.
        vocab = {"1": 0, "2": 1, "3": 2, "4": 3, "12": 4, "123": 5, "1234": 6}
        merges = ["1 2", "12 3", "123 4"]
        tokenizer = BytePairTokenizer(vocabulary=vocab, merges=merges)
        self.assertAllEqual(tokenizer("1234"), [6])

    def test_python_and_tf_workflows_agree(self):
        vocab = {c: i for i, c in enumerate(bytes_to_unicode()[1])}
        merges = ["Ġ Ġ", "Ġ b", "t h", "th e", "Ġ t", "1 2", "12 3", "123 4"]
        for merge in merges:
            vocab[merge.replace(" ", "")] = len(vocab)
        inputs = [
            "a  b",
            "  the the",
            "it's 12345 and 1234",
            "line one\n  indented\nthe end",
        ]
        python_tokenizer = BytePairTokenizer(
            vocabulary=vocab, merges=merges, _allow_python_workflow=True
        )
        tf_tokenizer = BytePairTokenizer(
            vocabulary=vocab, merges=merges, _allow_python_workflow=False
        )
        for text in inputs:
            self.assertAllEqual(python_tokenizer(text), tf_tokenizer(text))
