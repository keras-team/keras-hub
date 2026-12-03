import os

import numpy as np
import pytest
from keras.src.saving import serialization_lib

from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.word_piece_tokenizer import WordPieceTokenizer
from keras_hub.src.tokenizers.word_piece_tokenizer import (
    _normalize_with_offsets,
)
from keras_hub.src.utils.tensor_utils import casefold_utf8
from keras_hub.src.utils.tensor_utils import tf
from keras_hub.src.utils.tensor_utils import tf_text

try:
    import grain
except ImportError:
    grain = None


class WordPieceTokenizerTest(TestCase):
    def setUp(self):
        super().setUp()
        self._allow_python_workflow = True

    def make_tokenizer(self, **kwargs):
        return WordPieceTokenizer(
            _allow_python_workflow=self._allow_python_workflow, **kwargs
        )

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=WordPieceTokenizer,
            init_kwargs={
                "_allow_python_workflow": self._allow_python_workflow,
                "vocabulary": [
                    "[UNK]",
                    "the",
                    "qu",
                    "##ick",
                    "br",
                    "##own",
                    "fox",
                    ".",
                ],
            },
            input_data=["the quick brown fox."],
            expected_output=[[1, 2, 3, 4, 5, 6, 7]],
            expected_detokenize_output=["the quick brown fox ."],
        )

    def test_tokenizer_basics_with_non_default_config(self):
        special_tokens = ["@UNK@", "@MASK@"]
        vocab_data = ["@UNK@", "qu", "@@ick", "br", "@@own", "fox", "@MASK@"]
        self.run_preprocessing_layer_test(
            cls=WordPieceTokenizer,
            init_kwargs={
                "_allow_python_workflow": self._allow_python_workflow,
                "vocabulary": vocab_data,
                "lowercase": True,
                "oov_token": "@UNK@",
                "suffix_indicator": "@@",
                "special_tokens": special_tokens,
                "special_tokens_in_strings": True,
            },
            input_data=["quick brown whale @MASK@"],
            expected_output=[[1, 2, 3, 4, 0, 6]],
            expected_detokenize_output=["quick brown @UNK@ @MASK@"],
        )

    def test_tokenize_scalar_dtype(self):
        # An unbatched sequence is dense, so it must come back with the
        # layer's `compute_dtype` rather than NumPy's default int64. This
        # also runs on the TF path via `WordPieceTokenizerTFTest`, pinning
        # the two paths to the same dtype.
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        # Do not call `np.array()` on the output. On the TF path the output
        # is a backend tensor, which on an accelerator lives off-host and
        # cannot be converted to NumPy directly.
        output = tokenizer("the quick brown fox.")
        self.assertLen(output.shape, 1)
        self.assertDTypeEqual(output, "int32")

    def test_tokenize_scalar_string_dtype(self):
        # With a string `dtype` the output is a list of tokens, not an array,
        # so the dtype handling above must not apply.
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, dtype="string")
        output = tokenizer("the quick brown fox.")
        self.assertAllEqual(
            output, ["the", "qu", "##ick", "br", "##own", "fox", "."]
        )

    def test_tokenize_rank_2(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        output = tokenizer([["the fox."], ["the."]])
        self.assertAllEqual(output, [[[1, 6, 7]], [[1, 7]]])

    def test_tokenize_rank_2_dense(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, sequence_length=4
        )
        output = tokenizer([["the fox.", "the."], ["fox.", "the fox."]])
        self.assertEqual(tuple(output.shape), (2, 2, 4))
        self.assertAllEqual(
            output,
            [
                [[1, 6, 7, 0], [1, 7, 0, 0]],
                [[6, 7, 0, 0], [1, 6, 7, 0]],
            ],
        )

    def test_tokenize_ragged(self):
        if not self._allow_python_workflow:
            self.skipTest("Ragged nested list only supported on Python path.")
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        output = tokenizer([["the fox.", "the."], ["fox."]])
        self.assertAllEqual(output, [[[1, 6, 7], [1, 7]], [[6, 7]]])

    def test_dense_output(self):
        input_data = ["the quick brown fox."]
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, sequence_length=10
        )
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [[1, 2, 3, 4, 5, 6, 7, 0, 0, 0]])

    def test_string_tokenize(self):
        input_data = ["the quick brown fox"]
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, dtype="string")
        call_output = tokenizer(input_data)
        self.assertAllEqual(
            call_output,
            [["the", "qu", "##ick", "br", "##own", "fox"]],
        )

    def test_detokenize(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        outputs = tokenizer.detokenize([1, 2, 3, 4, 5, 6])
        self.assertAllEqual(outputs, "the quick brown fox")
        outputs = tokenizer.detokenize([[1, 2, 3, 4, 5, 6], [1, 6]])
        self.assertAllEqual(outputs, ["the quick brown fox", "the fox"])

    def test_accessors(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        self.assertEqual(tokenizer.vocabulary_size(), 7)
        self.assertEqual(
            tokenizer.get_vocabulary(),
            ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"],
        )
        self.assertEqual(tokenizer.id_to_token(0), "[UNK]")
        self.assertEqual(tokenizer.id_to_token(6), "fox")
        self.assertEqual(tokenizer.token_to_id("[UNK]"), 0)
        self.assertEqual(tokenizer.token_to_id("fox"), 6)

    def test_error_id_out_of_vocabulary(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        with self.assertRaises(ValueError):
            tokenizer.id_to_token(tokenizer.vocabulary_size())
        with self.assertRaises(ValueError):
            tokenizer.id_to_token(-1)

    def test_special_tokens_string_dtype(self):
        input_data = ["quick brown whale @MASK@"]
        vocab_data = ["@UNK@", "qu", "@@ick", "br", "@@own", "fox", "@MASK@"]
        special_tokens = ["@UNK@", "@MASK@"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data,
            oov_token="@UNK@",
            suffix_indicator="@@",
            dtype="string",
            special_tokens=special_tokens,
            special_tokens_in_strings=True,
        )
        call_output = tokenizer(input_data)
        self.assertAllEqual(
            call_output,
            [["qu", "@@ick", "br", "@@own", "@UNK@", "@MASK@"]],
        )

    def test_special_tokens_int_dtype(self):
        input_data = ["[UNK] [MASK] [SEP] [PAD] [CLS] the quick brown fox."]
        special_tokens = ["[UNK]", "[MASK]", "[SEP]", "[PAD]", "[CLS]"]
        vocab_data = ["the", "qu", "##ick", "br", "##own", "fox", "."]
        vocab_data = [*special_tokens, *vocab_data]

        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data,
            special_tokens=special_tokens,
            special_tokens_in_strings=True,
        )
        output = tokenizer(input_data)
        self.assertAllEqual(output, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])

    def test_special_tokens_with_lowecase(self):
        input_data = ["[UNK] [MASK] [SEP] [PAD] [CLS] THE QUICK BROWN FOX."]
        special_tokens = ["[UNK]", "[MASK]", "[SEP]", "[PAD]", "[CLS]"]
        vocab_data = ["the", "qu", "##ick", "br", "##own", "fox", "."]
        vocab_data = [*special_tokens, *vocab_data]

        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data,
            lowercase=True,
            special_tokens=special_tokens,
            special_tokens_in_strings=True,
        )
        output = tokenizer(input_data)
        self.assertAllEqual(output, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])

    def test_cjk_tokens(self):
        input_data = ["ah半推zz"]
        vocab_data = ["[UNK]", "推", "敐", "乐", "半", "偷", "匕", "ah", "zz"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, dtype="string")
        call_output = tokenizer(input_data)
        self.assertAllEqual(
            call_output,
            [["ah", "半", "推", "zz"]],
        )

    def test_lowercase(self):
        input_data = ["the QUicK brOWN FOX"]
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, lowercase=True)
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [[1, 2, 3, 4, 5, 6]])

    def test_skip_lowercase(self):
        input_data = ["the QUicK brOWN FOX"]
        vocab_data = ["[UNK]", "the", "QU", "##icK", "br", "##OWN", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, lowercase=False)
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [[1, 2, 3, 4, 5, 0]])

    def test_strip_accents(self):
        input_data = ["á é í ó ú"]
        vocab_data = ["[UNK]", "a", "e", "i", "o", "u"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, strip_accents=True
        )
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [[1, 2, 3, 4, 5]])

    def test_skip_strip_accents(self):
        input_data = ["á é í ó ú"]
        vocab_data = ["[UNK]", "á", "é", "í", "ó", "ú"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, strip_accents=False
        )
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [[1, 2, 3, 4, 5]])

    def test_no_splitting(self):
        input_data = ["t o k e n", "m i s s i n g", "t o k e n"]
        vocab_data = ["[UNK]", "t o k e n"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, split=False)
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [1, 0, 1])

    def test_word_piece_only(self):
        input_data = ["the", "quíck", "Brówn", "Fóx"]
        vocab_data = ["[UNK]", "the", "qu", "##íck", "Br", "##ówn", "Fóx"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data,
            lowercase=False,
            strip_accents=False,
            split=False,
        )
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [1, 2, 3, 4, 5, 6])

    def test_from_file(self):
        vocab_path = os.path.join(self.get_temp_dir(), "vocab.txt")
        input_data = ["the quick brown fox."]
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        with open(vocab_path, "w", encoding="utf-8") as file:
            for piece in vocab_data:
                file.write(piece + "\n")
        tokenizer = self.make_tokenizer(vocabulary=vocab_path)
        call_output = tokenizer(input_data)
        self.assertAllEqual(call_output, [[1, 2, 3, 4, 5, 6, 7]])

    def test_no_oov_token_in_vocabulary(self):
        vocab_data = ["qu", "@@ick", "br", "@@OWN", "fox"]
        with self.assertRaises(ValueError):
            self.make_tokenizer(
                vocabulary=vocab_data,
            )

        vocab_data = ["@UNK@", "qu", "@@ick", "br", "@@OWN", "fox"]
        with self.assertRaises(ValueError):
            self.make_tokenizer(
                vocabulary=vocab_data,
            )

        vocab_data = ["UNK", "qu", "@@ick", "br", "@@OWN", "fox"]
        with self.assertRaises(ValueError):
            self.make_tokenizer(
                vocabulary=vocab_data,
            )

        with self.assertRaises(ValueError):
            self.make_tokenizer(vocabulary=vocab_data, oov_token=None)

    def test_no_splitting_with_special_tokens(self):
        # When `split` is `False`, no special tokens tokenization will be done.
        input_data = [
            "[MASK] t o k e n",
            "m i s s i n g",
            "[MASK]",
            "t o k e n",
        ]
        vocab_data = ["[UNK]", "[MASK]", "t o k e n"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, split=False, special_tokens=["[MASK]"]
        )
        output = tokenizer(input_data)
        self.assertAllEqual(output, [0, 0, 1, 2])

    def test_safe_mode_vocabulary_file_disallowed(self):
        temp_dir = self.get_temp_dir()
        vocab_path = os.path.join(temp_dir, "vocab.txt")
        with open(vocab_path, "w") as file:
            file.write("[UNK]\nthe\nquick\nbrown\nfox\n")

        tokenizer = self.make_tokenizer()
        with serialization_lib.SafeModeScope(True):
            with self.assertRaisesRegex(
                ValueError,
                r"Requested the loading of a vocabulary file outside of the "
                r"model archive.*Vocabulary file: .*vocab\.txt",
            ):
                tokenizer.set_vocabulary(vocab_path)

    def test_split_false_ragged_inputs(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, split=False)
        self.assertAllEqual(
            tokenizer([["the", "quick"], ["Brown", "fox"]]), [[1, 2, 3], [0, 6]]
        )
        if self._allow_python_workflow:
            # A single pre-split word. The TF path only supports batches of
            # words when `split=False`.
            self.assertAllEqual(tokenizer("quick"), [2, 3])

    @pytest.mark.requires_tf
    def test_split_false_ragged_inputs_tf(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, split=False)
        # A batch of pre-split words.
        input_data = tf.ragged.constant([["the", "quick"], ["Brown", "fox"]])
        self.assertAllEqual(tokenizer(input_data), [[1, 2, 3], [0, 6]])

    def test_bytes_and_tensor_inputs(self):
        if not self._allow_python_workflow:
            self.skipTest("The TF path does not accept numpy string arrays.")
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        expected = [[1, 2, 3], [4, 5, 6]]
        self.assertAllEqual(tokenizer([b"the quick", b"brown fox"]), expected)
        self.assertAllEqual(
            tokenizer(np.array(["the quick", "brown fox"])), expected
        )
        self.assertAllEqual(tokenizer(b"the quick"), expected[0])

    @pytest.mark.requires_tf
    def test_bytes_and_tensor_inputs_tf(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        expected = [[1, 2, 3], [4, 5, 6]]
        self.assertAllEqual(
            tokenizer(tf.constant(["the quick", "brown fox"])), expected
        )
        self.assertAllEqual(tokenizer(tf.constant("the quick")), expected[0])

    def test_detokenize_inputs(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        ids = [[1, 2, 3], [4, 5, 6]]
        expected = ["the quick", "brown fox"]
        self.assertAllEqual(tokenizer.detokenize(ids), expected)
        self.assertAllEqual(tokenizer.detokenize(np.array(ids)), expected)
        self.assertAllEqual(tokenizer.detokenize(ids[0]), expected[0])
        self.assertAllEqual(tokenizer.detokenize(np.array(ids[0])), expected[0])
        # Leading suffix tokens and bare suffix indicators are kept as is.
        vocab_data = ["[UNK]", "the", "##", "##ick", "a##b"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        self.assertAllEqual(tokenizer.detokenize([3]), "##ick")
        self.assertAllEqual(tokenizer.detokenize([3, 3]), "##ickick")
        self.assertAllEqual(tokenizer.detokenize([1, 2]), "the ##")
        self.assertAllEqual(tokenizer.detokenize([1, 4, 3]), "the a##bick")
        self.assertAllEqual(tokenizer.detokenize([]), "")

    @pytest.mark.requires_tf
    def test_detokenize_inputs_tf(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        ids = [[1, 2, 3], [4, 5, 6]]
        self.assertAllEqual(
            tokenizer.detokenize(tf.constant(ids, "int32")),
            ["the quick", "brown fox"],
        )

    def test_long_words_map_to_oov(self):
        vocab_data = ["[UNK]", "a", "##a"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        self.assertAllEqual(tokenizer("a" * 100), [1] + [2] * 99)
        self.assertAllEqual(tokenizer("a" * 101), [0])

    def test_tokenize_with_offsets(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, lowercase=True)
        # An out-of-vocabulary word ("whale") is covered by a single token.
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            "The quick brown whale."
        )
        self.assertAllEqual(tokens, [1, 2, 3, 4, 5, 0, 7])
        self.assertAllEqual(starts, [0, 4, 6, 10, 12, 16, 21])
        self.assertAllEqual(ends, [3, 6, 9, 12, 15, 21, 22])
        self.assertDTypeEqual(starts, "int32")
        self.assertDTypeEqual(ends, "int32")

    def test_tokenize_with_offsets_batch(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, dtype="string")
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            ["the fox.", "quick"]
        )
        self.assertAllEqual(tokens, [["the", "fox", "."], ["qu", "##ick"]])
        self.assertAllEqual(starts, [[0, 4, 7], [0, 2]])
        self.assertAllEqual(ends, [[3, 7, 8], [2, 5]])
        # Rank 2 inputs keep their outer dimensions.
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            [["the fox."], ["quick"]]
        )
        self.assertAllEqual(tokens, [[["the", "fox", "."]], [["qu", "##ick"]]])
        self.assertAllEqual(starts, [[[0, 4, 7]], [[0, 2]]])
        self.assertAllEqual(ends, [[[3, 7, 8]], [[2, 5]]])

    def test_tokenize_with_offsets_dense(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox", "."]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, sequence_length=4
        )
        # Offsets are padded with 0 and truncated like the tokens.
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            ["the fox.", "the quick brown fox."]
        )
        self.assertAllEqual(tokens, [[1, 6, 7, 0], [1, 2, 3, 4]])
        self.assertAllEqual(starts, [[0, 4, 7, 0], [0, 4, 6, 10]])
        self.assertAllEqual(ends, [[3, 7, 8, 0], [3, 6, 9, 12]])
        self.assertDTypeEqual(starts, "int32")

    def test_tokenize_with_offsets_normalization(self):
        # Offsets refer to the input string, even when lowercasing and
        # accent stripping change its length: "é" as two characters loses
        # one, while "ß" and "ﬁ" each become two.
        vocab_data = ["[UNK]", "cafe", "stra", "##s", "##e", "fi", "##sh"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data,
            lowercase=True,
            strip_accents=True,
            dtype="string",
        )
        text = "Café cafe\u0301 Straße ﬁsh"
        tokens, starts, ends = tokenizer.tokenize_with_offsets(text)
        self.assertAllEqual(
            tokens,
            ["cafe", "cafe", "stra", "##s", "##s", "##e", "fi", "##sh"],
        )
        self.assertAllEqual(starts, [0, 5, 11, 15, 15, 16, 18, 19])
        self.assertAllEqual(ends, [4, 9, 15, 16, 16, 17, 19, 21])
        self.assertEqual(
            [text[start:end] for start, end in zip(starts, ends)],
            ["Café", "cafe", "Stra", "ß", "ß", "e", "ﬁ", "sh"],
        )

    def test_tokenize_with_offsets_special_tokens_and_cjk(self):
        vocab_data = ["[UNK]", "[MASK]", "ah", "半", "推", "zz"]
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data,
            dtype="string",
            special_tokens=["[MASK]"],
            special_tokens_in_strings=True,
        )
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            "ah半推zz[MASK]ah"
        )
        self.assertAllEqual(tokens, ["ah", "半", "推", "zz", "[MASK]", "ah"])
        self.assertAllEqual(starts, [0, 2, 3, 4, 6, 12])
        self.assertAllEqual(ends, [2, 3, 4, 6, 12, 14])

    def test_tokenize_with_offsets_no_splitting(self):
        # With `split=False`, offsets are relative to each pre-split word.
        vocab_data = ["[UNK]", "the", "qu", "##ick"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data, split=False)
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            ["the", "quick", "whale"]
        )
        self.assertAllEqual(tokens, [1, 2, 3, 0])
        self.assertAllEqual(starts, [0, 0, 2, 0])
        self.assertAllEqual(ends, [3, 2, 5, 5])
        tokens, starts, ends = tokenizer.tokenize_with_offsets(
            [["the", "quick"], ["whale"]]
        )
        self.assertAllEqual(tokens, [[1, 2, 3], [0]])
        self.assertAllEqual(starts, [[0, 0, 2], [0]])
        self.assertAllEqual(ends, [[3, 2, 5], [5]])

    def test_tokenize_with_offsets_normalization_merges_characters(self):
        # Lowercasing applies NFKC, which composes the three Hangul jamo of
        # "\u1100\u1161\u11a8" into the single syllable "각". No prefix of the
        # jamo normalizes to a prefix of "각", so the token must span all
        # three of them.
        tokenizer = self.make_tokenizer(
            vocabulary=["[UNK]", "각"], lowercase=True, strip_accents=False
        )
        text = "\u1100\u1161\u11a8 \u1100\u1161\u11a8"
        tokens, starts, ends = tokenizer.tokenize_with_offsets(text)
        self.assertAllEqual(tokens, [1, 1])
        self.assertAllEqual(starts, [0, 4])
        self.assertAllEqual(ends, [3, 7])

    def test_tokenize_with_offsets_long_combining_run(self):
        # Lowercasing moves the trailing "\u0323" in front of every "\u0301",
        # as it has a lower combining class. Tracking offsets through that
        # must not take quadratic time in the length of the run.
        tokenizer = self.make_tokenizer(
            vocabulary=["[UNK]", "a"], lowercase=True, strip_accents=False
        )
        text = "a" + "\u0301" * 4000 + "\u0323"
        tokens, starts, ends = tokenizer.tokenize_with_offsets(text)
        self.assertAllEqual(tokens, [0])
        self.assertAllEqual(starts, [0])
        self.assertAllEqual(ends, [len(text)])

        # Count the calls to the normalization function directly, as timing
        # would be flaky. Growing one character at a time would take one call
        # per mark here.
        calls = []

        def normalize_fn(x):
            calls.append(x)
            return casefold_utf8(x)

        normalized, starts, ends = _normalize_with_offsets(text, normalize_fn)
        self.assertEqual(normalized, casefold_utf8(text))
        self.assertEqual(len(starts), len(normalized))
        self.assertLess(len(calls), 50)

    def test_tokenize_with_offsets_counts_characters(self):
        # "é" is one character but two UTF-8 bytes. Offsets count characters,
        # including for bytes and tensor inputs.
        tokenizer = self.make_tokenizer(vocabulary=["[UNK]", "fox"])
        for inputs in ["é fox", "é fox".encode("utf-8"), tf.constant("é fox")]:
            tokens, starts, ends = tokenizer.tokenize_with_offsets(inputs)
            self.assertAllEqual(tokens, [0, 1])
            self.assertAllEqual(starts, [0, 2])
            self.assertAllEqual(ends, [1, 5])
        for inputs in [np.array(["é fox"]), tf.constant(["é fox"])]:
            tokens, starts, ends = tokenizer.tokenize_with_offsets(inputs)
            self.assertAllEqual(tokens, [[0, 1]])
            self.assertAllEqual(starts, [[0, 2]])
            self.assertAllEqual(ends, [[1, 5]])

    def test_tokenize_with_offsets_errors_in_tf_function_and_tf_data(self):
        vocab_data = ["[UNK]", "the", "fox"]
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        ds = tf.data.Dataset.from_tensor_slices(["the fox"])
        with self.assertRaisesRegex(NotImplementedError, "tf.data"):
            ds.map(tokenizer.tokenize_with_offsets)

        @tf.function
        def tokenize_fn(inputs):
            return tokenizer.tokenize_with_offsets(inputs)

        with self.assertRaisesRegex(NotImplementedError, "tf.function"):
            tokenize_fn(tf.constant(["the fox"]))

    def test_tokenize_with_offsets_matches_tokenize(self):
        # In `WordPieceTokenizerTFTest`, `tokenize()` runs on the TF path, so
        # this also compares the Python offsets path with `tf_text`.
        corpus = [
            "The quick brown fox.",
            "hi[MASK]there, you! [CLS]x",
            "Hello,World.  多个 test\u200bab",
            "Café cafe\u0301 Straße ﬁsh İ ǅ Σ",
            "x\u0301\u0323y 가각 \u1100\u1161\u11a8",
            "  leading and trailing  ",
            "a" * 101,
            "",
        ]
        vocab_data = [
            "[PAD]", "[UNK]", "[CLS]", "[MASK]", "the", "qu", "##ick", "br",
            "##own", "fox", ".", ",", "!", "hi", "t", "##h", "##ere", "you",
            "x", "y", "test", "a", "##a", "##b", "多", "个", "leading", "and",
            "trailing", "caf", "##e", "##é", "stra", "##s", "##ß", "f",
            "##i", "ﬁ", "##sh", "i", "##\u0307", "##\u0301", "##\u0323",
            "가", "##각",
        ]  # fmt: skip
        for kwargs in [
            {},
            {"lowercase": True},
            {"strip_accents": True},
            {"lowercase": True, "strip_accents": True, "split_on_cjk": False},
            {
                "lowercase": True,
                "special_tokens": ["[MASK]", "[CLS]"],
                "special_tokens_in_strings": True,
            },
            {"dtype": "string", "lowercase": True, "strip_accents": True},
            {"sequence_length": 8},
        ]:
            tokenizer = self.make_tokenizer(vocabulary=vocab_data, **kwargs)
            tokens, starts, ends = tokenizer.tokenize_with_offsets(corpus)
            self.assertAllEqual(tokens, tokenizer.tokenize(corpus))
            for text in corpus:
                tokens, starts, ends = tokenizer.tokenize_with_offsets(text)
                self.assertAllEqual(tokens, tokenizer.tokenize(text))
                if "sequence_length" in kwargs:
                    continue
                # Every token has a non-empty span of `text`, and spans
                # never move backwards.
                starts, ends = starts.tolist(), ends.tolist()
                self.assertEqual(starts, sorted(starts))
                self.assertEqual(ends, sorted(ends))
                for start, end in zip(starts, ends):
                    self.assertTrue(0 <= start < end <= len(text))

    @pytest.mark.skipif(grain is None, reason="grain is not installed")
    def test_grain_outputs_numpy(self):
        vocab_data = ["[UNK]", "the", "qu", "##ick", "br", "##own", "fox"]
        input_data = ["the quick", "brown fox"]
        # Ragged outputs are python lists.
        tokenizer = self.make_tokenizer(vocabulary=vocab_data)
        (outputs,) = list(grain.MapDataset.source([input_data]).map(tokenizer))
        self.assertIsInstance(outputs, list)
        self.assertEqual(outputs, [[1, 2, 3], [4, 5, 6]])
        # Dense outputs are numpy arrays.
        tokenizer = self.make_tokenizer(
            vocabulary=vocab_data, sequence_length=4
        )
        outputs = list(grain.MapDataset.source(input_data).map(tokenizer))
        for output in outputs:
            self.assertIsInstance(output, np.ndarray)
        (batch,) = list(
            grain.MapDataset.source(input_data).map(tokenizer).batch(2)
        )
        self.assertAllEqual(batch, [[1, 2, 3, 0], [4, 5, 6, 0]])
        self.assertAllEqual(batch, tokenizer(input_data))

    @pytest.mark.requires_tf
    @pytest.mark.skipif(tf_text is None, reason="tensorflow-text not installed")
    def test_python_path_matches_tf_path(self):
        if not self._allow_python_workflow:
            self.skipTest("Parity test only runs from the python path.")
        # NOTE: `tf_text.regex_split` truncates strings at "\x00" bytes, so
        # the paths are only compared on inputs without them.
        corpus = [
            "The quick brown fox.",
            "hi[MASK]there, you! [CLS]x",
            "Hello,World.  多个 test\u200bab",
            "á é í ó ú Ç",
            "don't stop-me now...",
            "a$b^c`d{e}~f",
            "  leading and trailing  ",
            "ﬁsh ǅ ß İ Σ",
            "x\xa0y\u3000z\ty\nq",
            "“quoted” — dash…",
            "[MASK][MASK]x[MASK]",
            "quickquick theq the##ick",
            "emoji 😀 test 한국어",
            "a" * 101,
            "",
        ]
        vocab_data = [
            "[PAD]", "[UNK]", "[CLS]", "[MASK]", "the", "qu", "##ick", "br",
            "##own", "fox", ".", ",", "!", "'", "-", "a", "b", "c", "d", "e",
            "x", "y", "z", "##h", "##ere", "t", "hi", "半", "推", "多", "个",
            "test", "you", "now", "don", "##t", "stop", "me", "quick",
            "##quick", "fi", "##sh", "ss", "i", "σ", "emoji", "한국어",
            "leading", "and", "trailing", "“", "”", "—", "…", "dash",
            "quoted", "$", "^", "`", "{", "}", "~", "##a",
        ]  # fmt: skip
        for kwargs in [
            {},
            {"lowercase": True},
            {"strip_accents": True},
            {"lowercase": True, "strip_accents": True, "split_on_cjk": False},
            {
                "lowercase": True,
                "special_tokens": ["[MASK]", "[CLS]"],
                "special_tokens_in_strings": True,
            },
            {"dtype": "string"},
            {"dtype": "string", "lowercase": True, "split_on_cjk": False},
            {"sequence_length": 8},
        ]:
            python_tokenizer = WordPieceTokenizer(
                vocabulary=vocab_data, **kwargs
            )
            tf_tokenizer = WordPieceTokenizer(
                vocabulary=vocab_data, _allow_python_workflow=False, **kwargs
            )
            python_output = python_tokenizer(corpus)
            tf_output = tf_tokenizer(corpus)
            self.assertAllEqual(python_output, tf_output)
            for text in corpus:
                self.assertAllEqual(python_tokenizer(text), tf_tokenizer(text))
            if kwargs.get("dtype", "int32") != "string":
                self.assertAllEqual(
                    python_tokenizer.detokenize(python_output),
                    tf_tokenizer.detokenize(tf_output),
                )
        # Pre-split inputs.
        words = ["the", "quick", "Fox", "ǅ", "theq", "", "hi"]
        ragged = tf.ragged.constant([["the", "quick"], ["Fox"], []])
        for kwargs in [{}, {"lowercase": True, "strip_accents": True}]:
            python_tokenizer = WordPieceTokenizer(
                vocabulary=vocab_data, split=False, **kwargs
            )
            tf_tokenizer = WordPieceTokenizer(
                vocabulary=vocab_data,
                split=False,
                _allow_python_workflow=False,
                **kwargs,
            )
            self.assertAllEqual(python_tokenizer(words), tf_tokenizer(words))
            self.assertAllEqual(python_tokenizer(ragged), tf_tokenizer(ragged))


@pytest.mark.requires_tf
class WordPieceTokenizerTFTest(WordPieceTokenizerTest):
    """Set `_allow_python_workflow=False` to test TF execution."""

    def setUp(self):
        super().setUp()
        self._allow_python_workflow = False
