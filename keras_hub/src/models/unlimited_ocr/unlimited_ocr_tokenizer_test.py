import keras
import numpy as np
import pytest

from keras_hub.src.models.unlimited_ocr.unlimited_ocr_tokenizer import (
    UnlimitedOCRTokenizer,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class UnlimitedOCRTokenizerTest(TestCase):
    def setUp(self):
        self.merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        self.merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        self.merges += ["Ġai r", "Ġa i", "pla ne"]
        self.vocab = []
        for merge in self.merges:
            a, b = merge.split(" ")
            self.vocab.extend([a, b, a + b])
        self.vocab += ["!", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]
        self.vocab += ["<｜▁pad▁｜>", "<image>"]
        self.chat_tokens = ["<|User|>", "<|Assistant|>", "<|EOT|>"]
        self.vocab += self.chat_tokens
        self.markers = ["<|det|>", "<|/det|>", "<|grounding|>"]
        self.vocab += self.markers
        self.vocab = sorted(set(self.vocab))
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        # The converter passes the added tokens of `tokenizer.json`.
        special_tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]
        special_tokens += ["<｜▁pad▁｜>", "<image>"]
        special_tokens += self.chat_tokens
        self.init_kwargs = {
            "vocabulary": self.vocab,
            "merges": self.merges,
            "unsplittable_tokens": special_tokens + self.markers,
        }
        self.input_data = [
            "<｜begin▁of▁sentence｜>airplane at airport<｜end▁of▁sentence｜>",
            "<image><|grounding|> airplane airport",
        ]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=UnlimitedOCRTokenizer,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def test_special_token_ids(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        self.assertEqual(
            tokenizer.start_token_id, self.vocab["<｜begin▁of▁sentence｜>"]
        )
        self.assertEqual(
            tokenizer.end_token_id, self.vocab["<｜end▁of▁sentence｜>"]
        )
        self.assertEqual(tokenizer.pad_token_id, self.vocab["<｜▁pad▁｜>"])
        self.assertEqual(tokenizer.image_token_id, self.vocab["<image>"])
        self.assertIn(tokenizer.image_token_id, tokenizer.special_token_ids)

    def test_chat_tokens_are_special(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        for token in self.chat_tokens:
            self.assertEqual(
                list(tokenizer(token)), [self.vocab[token]], msg=token
            )
            self.assertIn(self.vocab[token], tokenizer.special_token_ids)
        self.assertEqual(tokenizer.user_token_id, self.vocab["<|User|>"])
        self.assertEqual(
            tokenizer.assistant_token_id, self.vocab["<|Assistant|>"]
        )
        self.assertEqual(tokenizer.eot_token_id, self.vocab["<|EOT|>"])

    def test_markers_are_single_tokens_but_not_special(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        for marker in self.markers:
            self.assertEqual(
                list(tokenizer(marker)), [self.vocab[marker]], msg=marker
            )
            self.assertNotIn(self.vocab[marker], tokenizer.special_token_ids)

    def test_image_token_is_one_token(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        ids = list(tokenizer("<image><image>"))
        self.assertEqual(ids, [self.vocab["<image>"]] * 2)

    def test_missing_special_token_raises(self):
        vocab = {k: v for k, v in self.vocab.items() if k != "<image>"}
        with self.assertRaisesRegex(ValueError, "<image>"):
            UnlimitedOCRTokenizer(vocabulary=vocab, merges=self.merges)

    def test_pre_tokenizer_matches_checkpoint_split(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        tokenizer._maybe_initialized_tokenizers()

        def split(text):
            pre = tokenizer._tokenizer.pre_tokenizer
            return [piece for piece, _ in pre.pre_tokenize_str(text)]

        # Digits group in threes.
        self.assertEqual(split("1234567"), ["123", "456", "7"])
        # A run of CJK characters is one piece.
        self.assertEqual(split("ab你好cd"), ["ab", "ä½łå¥½", "cd"])
        # Punctuation splits from words. The space joins the next word.
        self.assertEqual(split("Hi, you!"), ["Hi", ",", "Ġyou", "!"])
        # A punctuation mark glues to a following Latin word.
        self.assertEqual(split("a.b"), ["a", ".b"])
        # A line break is its own piece.
        self.assertEqual(split("a\nb"), ["a", "Ċ", "b"])

    def test_no_prefix_space_is_added(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        self.assertFalse(tokenizer.add_prefix_space)

    @pytest.mark.requires_tf
    def test_detokenize_in_tf_data(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        dataset = (
            tf.data.Dataset.from_tensor_slices(self.input_data)
            .batch(2)
            .map(tokenizer)
            .map(tokenizer.detokenize)
        )
        outputs = [x.decode("utf-8") for x in next(iter(dataset)).numpy()]
        expected = tokenizer.detokenize(tokenizer(self.input_data))
        self.assertEqual(outputs, list(expected))

    def test_inputs_above_rank_two_raise_on_the_python_path(self):
        tokenizer = UnlimitedOCRTokenizer(**self.init_kwargs)
        strings = [[self.input_data, self.input_data[::-1]]]
        with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
            tokenizer.tokenize(strings)
        ids = [[[3, 4], [5]], [[6], [7, 8]]]
        with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
            tokenizer.detokenize(ids)
        with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
            tokenizer.detokenize(np.zeros((1, 2, 2), dtype="int32"))
        # The first entry is empty. The rank comes from a later entry.
        with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
            tokenizer.detokenize([[], [[3, 4]]])

    @pytest.mark.requires_tf
    def test_inputs_above_rank_two_raise_in_tf_data(self):
        for sequence_length in (None, 8):
            tokenizer = UnlimitedOCRTokenizer(
                **self.init_kwargs, sequence_length=sequence_length
            )
            data = [[self.input_data, self.input_data[::-1]]]
            dataset = tf.data.Dataset.from_tensors(tf.constant(data))
            with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
                dataset.map(tokenizer)
            # `detokenize` takes token ids, not strings.
            dense_ids = tf.data.Dataset.from_tensors(
                tf.zeros((1, 2, 2), dtype="int32")
            )
            with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
                dense_ids.map(tokenizer.detokenize)
            ragged_ids = tf.data.Dataset.from_tensors(
                tf.ragged.constant([[[3, 4], [5]], [[6]]], ragged_rank=2)
            )
            with self.assertRaisesRegex(ValueError, "rank 1 or 2"):
                ragged_ids.map(tokenizer.detokenize)

    def _to_lists(self, tokens):
        if hasattr(tokens, "to_list"):
            tokens = tokens.to_list()
        elif not isinstance(tokens, (list, tuple)):
            tokens = np.asarray(tokens).tolist()
        return keras.tree.map_structure(
            lambda x: x.decode("utf-8") if isinstance(x, bytes) else x, tokens
        )

    @pytest.mark.requires_tf
    def test_string_dtype_tf_data_matches_direct_call(self):
        for sequence_length in (None, 10):
            tokenizer = UnlimitedOCRTokenizer(
                **self.init_kwargs,
                dtype="string",
                sequence_length=sequence_length,
            )
            expected = self._to_lists(tokenizer(self.input_data))
            dataset = (
                tf.data.Dataset.from_tensor_slices(self.input_data)
                .batch(2)
                .map(tokenizer)
            )
            self.assertEqual(self._to_lists(next(iter(dataset))), expected)
            unbatched = tf.data.Dataset.from_tensor_slices(self.input_data).map(
                tokenizer
            )
            first = self._to_lists(next(iter(unbatched)))
            self.assertEqual(first, expected[0])
        # The padding token is a string, not an id.
        self.assertIn(tokenizer.pad_token, expected[1])

    @pytest.mark.requires_tf
    def test_empty_batch_on_tf_path(self):
        for dtype in ("int32", "string"):
            for sequence_length in (None, 4):
                tokenizer = UnlimitedOCRTokenizer(
                    **self.init_kwargs,
                    dtype=dtype,
                    sequence_length=sequence_length,
                )
                for shape in ((0,), (0, 2)):
                    inputs = tf.zeros(shape, dtype="string")
                    output = tf.function(tokenizer)(inputs)
                    if sequence_length:
                        self.assertEqual(
                            tuple(output.shape), shape + (sequence_length,)
                        )
                    else:
                        self.assertIsInstance(output, tf.RaggedTensor)
                        self.assertEqual(output.shape[0], 0)
                        self.assertEqual(output.shape.rank, len(shape) + 1)
                    self.assertEqual(output.dtype, dtype)
                # The python path gives the same result.
                inputs = tf.zeros((0,), dtype="string")
                self.assertEqual(
                    self._to_lists(tf.function(tokenizer)(inputs)),
                    self._to_lists(tokenizer([])),
                )
                inputs = tf.zeros((0, 2), dtype="string")
                eager = tokenizer(inputs)
                self.assertEqual(self._to_lists(eager), [])
                if sequence_length and dtype == "int32":
                    self.assertEqual(tuple(eager.shape), (0, 2, 4))

    @pytest.mark.requires_tf
    def test_rank_two_input_in_tf_data(self):
        data = [self.input_data, self.input_data[::-1]]
        for dtype in ("int32", "string"):
            for sequence_length in (None, 10):
                tokenizer = UnlimitedOCRTokenizer(
                    **self.init_kwargs,
                    dtype=dtype,
                    sequence_length=sequence_length,
                )
                output = (
                    tf.data.Dataset.from_tensor_slices([data])
                    .map(tokenizer)
                    .get_single_element()
                )
                expected = [self._to_lists(tokenizer(row)) for row in data]
                self.assertEqual(self._to_lists(output), expected)
                # The python path encodes each string alone, as the TF
                # path does, and does not read a row as a sentence pair.
                inputs = tf.constant(data)
                eager = tokenizer(inputs)
                self.assertEqual(self._to_lists(eager), expected)
                self.assertEqual(
                    self._to_lists(tf.function(tokenizer)(inputs)), expected
                )
                self.assertEqual(self._to_lists(tokenizer(data)), expected)
                if sequence_length and dtype == "int32":
                    self.assertEqual(tuple(eager.shape), (2, 2, 10))
