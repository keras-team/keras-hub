from unittest import mock

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.rwkv7.rwkv7_tokenizer import RWKVTokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils import tensor_utils


class RWKVTokenizerTest(TestCase):
    def setUp(self):
        self.vocab = [
            "0 '\\n' 1",
            "1 ' ' 1",
            "2 'the' 3",
            "3 'def' 3",
            "4 'code' 4",
            "5 'hello' 5",
            "6 'world' 5",
            "7 'python' 6",
            "8 'return' 6",
            "9 'function' 8",
        ]
        self.tokenizer = RWKVTokenizer(
            vocabulary=self.vocab,
            pad_token_id=0,
        )
        self.input_data = [
            "hello world",
            "def function",
            "the python",
        ]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=RWKVTokenizer,
            init_kwargs={"vocabulary": self.vocab, "pad_token_id": 0},
            input_data=self.input_data,
            expected_output=[[5, 1, 6], [3, 1, 9], [2, 1, 7]],
        )

    def test_tokenize_basics(self):
        result = self.tokenizer("hello world")
        self.assertAllEqual(result, [5, 1, 6])
        self.assertAllEqual(self.tokenizer(b"hello world"), [5, 1, 6])
        self.assertAllEqual(self.tokenizer(b"\xffhello"), [5])
        empty = self.tokenizer("")
        self.assertEqual(tuple(ops.shape(empty)), (0,))
        with self.assertRaises(ValueError):
            self.tokenizer("xyz")

        str_tokenizer = RWKVTokenizer(
            vocabulary=self.vocab, pad_token_id=0, dtype="string"
        )
        self.assertEqual(str_tokenizer("hello world"), ["hello", " ", "world"])
        self.assertEqual(
            str_tokenizer(["hello world"]), [["hello", " ", "world"]]
        )
        self.assertEqual(
            str_tokenizer([["hello world"], ["the python"]]),
            [[["hello", " ", "world"]], [["the", " ", "python"]]],
        )

        one_based_str = RWKVTokenizer(
            vocabulary=["1 'a' 1", "2 'b' 1"], dtype="string"
        )
        self.assertEqual(one_based_str("b"), ["b"])
        self.assertEqual(one_based_str.id_to_token(2), b"b")

    def test_tokenize_list(self):
        result = self.tokenizer(["hello world", "the python code"])
        self.assertAllEqual(result, [[5, 1, 6], [2, 1, 7, 1, 4]])
        self.assertEqual(self.tokenizer([]), [])
        self.assertEqual(
            self.tokenizer(("hello world", "the")), [[5, 1, 6], [2]]
        )
        self.assertEqual(
            self.tokenizer([["hello world"], ["the python"]]),
            [[[5, 1, 6]], [[2, 1, 7]]],
        )

    def test_detokenize(self):
        result = self.tokenizer.detokenize([[5, 1, 6, 0, 0]])
        self.assertAllEqual(result, ["hello world"])
        self.assertEqual(
            self.tokenizer.detokenize([5, 1, 6, 0, 0]), ["hello world"]
        )
        self.assertEqual(self.tokenizer.detokenize([]), [])
        self.assertEqual(self.tokenizer.detokenize([[]]), [""])
        self.assertEqual(
            self.tokenizer.detokenize(np.array([], dtype="int32")), []
        )
        self.assertEqual(
            self.tokenizer.detokenize(np.empty((0, 2, 3), dtype="int32")), []
        )
        if tensor_utils.tf is not None:
            tf = tensor_utils.tf
            empty_ragged = tf.ragged.constant([], ragged_rank=1, dtype=tf.int32)
            self.assertEqual(self.tokenizer.detokenize(empty_ragged), [])

    def test_detokenize_batch(self):
        result = self.tokenizer.detokenize([[5, 1, 6], [3, 1, 9, 0]])
        self.assertAllEqual(result, ["hello world", "def function"])
        self.assertEqual(
            self.tokenizer.detokenize(np.array([[5, 1, 6, 0]])),
            ["hello world"],
        )
        self.assertEqual(
            self.tokenizer.detokenize(ops.convert_to_tensor([[5, 1, 6, 0]])),
            ["hello world"],
        )

    def test_accessors(self):
        self.assertEqual(self.tokenizer.vocabulary_size(), 10)
        self.assertEqual(self.tokenizer.get_vocabulary(), self.vocab)
        self.assertEqual(self.tokenizer.id_to_token(5), b"hello")
        self.assertEqual(self.tokenizer.token_to_id(b"world"), 6)
        self.assertEqual(self.tokenizer.pad_token_id, 0)

    def test_error_id_out_of_vocabulary(self):
        with self.assertRaises(ValueError):
            self.tokenizer.id_to_token(100)
        with self.assertRaises(ValueError):
            self.tokenizer.id_to_token(-1)

        one_based = RWKVTokenizer(vocabulary=["1 'a' 1", "2 'b' 1"])
        with self.assertRaises(ValueError):
            one_based.id_to_token(0)
        with self.assertRaises(ValueError):
            one_based.id_to_token(3)

    def test_config(self):
        self.run_serialization_test(self.tokenizer)
        cloned = RWKVTokenizer.from_config(self.tokenizer.get_config())
        cloned.set_vocabulary(self.vocab)
        inputs = ["hello world"]
        self.assertAllEqual(self.tokenizer(inputs), cloned(inputs))

    def test_preprocessing_layer(self):
        self.run_preprocessing_layer_test(
            cls=RWKVTokenizer,
            init_kwargs={"vocabulary": self.vocab, "pad_token_id": 0},
            input_data=["hello world", "def function", "pythoncodereturn"],
            expected_output=[[5, 1, 6], [3, 1, 9], [7, 4, 8]],
        )

    def test_rejects_non_literal_vocab_entries(self):
        malicious_vocab = [
            "0 __import__('os').system('echo pwned') 1",
        ]
        with self.assertRaises((ValueError, SyntaxError)):
            RWKVTokenizer(
                vocabulary=malicious_vocab,
                pad_token_id=0,
            )

    def test_bytes_literal_vocab(self):
        vocab = [
            r"0 b'\x00' 1",
            r"1 b'\x01' 1",
        ]
        tok = RWKVTokenizer(
            vocabulary=vocab,
            pad_token_id=0,
        )
        self.assertEqual(tok.vocabulary_size(), 2)

    def test_workflow_dispatch_python(self):
        with (
            mock.patch.object(
                self.tokenizer, "_tokenize_tf", side_effect=AssertionError
            ),
            mock.patch.object(
                self.tokenizer, "_detokenize_tf", side_effect=AssertionError
            ),
        ):
            self.assertAllEqual(self.tokenizer("hello world"), [5, 1, 6])
            self.assertEqual(
                self.tokenizer.tokenize(["hello world"]), [[5, 1, 6]]
            )
            self.assertEqual(
                self.tokenizer.detokenize([[5, 1, 6, 0]]), ["hello world"]
            )

    @pytest.mark.requires_tf
    def test_workflow_dispatch_tf(self):
        tf = tensor_utils.tf
        tf_tokenizer = RWKVTokenizer(
            vocabulary=self.vocab,
            pad_token_id=0,
            _allow_python_workflow=False,
        )
        with (
            mock.patch.object(
                tf_tokenizer, "_tokenize_python", side_effect=AssertionError
            ),
            mock.patch.object(
                tf_tokenizer, "_detokenize_python", side_effect=AssertionError
            ),
        ):
            self.assertAllEqual(tf_tokenizer("hello world"), [5, 1, 6])
            self.assertEqual(
                tf_tokenizer.detokenize([[5, 1, 6, 0]]), ["hello world"]
            )

        tf_one_based = RWKVTokenizer(
            vocabulary=["1 'a' 1", "2 'b' 1"],
            dtype="string",
            _allow_python_workflow=False,
        )
        with mock.patch.object(
            tf_one_based, "_tokenize_python", side_effect=AssertionError
        ):
            self.assertEqual(tf_one_based("b"), ["b"])

        with mock.patch.object(
            self.tokenizer, "_tokenize_python", side_effect=AssertionError
        ):
            ds = tf.data.Dataset.from_tensor_slices(
                ["hello world", "the python"]
            ).map(self.tokenizer)
            self.assertAllEqual(
                list(ds.as_numpy_iterator()), [[5, 1, 6], [2, 1, 7]]
            )
            uneven_ds = (
                tf.data.Dataset.from_tensor_slices(["hello world", "the"])
                .batch(2)
                .map(self.tokenizer)
            )
            uneven_batch = next(iter(uneven_ds))
            self.assertIsInstance(uneven_batch, tf.RaggedTensor)
            self.assertEqual(uneven_batch.to_list(), [[5, 1, 6], [2]])

    @pytest.mark.requires_tf
    def test_tf_data_map_string_dtype(self):
        tf = tensor_utils.tf
        str_tokenizer = RWKVTokenizer(
            vocabulary=self.vocab, pad_token_id=0, dtype="string"
        )
        ds = tf.data.Dataset.from_tensor_slices(["hello world", "the python"])
        unbatched = [
            [x.decode("utf-8") for x in row]
            for row in ds.map(str_tokenizer).as_numpy_iterator()
        ]
        self.assertEqual(
            unbatched, [["hello", " ", "world"], ["the", " ", "python"]]
        )
        batched = [
            [[x.decode("utf-8") for x in row] for row in batch]
            for batch in ds.batch(2).map(str_tokenizer).as_numpy_iterator()
        ]
        self.assertEqual(
            batched, [[["hello", " ", "world"], ["the", " ", "python"]]]
        )
        uneven_ds = tf.data.Dataset.from_tensor_slices(["hello world", "the"])
        uneven_batched = [
            [[x.decode("utf-8") for x in row] for row in batch]
            for batch in uneven_ds.batch(2)
            .map(str_tokenizer)
            .as_numpy_iterator()
        ]
        self.assertEqual(uneven_batched, [[["hello", " ", "world"], ["the"]]])

        one_based_str = RWKVTokenizer(
            vocabulary=["1 'a' 1", "2 'b' 1"], dtype="string"
        )
        one_based_ds = tf.data.Dataset.from_tensor_slices(["b", "ab"])
        one_based_out = [
            [x.decode("utf-8") for x in row]
            for row in one_based_ds.map(one_based_str).as_numpy_iterator()
        ]
        self.assertEqual(one_based_out, [["b"], ["a", "b"]])
