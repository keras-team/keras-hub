from unittest import mock

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.rwkv7.rwkv7_causal_lm_preprocessor import (
    RWKV7CausalLMPreprocessor,
)
from keras_hub.src.models.rwkv7.rwkv7_tokenizer import RWKVTokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils import tensor_utils


class RWKV7CausalLMPreprocessorTest(TestCase):
    def setUp(self):
        self.vocab = [
            "1 ' ' 1",
            "2 '\\n' 1",
            "3 'the' 3",
            "4 'hello' 5",
            "5 'world' 5",
            "6 'python' 6",
            "7 'code' 4",
            "8 'def' 3",
            "9 'function' 8",
            "10 'return' 6",
        ]
        self.tokenizer = RWKVTokenizer(vocabulary=self.vocab)
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "sequence_length": 16,
        }
        self.input_data = ["the python code"]

    def test_preprocessor_basics(self):
        self.run_preprocessor_test(
            cls=RWKV7CausalLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=(
                {
                    "token_ids": [
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 6, 1]
                    ],
                    "padding_mask": [
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
                    ],
                },
                [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 6, 1, 7]],
                [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]],
            ),
        )

    def test_generate_preprocess(self):
        preprocessor = RWKV7CausalLMPreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(
            self.input_data, sequence_length=14
        )
        for value in x.values():
            self.assertTrue(ops.is_tensor(value))
        self.assertAllEqual(
            x["token_ids"], [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 6, 1]]
        )
        self.assertAllEqual(
            x["input_padding_mask"],
            [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]],
        )
        self.assertAllEqual(
            x["padding_mask"], [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
        )
        self.assertAllEqual(
            x["predict_token_ids"],
            [[7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        )

        # Scalar string forms are treated as a batch of one.
        scalar_inputs = [
            "the python code",
            b"the python code",
            np.array("the python code"),
        ]
        if tensor_utils.tf is not None:
            scalar_inputs.append(tensor_utils.tf.constant("the python code"))
        for scalar in scalar_inputs:
            out = preprocessor.generate_preprocess(scalar, sequence_length=14)
            for key in x:
                self.assertAllEqual(out[key], x[key])

        # Rank-2 string inputs raise ValueError.
        for rank2 in [
            [["the python code"]],
            np.array([["the python code"]]),
        ]:
            with self.assertRaises(ValueError):
                preprocessor.generate_preprocess(rank2, sequence_length=14)

        # Single-token prompt pads prefill with [0] and seeds decode with it.
        single = preprocessor.generate_preprocess(["the"], sequence_length=3)
        self.assertAllEqual(single["token_ids"], [[0] * 16])
        self.assertAllEqual(single["input_padding_mask"], [[0] * 15 + [1]])
        self.assertAllEqual(single["predict_token_ids"], [[3, 0, 0, 0]])
        self.assertAllEqual(single["padding_mask"], [[1, 0, 0, 0]])

        # Prompts longer than `self.sequence_length` are left-truncated.
        short_pre = RWKV7CausalLMPreprocessor(
            tokenizer=self.tokenizer, sequence_length=2
        )
        truncated = short_pre.generate_preprocess(
            self.input_data, sequence_length=2
        )
        self.assertAllEqual(truncated["token_ids"], [[0, 1]])
        self.assertAllEqual(truncated["predict_token_ids"], [[7, 0, 0]])

        with self.assertRaisesRegex(
            ValueError, "`sequence_length` must be specified."
        ):
            preprocessor.generate_preprocess(self.input_data)
        for n in (-1, -2):
            with self.assertRaisesRegex(ValueError, "non-negative"):
                preprocessor.generate_preprocess(
                    self.input_data, sequence_length=n
                )

        for empty_prompt in ([""], "", ["the", ""]):
            with self.assertRaisesRegex(ValueError, "prompt cannot be empty"):
                preprocessor.generate_preprocess(
                    empty_prompt, sequence_length=4
                )
        for empty_batch in ([], (), np.array([], dtype=str)):
            with self.assertRaisesRegex(ValueError, "empty batch"):
                preprocessor.generate_preprocess(empty_batch, sequence_length=4)

    def test_generate_postprocess(self):
        input_tokens = {
            "token_ids": np.array(
                [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 6, 1, 7]]
            ),
            "padding_mask": np.array(
                [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]]
            ),
        }
        preprocessor = RWKV7CausalLMPreprocessor(**self.init_kwargs)
        x = preprocessor.generate_postprocess(input_tokens)
        self.assertEqual(x[0], "the python code")

        # Backend tensors, plain Python lists, bool masks, and 1-D inputs.
        tensor_inputs = {
            "token_ids": ops.convert_to_tensor(input_tokens["token_ids"]),
            "padding_mask": ops.convert_to_tensor(input_tokens["padding_mask"]),
        }
        self.assertEqual(
            preprocessor.generate_postprocess(tensor_inputs),
            ["the python code"],
        )
        list_inputs = {
            "token_ids": input_tokens["token_ids"].tolist(),
            "padding_mask": input_tokens["padding_mask"].tolist(),
        }
        self.assertEqual(
            preprocessor.generate_postprocess(list_inputs),
            ["the python code"],
        )
        bool_mask_inputs = {
            "token_ids": input_tokens["token_ids"],
            "padding_mask": input_tokens["padding_mask"].astype(bool),
        }
        self.assertEqual(
            preprocessor.generate_postprocess(bool_mask_inputs),
            ["the python code"],
        )
        one_d_inputs = {
            "token_ids": input_tokens["token_ids"][0],
            "padding_mask": input_tokens["padding_mask"][0],
        }
        self.assertEqual(
            preprocessor.generate_postprocess(one_d_inputs),
            ["the python code"],
        )
        # Inherited base postprocess: 1-D all-zero mask -> [], non-0/1 mask
        # treated as bool True, mismatched mask shape raises ValueError, and
        # tf.RaggedTensor inputs are supported.
        self.assertEqual(
            preprocessor.generate_postprocess(
                {
                    "token_ids": np.array([3, 1, 6]),
                    "padding_mask": np.array([0, 0, 0]),
                }
            ),
            [],
        )
        self.assertEqual(
            preprocessor.generate_postprocess(
                {
                    "token_ids": np.array([[3, 1, 3]]),
                    "padding_mask": np.array([[2, 2, 2]]),
                }
            ),
            ["the the"],
        )
        with self.assertRaises(ValueError):
            preprocessor.generate_postprocess(
                {
                    "token_ids": np.array([[3, 1, 6], [3, 1, 7]]),
                    "padding_mask": np.array([[1, 1, 1]]),
                }
            )
        if tensor_utils.tf is not None:
            tf = tensor_utils.tf
            ragged_inputs = {
                "token_ids": tf.ragged.constant([[3, 1, 6], [7]]),
                "padding_mask": tf.ragged.constant([[1, 1, 1], [1]]),
            }
            self.assertEqual(
                preprocessor.generate_postprocess(ragged_inputs),
                ["the python", "code"],
            )

    def test_workflow_dispatch_python(self):
        preprocessor = RWKV7CausalLMPreprocessor(**self.init_kwargs)
        post_inputs = {
            "token_ids": np.array([[0, 0, 3, 1, 6, 1, 7]]),
            "padding_mask": np.array([[0, 0, 1, 1, 1, 1, 1]]),
        }
        with (
            mock.patch.object(
                preprocessor, "_call_tf", side_effect=AssertionError
            ),
            mock.patch.object(
                preprocessor,
                "_generate_preprocess_tf",
                side_effect=AssertionError,
            ),
            mock.patch.object(
                preprocessor,
                "_generate_postprocess_tf",
                side_effect=AssertionError,
            ),
            mock.patch.object(
                preprocessor,
                "_call_python",
                wraps=preprocessor._call_python,
            ) as mock_call_py,
            mock.patch.object(
                preprocessor,
                "_generate_preprocess_python",
                wraps=preprocessor._generate_preprocess_python,
            ) as mock_gen_pre_py,
            mock.patch.object(
                preprocessor,
                "_generate_postprocess_python",
                wraps=preprocessor._generate_postprocess_python,
            ) as mock_gen_post_py,
        ):
            x, _, _ = preprocessor(self.input_data)
            self.assertTrue(mock_call_py.called)
            self.assertEqual(tuple(ops.shape(x["token_ids"])), (1, 16))
            gen = preprocessor.generate_preprocess(
                self.input_data, sequence_length=14
            )
            self.assertTrue(mock_gen_pre_py.called)
            self.assertEqual(
                tuple(ops.shape(gen["predict_token_ids"])), (1, 15)
            )
            self.assertEqual(
                preprocessor.generate_postprocess(post_inputs),
                ["the python code"],
            )
            self.assertTrue(mock_gen_post_py.called)

    @pytest.mark.requires_tf
    def test_workflow_dispatch_tf(self):
        tf = tensor_utils.tf
        preprocessor = RWKV7CausalLMPreprocessor(**self.init_kwargs)
        preprocessor.build(None)
        with (
            mock.patch.object(
                preprocessor, "_call_tf", wraps=preprocessor._call_tf
            ) as mock_call_tf,
            mock.patch.object(
                preprocessor.tokenizer,
                "_tokenize_python",
                side_effect=AssertionError,
            ),
            mock.patch.object(
                preprocessor.packer,
                "_call_python",
                side_effect=AssertionError,
            ),
        ):
            ds = (
                tf.data.Dataset.from_tensor_slices(self.input_data)
                .batch(1)
                .map(preprocessor)
            )
            x, _, _ = next(iter(ds))
            self.assertTrue(mock_call_tf.called)
            self.assertAllEqual(
                x["token_ids"],
                [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 6, 1]],
            )
            uneven_ds = (
                tf.data.Dataset.from_tensor_slices(["the python code", "the"])
                .batch(2)
                .map(preprocessor)
            )
            uneven_x, uneven_y, _ = next(iter(uneven_ds))
            self.assertAllEqual(
                uneven_x["token_ids"],
                [
                    [0] * 12 + [3, 1, 6, 1],
                    [0] * 16,
                ],
            )
            self.assertAllEqual(
                uneven_y,
                [
                    [0] * 11 + [3, 1, 6, 1, 7],
                    [0] * 15 + [3],
                ],
            )

        tf_preprocessor = RWKV7CausalLMPreprocessor(
            **self.init_kwargs, _allow_python_workflow=False
        )
        with mock.patch.object(
            tf_preprocessor, "_call_tf", wraps=tf_preprocessor._call_tf
        ) as mock_eager_call_tf:
            tf_x, _, _ = tf_preprocessor(self.input_data)
            self.assertTrue(mock_eager_call_tf.called)
            self.assertAllEqual(tf_x["token_ids"], x["token_ids"])
        post_inputs = {
            "token_ids": np.array([[0, 0, 3, 1, 6, 1, 7]]),
            "padding_mask": np.array([[0, 0, 1, 1, 1, 1, 1]]),
        }
        with mock.patch.object(
            tf_preprocessor,
            "_generate_postprocess_python",
            side_effect=AssertionError,
        ):
            self.assertEqual(
                tf_preprocessor.generate_postprocess(post_inputs),
                ["the python code"],
            )
        with mock.patch.object(
            tf_preprocessor,
            "_generate_preprocess_tf",
            wraps=tf_preprocessor._generate_preprocess_tf,
        ) as mock_gen_pre_tf:
            gen = tf_preprocessor.generate_preprocess(
                self.input_data, sequence_length=14
            )
            self.assertTrue(mock_gen_pre_tf.called)
            self.assertAllEqual(
                gen["token_ids"],
                [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 6, 1]],
            )
            self.assertAllEqual(
                gen["predict_token_ids"],
                [[7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
            )
