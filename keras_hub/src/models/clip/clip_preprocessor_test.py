import numpy as np
import pytest

from keras_hub.src.models.clip.clip_image_converter import CLIPImageConverter
from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_empty_integer_prompts,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_enabled_tuple_and_installed_tensors,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_tf_workflow_routing,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    capture_tokenizer_prompts,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class CLIPPreprocessorTest(TestCase):
    def setUp(self):
        merges = ["a i", "p l", "n e</w>", "p o", "r t</w>", "ai r", "pl a"]
        merges += ["po rt</w>", "pla ne</w>"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["<|endoftext|>", "<|startoftext|>"]
        vocab = sorted(set(vocab))  # Remove duplicates
        vocab = dict([(token, i) for i, token in enumerate(vocab)])
        self.tokenizer = CLIPTokenizer(vocabulary=vocab, merges=merges)
        self.image_converter = CLIPImageConverter(
            (224, 224),
            [2.0 / 255.0] * 3,
            [-1.0] * 3,
            interpolation="bicubic",
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.input_data = {
            "prompts": [" airplane airport"],
            "images": [np.zeros([512, 512, 3])],
        }

    def test_preprocessor_basics(self):
        self.run_preprocessing_layer_test(
            cls=CLIPPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output={
                "token_ids": [[1, 4, 14, 4, 16, 0, 0, 0]],
                "padding_mask": [[1, 1, 1, 1, 1, 1, 0, 0]],
                "images": np.ones([1, 224, 224, 3]) * -1.0,
            },
        )

    def test_without_images(self):
        input_data = {
            "prompts": [" airplane airport"] * 4,
            "images": None,
        }
        preprocessor = CLIPPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            sequence_length=8,
            add_start_token=False,
            add_end_token=False,
        )
        x = preprocessor(input_data)
        self.assertIsNone(x["images"])

    def test_no_start_end_token(self):
        input_data = {
            "prompts": [" airplane airport"] * 4,
            "images": [np.zeros([512, 512, 3])],
        }
        preprocessor = CLIPPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=self.image_converter,
            sequence_length=8,
            add_start_token=False,
            add_end_token=False,
        )
        x = preprocessor(input_data)
        self.assertAllEqual(x["token_ids"], [[4, 14, 4, 16, 0, 0, 0, 0]] * 4)
        self.assertAllEqual(x["padding_mask"], [[1, 1, 1, 1, 0, 0, 0, 0]] * 4)

    def test_sequence_length_override(self):
        input_data = {
            "prompts": " airplane airport",
            "images": [np.zeros([512, 512, 3])],
        }
        preprocessor = CLIPPreprocessor(**self.init_kwargs)
        x = preprocessor(input_data, sequence_length=5)
        self.assertAllEqual(x["token_ids"], [1, 4, 14, 4, 0])

    def test_to_lower_and_routing(self):
        preprocessor = CLIPPreprocessor(**self.init_kwargs, to_lower=True)
        real = preprocessor(
            {
                "prompts": [" AIRPLANE AIRPORT"],
                "images": self.input_data["images"],
            }
        )
        self.assertAllEqual(real["token_ids"], [[1, 4, 14, 4, 16, 0, 0, 0]])
        self.assertAllEqual(real["padding_mask"], [[1, 1, 1, 1, 1, 1, 0, 0]])

        calls = [
            {"prompts": p, "images": None}
            for p in [
                "AIRPLANE",
                "CAFÉ",
                "ÜBER",
                "İSTANBUL",
                "ΣΕΛΑ",
                "ПРИВЕТ",
                "ẞ",
                "ABC\x00DEF",
                b"HELLO",
                np.str_("HELLO"),
                [["A", "B"], ["C"]],
            ]
        ]
        seen, _ = capture_tokenizer_prompts(self, preprocessor, calls)
        self.assertEqual(
            seen,
            [
                "airplane",
                "cafÉ",
                "Über",
                "İstanbul",
                "ΣΕΛΑ",
                "ПРИВЕТ",
                "ẞ",
                "abc\x00def",
                "hello",
                "hello",
                [["a", "b"], ["c"]],
            ],
        )

        no_lower = CLIPPreprocessor(**self.init_kwargs, to_lower=False)
        seen, (_, y_out, sw_out) = capture_tokenizer_prompts(
            self,
            no_lower,
            [{"prompts": ["AIRPLANE"], "images": None}],
            y=[1],
            sample_weight=[2.0],
        )
        self.assertEqual(seen, [["AIRPLANE"]])
        self.assertAllEqual(y_out, [1])
        self.assertAllEqual(sw_out, [2.0])
        if tf is not None:
            if not no_lower.tokenizer._use_tf_workflow():
                with self.assertRaises(ValueError):
                    no_lower({"prompts": ("a", "b"), "images": None})
                assert_empty_integer_prompts(
                    self, preprocessor, [1, 0, 0, 0, 0, 0, 0, 0]
                )
            else:
                for flag in (True, False):
                    forced = CLIPPreprocessor(**self.init_kwargs, to_lower=flag)
                    empty_in = {
                        "prompts": np.array([], dtype=np.str_),
                        "images": None,
                    }
                    empty_out = forced(empty_in, sequence_length=5)
                    self.assertAllEqual(
                        empty_out["token_ids"],
                        forced._call_tf(empty_in, sequence_length=5)[
                            "token_ids"
                        ],
                    )
                    self.assertAllEqual(
                        empty_out["padding_mask"],
                        forced._call_tf(empty_in, sequence_length=5)[
                            "padding_mask"
                        ],
                    )
                    bad_out = forced({"prompts": b"A\xffB", "images": None})
                    self.assertAllEqual(
                        bad_out["token_ids"], [1, -1, -1, -1, 0, 0, 0, 0]
                    )
            self.assertAllEqual(
                preprocessor(
                    {
                        "prompts": (
                            tf.constant(" airplane"),
                            tf.constant(" airport"),
                        ),
                        "images": None,
                    }
                )["token_ids"],
                [[1, 4, 14, 0, 0, 0, 0, 0], [1, 4, 16, 0, 0, 0, 0, 0]],
            )
            self.assertAllEqual(
                no_lower({"prompts": b" airplane", "images": None})[
                    "token_ids"
                ],
                [1, 4, 14, 0, 0, 0, 0, 0],
            )
            self.assertAllEqual(
                no_lower(
                    {"prompts": [b" airplane", b" airport"], "images": None}
                )["token_ids"],
                [[1, 4, 14, 0, 0, 0, 0, 0], [1, 4, 16, 0, 0, 0, 0, 0]],
            )
            self.assertAllEqual(
                no_lower(
                    {"prompts": [" airplane", b" airport"], "images": None}
                )["token_ids"],
                [[1, 4, 14, 0, 0, 0, 0, 0], [1, 4, 16, 0, 0, 0, 0, 0]],
            )

        self.assertAllEqual(
            preprocessor(
                {
                    "prompts": [
                        np.array(" airplane"),
                        np.array(" airport"),
                    ],
                    "images": None,
                }
            )["token_ids"],
            [[1, 4, 14, 0, 0, 0, 0, 0], [1, 4, 16, 0, 0, 0, 0, 0]],
        )
        assert_enabled_tuple_and_installed_tensors(
            self,
            CLIPPreprocessor,
            self.init_kwargs,
            [" AIRPLANE", " AIRPORT"],
            np.arange(2 * 32 * 32 * 3, dtype="float32").reshape(2, 32, 32, 3),
        )
        assert_tf_workflow_routing(
            self, CLIPPreprocessor, self.init_kwargs, self.input_data
        )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        self.skipTest("TODO")
        for preset in CLIPPreprocessor.presets:
            self.run_preset_test(
                cls=CLIPPreprocessor,
                preset=preset,
                input_data=self.input_data,
            )


@pytest.mark.requires_tf
class CLIPPreprocessorDisallowPythonWorkflowTest(CLIPPreprocessorTest):
    def setUp(self):
        merges = ["a i", "p l", "n e</w>", "p o", "r t</w>", "ai r", "pl a"]
        merges += ["po rt</w>", "pla ne</w>"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["<|endoftext|>", "<|startoftext|>"]
        vocab = sorted(set(vocab))  # Remove duplicates
        vocab = dict([(token, i) for i, token in enumerate(vocab)])
        self.tokenizer = CLIPTokenizer(
            vocabulary=vocab, merges=merges, _allow_python_workflow=False
        )
        self.image_converter = CLIPImageConverter(
            (224, 224),
            [2.0 / 255.0] * 3,
            [-1.0] * 3,
            interpolation="bicubic",
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.input_data = {
            "prompts": [" airplane airport"],
            "images": [np.zeros([512, 512, 3])],
        }
