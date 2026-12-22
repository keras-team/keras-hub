from unittest import mock

import numpy as np
import pytest

from keras_hub.src.models.clip.clip_image_converter import CLIPImageConverter
from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.tests import image_text_preprocessor_test_utils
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

    def test_prompt_normalization(self):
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
            {"prompts": np.array(["AIRPLANE", "CAFÉ"]), "images": None},
            {"prompts": [["A", "B"], ["C"]], "images": None},
        ]
        seen, _ = image_text_preprocessor_test_utils.capture_tokenizer_prompts(
            preprocessor, calls
        )
        self.assertEqual(seen, [["airplane", "cafÉ"], [["a", "b"], ["c"]]])

        no_lower = CLIPPreprocessor(**self.init_kwargs, to_lower=False)
        seen, (_, y_out, sw_out) = (
            image_text_preprocessor_test_utils.capture_tokenizer_prompts(
                no_lower,
                [{"prompts": ["AIRPLANE"], "images": None}],
                y=[1],
                sample_weight=[2.0],
            )
        )
        self.assertEqual(seen, [["AIRPLANE"]])
        self.assertAllEqual(y_out, [1])
        self.assertAllEqual(sw_out, [2.0])
        ids = [[1, 4, 14, 0, 0, 0, 0, 0], [1, 4, 16, 0, 0, 0, 0, 0]]
        self.assertAllEqual(
            no_lower({"prompts": b" airplane", "images": None})["token_ids"],
            ids[0],
        )
        self.assertAllEqual(
            no_lower({"prompts": [" airplane", b" airport"], "images": None})[
                "token_ids"
            ],
            ids,
        )
        image_text_preprocessor_test_utils.assert_prompt_and_numeric_inputs(
            self,
            CLIPPreprocessor,
            self.init_kwargs,
            [" AIRPLANE", " AIRPORT"],
            disabled=no_lower,
        )

    def test_tokenizer_routing(self):
        for lower in (True, False):
            layer = CLIPPreprocessor(**self.init_kwargs, to_lower=lower)
            with self.assertRaises(ValueError):
                layer({"prompts": [[" airplane", " airport"]], "images": None})
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected(
                self, layer
            )
            image_text_preprocessor_test_utils.assert_invalid_bytes(self, layer)
        image_text_preprocessor_test_utils.assert_none_images_converter_call(
            self, CLIPPreprocessor, self.init_kwargs, " airplane"
        )

    @pytest.mark.requires_tf
    def test_tf_workflow_routing(self):
        pair_tensor = tf.constant([[" airplane", " airport"]])
        for lower in (True, False):
            layer = CLIPPreprocessor(**self.init_kwargs, to_lower=lower)
            with self.assertRaises(ValueError):
                layer({"prompts": pair_tensor, "images": None})
        image_text_preprocessor_test_utils.assert_tf_inputs_and_routing(
            self,
            CLIPPreprocessor,
            self.init_kwargs,
            [" airplane", " airport"],
            disable_norm_kwargs={"to_lower": False},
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
    def test_tokenizer_routing(self):
        layer = CLIPPreprocessor(**self.init_kwargs)
        with mock.patch.object(
            self.tokenizer, "_tokenize_tf", wraps=self.tokenizer._tokenize_tf
        ) as tokenize_tf:
            self.assertAllEqual(
                layer(
                    {
                        "prompts": [np.array("AIRPLANE"), "AIRPORT"],
                        "images": None,
                    }
                )["token_ids"],
                [[1, 4, 14, 0, 0, 0, 0, 0], [1, 4, 16, 0, 0, 0, 0, 0]],
            )
            tokenize_tf.assert_called_once()
        for flag in (True, False):
            forced = CLIPPreprocessor(**self.init_kwargs, to_lower=flag)
            with self.assertRaises(ValueError):
                forced({"prompts": [["air", "plane"]], "images": None})
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected(
                self, forced
            )
            image_text_preprocessor_test_utils.assert_empty_prompts_rejected_tf(
                self, forced
            )
            image_text_preprocessor_test_utils.assert_invalid_bytes(
                self, forced
            )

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
