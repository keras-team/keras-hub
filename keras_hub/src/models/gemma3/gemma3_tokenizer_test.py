import os

import pytest
from absl.testing import parameterized

from keras_hub.src.models.gemma3.gemma3_tokenizer import Gemma3Tokenizer
from keras_hub.src.tests.test_case import TestCase


class Gemma3TokenizerTest(TestCase, parameterized.TestCase):
    def setUp(self):
        self.init_kwargs = {
            # Generated using create_gemma3_test_proto.py
            # TODO: Uploaded the actual Gemma3 spm file, which is the wrong
            # thing to do. Need to figure out how to add `<start_of_image>`,
            # etc., tokens to the tokeniser during SPM training.
            "proto": os.path.join(
                self.get_test_data_dir(), "gemma3_test_vocab.spm"
            )
        }
        # TODO: Figure out why <start_of_image>, etc. tokens are not getting
        # detokenized properly. I guess special tokens are not meant to be
        # decoded.
        self.input_data = ["the quick brown fox", "the earth is round"]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=Gemma3Tokenizer,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=[[9, 14, 10, 12], [9, 11, 13, 15]],
        )

    def test_errors_missing_special_tokens(self):
        with self.assertRaises(ValueError):
            Gemma3Tokenizer(
                # Generated using create_no_special_token_proto.py
                proto=os.path.join(
                    self.get_test_data_dir(), "no_special_token_vocab.spm"
                )
            )

    def test_text_only_tokenizer(self):
        tokenizer = Gemma3Tokenizer(**self.init_kwargs, has_vision_tokens=False)
        self.assertFalse(tokenizer.has_vision_tokens)
        self.assertEqual(tokenizer.start_of_image_token_id, -1)
        self.assertEqual(tokenizer.end_of_image_token_id, -1)

    @parameterized.named_parameters(
        ("vision", True),
        ("text_only", False),
    )
    def test_legacy_is_vision_model_config(self, is_vision_model):
        # Some saved presets (e.g. MedGemma) use a non-standard
        # `is_vision_model` key instead of `has_vision_tokens`.
        config = Gemma3Tokenizer(**self.init_kwargs).get_config()
        del config["has_vision_tokens"]
        config["is_vision_model"] = is_vision_model

        tokenizer = Gemma3Tokenizer.from_config(config)
        self.assertEqual(tokenizer.has_vision_tokens, is_vision_model)
        self.assertEqual(
            tokenizer.start_of_image_token_id != -1, is_vision_model
        )
        # Re-serializing only writes the current argument name.
        new_config = tokenizer.get_config()
        self.assertEqual(new_config["has_vision_tokens"], is_vision_model)
        self.assertNotIn("is_vision_model", new_config)

    @parameterized.named_parameters(
        ("override_false", False, True),
        ("override_true", True, False),
        ("matching", True, True),
    )
    def test_has_vision_tokens_takes_precedence(
        self, has_vision_tokens, is_vision_model
    ):
        tokenizer = Gemma3Tokenizer(
            **self.init_kwargs,
            has_vision_tokens=has_vision_tokens,
            is_vision_model=is_vision_model,
        )
        self.assertIs(tokenizer.has_vision_tokens, has_vision_tokens)
        self.assertIs(
            tokenizer.get_config()["has_vision_tokens"], has_vision_tokens
        )

    def test_has_vision_tokens_is_bool(self):
        # The default and a null `is_vision_model` both fall back to `True`.
        self.assertIs(
            Gemma3Tokenizer(**self.init_kwargs).has_vision_tokens, True
        )
        tokenizer = Gemma3Tokenizer(**self.init_kwargs, is_vision_model=None)
        self.assertIs(tokenizer.has_vision_tokens, True)
        # Non-bool values are normalized before being serialized.
        tokenizer = Gemma3Tokenizer(**self.init_kwargs, is_vision_model=0)
        self.assertIs(tokenizer.get_config()["has_vision_tokens"], False)

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_smallest_preset(self):
        self.run_preset_test(
            cls=Gemma3Tokenizer,
            preset="gemma3_instruct_1b",
            input_data=["The quick brown fox"],
            expected_output=[[818, 3823, 8864, 37423]],
        )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in Gemma3Tokenizer.presets:
            self.run_preset_test(
                cls=Gemma3Tokenizer,
                preset=preset,
                input_data=self.input_data,
            )
