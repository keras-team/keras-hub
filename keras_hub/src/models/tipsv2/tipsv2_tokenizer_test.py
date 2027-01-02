import os
from unittest import mock

import pytest

from keras_hub.src.models.tipsv2.tipsv2_tokenizer import TIPSv2Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.sentence_piece_tokenizer import (
    SentencePieceTokenizer,
)


class TIPSv2TokenizerTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            # Generated using create_siglip_test_proto.py
            "proto": os.path.join(
                self.get_test_data_dir(), "siglip_test_vocab.spm"
            )
        }
        self.input_data = ["the quick brown fox", "the earth is round"]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=TIPSv2Tokenizer,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=[[4, 9, 5, 7], [4, 6, 8, 10]],
        )

    def test_lowercase(self):
        # The direct call runs the Python path; the tf.data checks inside
        # run_preprocessing_layer_test run the TF path.
        self.run_preprocessing_layer_test(
            cls=TIPSv2Tokenizer,
            init_kwargs=self.init_kwargs,
            input_data=["The QUICK brown Fox", "THE earth IS Round"],
            expected_output=[[4, 9, 5, 7], [4, 6, 8, 10]],
            expected_detokenize_output=[
                "the quick brown fox",
                "the earth is round",
            ],
        )

    def test_lowercase_scalar(self):
        tokenizer = TIPSv2Tokenizer(**self.init_kwargs)
        self.assertAllEqual(tokenizer("The QUICK"), [4, 9])

    def test_lowercase_non_ascii(self):
        # The Python path must lowercase exactly like the reference
        # tokenizer's `str.lower()`, which differs from `str.casefold()`
        # and from per-character mappings on this input.
        tokenizer = TIPSv2Tokenizer(**self.init_kwargs)
        text = "ΟΔΟΣ İstanbul ẞ"
        with mock.patch.object(
            SentencePieceTokenizer, "_tokenize_spm", autospec=True
        ) as parent:
            tokenizer._tokenize_spm(text)
        self.assertEqual(parent.call_args.args[1], text.lower())

    def test_skip_lowercase(self):
        tokenizer = TIPSv2Tokenizer(**self.init_kwargs, lowercase=False)
        # "The" is not in the lowercase vocabulary.
        self.assertAllEqual(
            tokenizer("The quick"), [tokenizer.unknown_token_id, 9]
        )
        self.assertFalse(tokenizer.get_config()["lowercase"])

    def test_pad_token_registered(self):
        tokenizer = TIPSv2Tokenizer(**self.init_kwargs)
        self.assertEqual(tokenizer.pad_token, "<pad>")
        self.assertEqual(tokenizer.pad_token_id, 0)
        self.assertIn("<pad>", tokenizer.special_tokens)

    def test_errors_missing_special_tokens(self):
        # This vocabulary lacks both `<unk>` and `<pad>`; `Tokenizer` stores
        # special tokens in a set, so either may be reported first.
        with self.assertRaisesRegex(
            ValueError, r"Cannot find special token `'(<unk>|<pad>)'`"
        ):
            TIPSv2Tokenizer(
                # Generated using create_deberta_v3_test_proto.py
                proto=os.path.join(
                    self.get_test_data_dir(), "deberta_v3_test_vocab.spm"
                )
            )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_smallest_preset(self):
        self.skipTest("Presets are not uploaded yet.")
        self.run_preset_test(
            cls=TIPSv2Tokenizer,
            preset="tipsv2_b14",
            input_data=["a photo of a cat"],
        )
