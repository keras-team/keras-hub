import os

import pytest

from keras_hub.src.models.deberta_v3.deberta_v3_tokenizer import (
    DebertaV3Tokenizer,
)
from keras_hub.src.tests.test_case import TestCase


class DebertaV3TokenizerTest(TestCase):
    def setUp(self):
        # Generated using create_deberta_v3_test_proto.py
        proto = os.path.join(
            self.get_test_data_dir(), "deberta_v3_test_vocab.spm"
        )
        self.tokenizer = DebertaV3Tokenizer(proto=proto)
        self.init_kwargs = {"proto": proto}
        self.input_data = ["the quick brown fox", "the earth is round"]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=DebertaV3Tokenizer,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=[[5, 10, 6, 8], [5, 7, 9, 11]],
        )

    def test_errors_missing_special_tokens(self):
        with self.assertRaises(ValueError):
            DebertaV3Tokenizer(
                # Generated using create_no_special_token_proto.py
                proto=os.path.join(
                    self.get_test_data_dir(), "no_special_token_vocab.spm"
                )
            )

    def test_mask_token_handling(self):
        tokenizer = DebertaV3Tokenizer(**self.init_kwargs)
        self.assertEqual(tokenizer.get_vocabulary()[4], "[MASK]")
        self.assertEqual(tokenizer.id_to_token(4), "[MASK]")
        self.assertEqual(tokenizer.token_to_id("[MASK]"), 4)
        input_data = [[5, 10, 6, 8, self.tokenizer.mask_token_id]]
        output = tokenizer.detokenize(input_data)
        self.assertEqual(output, ["the quick brown fox[MASK]"])

    def test_detokenize_special_tokens(self):
        tokenizer = DebertaV3Tokenizer(**self.init_kwargs)
        input_data = [
            [
                tokenizer.cls_token_id,
                *[5, 10, 6, 8],
                tokenizer.sep_token_id,
                tokenizer.pad_token_id,
            ]
        ]
        output = tokenizer.detokenize(input_data)
        self.assertAllEqual(output, ["[CLS] the quick brown fox[SEP][PAD]"])

    def test_detokenize_mask_token_not_in_proto(self):
        # Rename the `"[MASK]"` piece, so that the mask token is appended to
        # the end of the vocabulary, as with the DeBERTaV3 presets.
        from sentencepiece import sentencepiece_model_pb2

        model_proto = sentencepiece_model_pb2.ModelProto()
        with open(self.init_kwargs["proto"], "rb") as f:
            model_proto.ParseFromString(f.read())
        model_proto.pieces[4].piece = "[UNUSED]"
        tokenizer = DebertaV3Tokenizer(
            **{**self.init_kwargs, "proto": model_proto.SerializeToString()}
        )
        self.assertEqual(tokenizer.mask_token_id, 12)
        output = tokenizer.detokenize([[5, tokenizer.mask_token_id, 6, 8]])
        self.assertAllEqual(output, ["the[MASK] brown fox"])

    @pytest.mark.extra_large
    def test_smallest_preset(self):
        self.run_preset_test(
            cls=DebertaV3Tokenizer,
            preset="deberta_v3_extra_small_en",
            input_data=["The quick brown fox."],
            expected_output=[[279, 1538, 3258, 16123, 260]],
        )

    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in DebertaV3Tokenizer.presets:
            self.run_preset_test(
                cls=DebertaV3Tokenizer,
                preset=preset,
                input_data=self.input_data,
            )


@pytest.mark.requires_tf
class DebertaV3TokenizerTFTest(DebertaV3TokenizerTest):
    """Set `_allow_python_workflow=False` to test TF execution."""

    def setUp(self):
        super().setUp()
        proto = os.path.join(
            self.get_test_data_dir(), "deberta_v3_test_vocab.spm"
        )
        self.init_kwargs = {"proto": proto, "_allow_python_workflow": False}
        self.tokenizer = DebertaV3Tokenizer(**self.init_kwargs)
