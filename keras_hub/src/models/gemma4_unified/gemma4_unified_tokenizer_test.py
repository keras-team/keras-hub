import os

import pytest

from keras_hub.src.models.gemma4_unified.gemma4_unified_tokenizer import (
    Gemma4UnifiedTokenizer,
)
from keras_hub.src.tests.test_case import TestCase


class Gemma4UnifiedTokenizerTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "proto": os.path.join(
                self.get_test_data_dir(), "gemma4_test_vocab.spm"
            )
        }
        self.input_data = ["the quick brown fox", "the earth is round"]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=Gemma4UnifiedTokenizer,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=[[9, 14, 10, 12], [9, 11, 13, 15]],
        )

    def test_errors_missing_special_tokens(self):
        with self.assertRaises(ValueError):
            Gemma4UnifiedTokenizer(
                proto=os.path.join(
                    self.get_test_data_dir(), "no_special_token_vocab.spm"
                )
            )

    def test_audio_tokens_enabled_by_default(self):
        tokenizer = Gemma4UnifiedTokenizer(**self.init_kwargs)
        self.assertTrue(tokenizer.has_audio_tokens)
        self.assertGreaterEqual(tokenizer.audio_placeholder_id, 0)

    def test_control_tokens_registered_when_present(self):
        import io

        import sentencepiece as spm

        from keras_hub.src.models.gemma4_unified.gemma4_unified_tokenizer import (  # noqa: E501
            _CONTROL_TOKENS,
        )

        specials = [
            "<|image>",
            "<|image|>",
            "<image|>",
            "<|audio>",
            "<|audio|>",
            "<audio|>",
            "<|video|>",
        ] + [tok for tok, _ in _CONTROL_TOKENS]
        model_buf = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(["the quick brown fox", "hello world"]),
            model_writer=model_buf,
            vocab_size=64,
            hard_vocab_limit=False,
            model_type="word",
            pad_id=0,
            bos_id=1,
            eos_id=2,
            unk_id=3,
            pad_piece="<pad>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            unk_piece="<unk>",
            user_defined_symbols=specials,
        )
        tokenizer = Gemma4UnifiedTokenizer(proto=model_buf.getvalue())
        special_ids = set(tokenizer.special_token_ids)
        for tok, attr_name in _CONTROL_TOKENS:
            self.assertEqual(getattr(tokenizer, attr_name), tok)
            self.assertIn(tokenizer.token_to_id(tok), special_ids)

    @pytest.mark.large
    def test_local_preset(self):
        from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (  # noqa: E501
            Gemma4UnifiedBackbone,
        )

        preset_dir = os.path.join(self.get_temp_dir(), "local_tok_preset")
        tok = Gemma4UnifiedTokenizer(**self.init_kwargs)
        bb = Gemma4UnifiedBackbone(
            vocabulary_size=tok.vocabulary_size(),
            image_size=None,
            num_layers=2,
            num_query_heads=2,
            num_key_value_heads=1,
            hidden_dim=8,
            intermediate_dim=16,
            head_dim=4,
        )
        bb.save_to_preset(preset_dir)
        tok.save_to_preset(preset_dir)
        self.run_preset_test(
            cls=Gemma4UnifiedTokenizer,
            preset=preset_dir,
            input_data=self.input_data,
        )
