import os

import pytest

from keras_hub.src.models.t5gemma.t5gemma_backbone import T5GemmaBackbone
from keras_hub.src.models.t5gemma.t5gemma_seq_2_seq_lm import T5GemmaSeq2SeqLM
from keras_hub.src.models.t5gemma.t5gemma_seq_2_seq_lm_preprocessor import (
    T5GemmaSeq2SeqLMPreprocessor,
)
from keras_hub.src.models.t5gemma.t5gemma_tokenizer import T5GemmaTokenizer
from keras_hub.src.tests.test_case import TestCase


class T5GemmaSeq2SeqLMTest(TestCase):
    def setUp(self):
        self.tokenizer = T5GemmaTokenizer(
            proto=os.path.join(
                self.get_test_data_dir(), "gemma_test_vocab.spm"
            ),
        )
        self.preprocessor = T5GemmaSeq2SeqLMPreprocessor(
            tokenizer=self.tokenizer,
            encoder_sequence_length=8,
            decoder_sequence_length=10,
        )
        self.backbone = T5GemmaBackbone(
            vocabulary_size=self.preprocessor.tokenizer.vocabulary_size(),
            encoder_hidden_dim=16,
            encoder_intermediate_dim=32,
            encoder_num_layers=2,
            encoder_num_attention_heads=2,
            encoder_num_key_value_heads=1,
            encoder_head_dim=8,
            encoder_layer_types=["sliding_attention", "full_attention"],
            decoder_hidden_dim=16,
            decoder_intermediate_dim=32,
            decoder_num_layers=2,
            decoder_num_attention_heads=2,
            decoder_num_key_value_heads=1,
            decoder_head_dim=8,
            decoder_layer_types=["sliding_attention", "full_attention"],
            dropout_rate=0.0,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            query_pre_attn_scalar=1.0,
            attention_bias=False,
            hidden_activation="gelu_approximate",
            initializer_range=0.02,
            attention_dropout=0.0,
            sliding_window=4,
            final_logit_softcapping=30.0,
        )
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }
        self.train_data = (
            {
                "encoder_text": ["the quick brown fox", "the earth is round"],
                "decoder_text": ["the quick brown fox", "the earth is round"],
            },
        )
        self.input_data = self.preprocessor(*self.train_data)[0]

    def test_causal_lm_basics(self):
        self.run_task_test(
            cls=T5GemmaSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            train_data=self.train_data,
            expected_output_shape=(
                2,
                10,
                self.preprocessor.tokenizer.vocabulary_size(),
            ),
        )

    def test_generate(self):
        self.run_generate_test(
            cls=T5GemmaSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            prompt={
                "encoder_text": "the quick brown fox",
                "decoder_text": "the quick",
            },
        )

    def test_early_stopping(self):
        self.run_early_stopping_test(
            cls=T5GemmaSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            prompt={
                "encoder_text": ["the quick brown fox", "the earth is round"],
                "decoder_text": ["the quick", "the earth"],
            },
        )

    def test_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=T5GemmaSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            prompt="the quick brown fox",
        )

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=T5GemmaSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def test_litert_export(self):
        self.run_litert_export_test(
            cls=T5GemmaSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in T5GemmaSeq2SeqLM.presets:
            self.run_preset_test(
                cls=T5GemmaSeq2SeqLM,
                preset=preset,
                input_data=self.input_data,
            )
