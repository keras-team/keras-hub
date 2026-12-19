import pytest

from keras_hub.src.models.bart.bart_backbone import BartBackbone
from keras_hub.src.models.bart.bart_seq_2_seq_lm import BartSeq2SeqLM
from keras_hub.src.models.bart.bart_seq_2_seq_lm_preprocessor import (
    BartSeq2SeqLMPreprocessor,
)
from keras_hub.src.models.bart.bart_tokenizer import BartTokenizer
from keras_hub.src.tests.test_case import TestCase


class BartSeq2SeqLMTest(TestCase):
    def setUp(self):
        self.merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        self.merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        self.merges += ["Ġai r", "Ġa i", "pla ne"]
        self.vocab = []
        for merge in self.merges:
            a, b = merge.split(" ")
            self.vocab.extend([a, b, a + b])
        self.vocab += ["<s>", "<pad>", "</s>", "<mask>"]
        self.vocab = sorted(set(self.vocab))  # Remove duplicates
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        self.preprocessor = BartSeq2SeqLMPreprocessor(
            BartTokenizer(vocabulary=self.vocab, merges=self.merges),
            encoder_sequence_length=12,
            decoder_sequence_length=10,
        )
        self.vocabulary_size = self.preprocessor.tokenizer.vocabulary_size()
        self.backbone = BartBackbone(
            vocabulary_size=self.vocabulary_size,
            num_layers=2,
            num_heads=2,
            hidden_dim=4,
            intermediate_dim=8,
            max_sequence_length=12,
        )
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }
        self.train_data = (
            {
                "encoder_text": [
                    " airplane at airport",
                    " airplane at airport",
                ],
                "decoder_text": [" airplane airport", " airplane airport"],
            },
        )
        self.input_data = self.preprocessor(*self.train_data)[0]

    def test_causal_lm_basics(self):
        self.run_task_test(
            cls=BartSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            train_data=self.train_data,
            expected_output_shape=(2, 10, self.vocabulary_size),
        )

    def test_generate(self):
        inputs = {
            "encoder_text": " airplane at airport",
            "decoder_text": " airplane at",
        }
        self.run_generate_test(
            cls=BartSeq2SeqLM, init_kwargs=self.init_kwargs, prompt=inputs
        )

        seq_2_seq_lm = BartSeq2SeqLM(**self.init_kwargs)
        self.assert_generate_does_not_mutate_inputs(seq_2_seq_lm, inputs)
        self.assertIsInstance(
            seq_2_seq_lm.generate(" airplane at airport"), str
        )

    def test_early_stopping(self):
        self.run_early_stopping_test(
            cls=BartSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            prompt={
                "encoder_text": [" airplane at airport"] * 2,
                "decoder_text": [" airplane at", " airplane"],
            },
        )

    def test_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=BartSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            prompt=" airplane at airport",
        )

    def test_beam_search(self):
        seq_2_seq_lm = BartSeq2SeqLM(
            backbone=self.backbone,
            preprocessor=self.preprocessor,
        )
        seq_2_seq_lm.compile(sampler="beam")
        seq_2_seq_lm.generate(" airplane at airport")

    @pytest.mark.requires_tf
    def test_generate_python_and_tf_paths_match(self):
        unbatched = {
            "encoder_text": " airplane at airport",
            "decoder_text": " air",
        }
        batched = {
            "encoder_text": [" airplane at airport", " airport"],
            "decoder_text": [" air", " at"],
        }
        unbatched_outputs = []
        batched_outputs = []
        for allow_python in (True, False):
            pre = BartSeq2SeqLMPreprocessor(
                BartTokenizer(vocabulary=self.vocab, merges=self.merges),
                encoder_sequence_length=12,
                decoder_sequence_length=10,
                _allow_python_workflow=allow_python,
            )
            lm = BartSeq2SeqLM(backbone=self.backbone, preprocessor=pre)
            lm.compile(sampler="greedy")
            out_unbatched = self.assert_generate_does_not_mutate_inputs(
                lm, unbatched, max_length=10
            )
            self.assertIsInstance(out_unbatched, str)
            unbatched_outputs.append(out_unbatched)

            out_batched = self.assert_generate_does_not_mutate_inputs(
                lm, batched, max_length=10
            )
            self.assertIsInstance(out_batched, list)
            self.assertEqual(len(out_batched), 2)
            batched_outputs.append(out_batched)

        self.assertEqual(unbatched_outputs[0], unbatched_outputs[1])
        self.assertEqual(batched_outputs[0], batched_outputs[1])

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=BartSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def test_litert_export(self):
        self.run_litert_export_test(
            cls=BartSeq2SeqLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in BartSeq2SeqLM.presets:
            self.run_preset_test(
                cls=BartSeq2SeqLM,
                preset=preset,
                input_data=self.input_data,
            )
