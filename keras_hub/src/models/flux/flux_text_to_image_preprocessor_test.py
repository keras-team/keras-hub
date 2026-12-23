import os

import pytest

from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.models.flux.flux_text_to_image_preprocessor import (
    FluxTextToImagePreprocessor,
)
from keras_hub.src.models.t5.t5_preprocessor import T5Preprocessor
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.tests.test_case import TestCase


class FluxTextToImagePreprocessorTest(TestCase):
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
        clip_l_tokenizer = CLIPTokenizer(
            vocabulary=vocab, merges=merges, pad_with_end_token=True
        )
        clip_l_preprocessor = CLIPPreprocessor(
            clip_l_tokenizer, sequence_length=8
        )
        t5_tokenizer = T5Tokenizer(
            proto=os.path.join(self.get_test_data_dir(), "t5_test_vocab.spm")
        )
        t5_preprocessor = T5Preprocessor(t5_tokenizer, sequence_length=6)
        self.init_kwargs = {
            "clip_l_preprocessor": clip_l_preprocessor,
            "t5_preprocessor": t5_preprocessor,
        }
        self.input_data = ["airplane"]

    @pytest.mark.requires_tf
    def test_generate_preprocess(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(self.input_data)
        self.assertEqual(set(x), {"clip_l", "t5"})
        # Start token, "airplane", end token, padded with the end token.
        self.assertAllEqual(x["clip_l"][0], [1, 4, 14, 0, 0, 0, 0, 0])
        self.assertEqual(tuple(x["t5"].shape), (1, 6))
        # Calling the layer preprocesses for generation.
        self.assertAllEqual(
            preprocessor(self.input_data)["clip_l"], x["clip_l"]
        )

    @pytest.mark.requires_tf
    def test_t5_tokens(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(["the quick brown fox"])
        # The T5 tokens, then the end token (`</s>`, id 1), then padding
        # (`<pad>`, id 0).
        self.assertAllEqual(x["t5"][0], [4, 9, 5, 7, 1, 0])

    @pytest.mark.requires_tf
    def test_sequence_length(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        self.assertEqual(preprocessor.sequence_length, 6)
        preprocessor.sequence_length = 10
        x = preprocessor.generate_preprocess(self.input_data)
        self.assertEqual(tuple(x["t5"].shape), (1, 10))
        # The CLIP sequence length is fixed.
        self.assertEqual(tuple(x["clip_l"].shape), (1, 8))

    def test_serialization(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        self.run_serialization_test(preprocessor)
