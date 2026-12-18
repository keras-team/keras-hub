from keras_hub.src.models.qwen3_omni.qwen3_omni_tokenizer import (
    Qwen3OmniTokenizer,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import strip_to_ragged_python


class Qwen3OmniTokenizerTest(TestCase):
    def setUp(self):
        self.merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        self.merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        self.merges += ["Ġai r", "Ġa i", "pla ne"]
        self.vocab = []
        for merge in self.merges:
            a, b = merge.split(" ")
            self.vocab.extend([a, b, a + b])
        self.vocab = sorted(set(self.vocab))
        self.vocab += [
            "!",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            "<think>",
            "<|box_start|>",
            "<tts_pad>",
        ]
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        self.init_kwargs = {"vocabulary": self.vocab, "merges": self.merges}
        self.input_data = [
            "<|im_start|>airplane at airport<|im_end|>",
            " airplane airport",
        ]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=Qwen3OmniTokenizer,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=[[31, 2, 14, 24, 23, 16, 32], [23, 14, 23, 16]],
        )

    def test_special_token_ids(self):
        tokenizer = Qwen3OmniTokenizer(**self.init_kwargs)
        for name, token in [
            ("end_token", "<|im_end|>"),
            ("pad_token", "<|endoftext|>"),
            ("end_token2", "<|endoftext|>"),
            ("im_start_token", "<|im_start|>"),
            ("vision_start_token", "<|vision_start|>"),
            ("vision_end_token", "<|vision_end|>"),
            ("image_token", "<|image_pad|>"),
            ("video_token", "<|video_pad|>"),
            ("audio_start_token", "<|audio_start|>"),
            ("audio_end_token", "<|audio_end|>"),
            ("audio_token", "<|audio_pad|>"),
        ]:
            self.assertEqual(getattr(tokenizer, name), token)
            self.assertEqual(
                getattr(tokenizer, f"{name}_id"), self.vocab[token]
            )

    def test_extra_special_tokens_are_stripped(self):
        tokenizer = Qwen3OmniTokenizer(**self.init_kwargs)
        # `<|box_start|>` is in the vocabulary, `<|box_end|>` is not.
        self.assertIn(self.vocab["<|box_start|>"], tokenizer.special_token_ids)
        self.assertIn(self.vocab["<tts_pad>"], tokenizer.special_token_ids)
        self.assertNotIn(self.vocab["<think>"], tokenizer.special_token_ids)
        # Generation strips `special_token_ids` before detokenizing: the
        # extra special tokens go, `<think>` stays.
        token_ids = [
            self.vocab["plane"],
            self.vocab["<|box_start|>"],
            self.vocab["<tts_pad>"],
            self.vocab["<think>"],
            self.vocab["<|im_end|>"],
        ]
        stripped = strip_to_ragged_python(
            token_ids, [True] * len(token_ids), tokenizer.special_token_ids
        )
        self.assertEqual(tokenizer.detokenize(stripped), "plane<think>")

    def test_detokenize_ragged_batch_strips_special_tokens(self):
        tokenizer = Qwen3OmniTokenizer(**self.init_kwargs)
        # The generation postprocess strips padding and special tokens,
        # then detokenizes the ragged batch that remains.
        token_ids = [
            [
                self.vocab["plane"],
                self.vocab["<|box_start|>"],
                self.vocab["<think>"],
                self.vocab["<|endoftext|>"],
            ],
            [
                self.vocab["Ġair"],
                self.vocab["plane"],
                self.vocab["<|im_end|>"],
                self.vocab["<|endoftext|>"],
            ],
        ]
        padding_mask = [
            [True, True, True, False],
            [True, True, True, False],
        ]
        stripped = strip_to_ragged_python(
            token_ids, padding_mask, tokenizer.special_token_ids
        )
        self.assertEqual(
            tokenizer.detokenize(stripped), ["plane<think>", " airplane"]
        )

    def test_no_start_token(self):
        tokenizer = Qwen3OmniTokenizer(**self.init_kwargs)
        self.assertIsNone(tokenizer.start_token)
        self.assertIsNone(tokenizer.start_token_id)
        # Nothing is prepended.
        self.assertAllEqual(
            tokenizer(" airplane"), [self.vocab["Ġair"], self.vocab["plane"]]
        )

    def test_errors_missing_special_tokens(self):
        with self.assertRaises(ValueError):
            Qwen3OmniTokenizer(vocabulary=["a"], merges=["Ġ a"])

    def test_placeholder_tokens_are_atomic(self):
        # Vision / audio placeholders must survive tokenization intact:
        # registered before the BPE cache is built, they are unsplittable.
        tokenizer = Qwen3OmniTokenizer(**self.init_kwargs)
        for token in [
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
        ]:
            ids = tokenizer.tokenize(token)
            self.assertEqual(
                list(ids), [self.vocab[token]], f"{token} is not atomic"
            )
        # Embedded in text, the placeholders stay single tokens.
        ids = list(
            tokenizer.tokenize(
                "<|vision_start|><|image_pad|><|vision_end|>plane"
            )
        )
        self.assertEqual(
            ids[:3],
            [
                self.vocab["<|vision_start|>"],
                self.vocab["<|image_pad|>"],
                self.vocab["<|vision_end|>"],
            ],
        )
