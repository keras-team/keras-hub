import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.qwen3_5.qwen3_5_causal_lm_preprocessor import (
    Qwen3_5CausalLMPreprocessor,
)
from keras_hub.src.models.qwen3_5.qwen3_5_tokenizer import Qwen3_5Tokenizer
from keras_hub.src.models.qwen3_5.qwen3_5_video_converter import (
    Qwen3_5VideoConverter,
)
from keras_hub.src.tests.test_case import TestCase


class Qwen3_5CausalLMPreprocessorTest(TestCase):
    def setUp(self):
        self.merges = ["\u0120 a", "\u0120 t", "\u0120 i", "\u0120 b", "a i"]
        self.merges += ["p l", "n e", "\u0120a t", "p o", "r t", "\u0120t h"]
        self.merges += ["ai r", "pl a", "po rt", "\u0120ai r", "\u0120a i"]
        self.merges += ["pla ne"]
        self.vocab = []
        for merge in self.merges:
            a, b = merge.split(" ")
            self.vocab.extend([a, b, a + b])
        self.vocab += ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
        self.vocab += ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
        self.vocab += ["<|video_pad|>", "!"]
        self.vocab = sorted(set(self.vocab))  # Remove duplicates
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        self.tokenizer = Qwen3_5Tokenizer(
            vocabulary=self.vocab,
            merges=self.merges,
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "sequence_length": 8,
        }
        self.input_data = ["airplane at airport"]

    def test_preprocessor_basics(self):
        self.run_preprocessor_test(
            cls=Qwen3_5CausalLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output=(
                {
                    "token_ids": [[10, 22, 32, 31, 24, 2, 1, 1]],
                    "padding_mask": [[1, 1, 1, 1, 1, 1, 0, 0]],
                },
                [[22, 32, 31, 24, 2, 1, 1, 1]],
                [[1, 1, 1, 1, 1, 0, 0, 0]],
            ),
        )

    def test_with_start_end_token(self):
        input_data = ["airplane at airport"] * 4
        preprocessor = Qwen3_5CausalLMPreprocessor(
            **self.init_kwargs,
            add_start_token=True,
            add_end_token=True,
        )
        x, y, sw = preprocessor(input_data)
        self.assertAllEqual(x["token_ids"], [[10, 22, 32, 31, 24, 2, 1, 1]] * 4)
        self.assertAllEqual(x["padding_mask"], [[1, 1, 1, 1, 1, 1, 0, 0]] * 4)
        self.assertAllEqual(y, [[22, 32, 31, 24, 2, 1, 1, 1]] * 4)
        self.assertAllEqual(sw, [[1, 1, 1, 1, 1, 0, 0, 0]] * 4)

    def test_generate_preprocess(self):
        input_data = "airplane at airport"
        preprocessor = Qwen3_5CausalLMPreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(input_data)
        self.assertAllEqual(x["token_ids"], [10, 22, 32, 31, 24, 1, 1, 1])
        self.assertAllEqual(x["padding_mask"], [1, 1, 1, 1, 1, 0, 0, 0])

    def test_generate_postprocess(self):
        input_data = {
            "token_ids": [10, 22, 32, 31, 24, 1, 1, 1],
            "padding_mask": [1, 1, 1, 1, 1, 0, 0, 0],
        }
        preprocessor = Qwen3_5CausalLMPreprocessor(**self.init_kwargs)
        x = preprocessor.generate_postprocess(input_data)
        self.assertAllEqual(x, "airplane at airport")

    @pytest.mark.requires_tf
    def test_generate_preprocess_with_videos(self):
        tokenizer = Qwen3_5Tokenizer(vocabulary=self.vocab, merges=self.merges)

        video_converter = Qwen3_5VideoConverter(
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=1,
            min_pixels=16,
            max_pixels=100,
            scale=[1.0 / (0.5 * 255)] * 3,
            offset=[-0.5 / 0.5] * 3,
        )
        preprocessor = Qwen3_5CausalLMPreprocessor(
            tokenizer=tokenizer,
            sequence_length=16,
            video_converter=video_converter,
        )

        # 2 frames, 4x4.
        # grid_t = 2//2 = 1. grid_h=2, grid_w=2.
        # num_vision_tokens = 1 * 2 * 2 = 4.
        video = np.ones((2, 4, 4, 3))
        prompt = "<|video_pad|> air"

        out = preprocessor.generate_preprocess(
            {"prompts": prompt, "videos": [video]}
        )

        # text tokenizer for " air" is [2] (with space) or [1]...
        # token_ids should have four video_pad tokens followed by text.
        token_ids = out["token_ids"]
        self.assertEqual(
            list(ops.convert_to_numpy(token_ids)[:4]), [5, 5, 5, 5]
        )

        self.assertEqual(tuple(out["image_grid_thw"].shape), (1, 3))
        self.assertEqual(
            list(ops.convert_to_numpy(out["image_grid_thw"])[0]), [1, 2, 2]
        )
        self.assertIn("vision_indices", out)

        # position ids should have 4 channels: [4, 16]
        self.assertEqual(tuple(out["position_ids"].shape), (4, 16))

    @pytest.mark.requires_tf
    def test_generate_preprocess_with_videos_no_start_token(self):
        tokenizer = Qwen3_5Tokenizer(vocabulary=self.vocab, merges=self.merges)

        video_converter = Qwen3_5VideoConverter(
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=1,
            min_pixels=16,
            max_pixels=100,
            scale=[1.0 / (0.5 * 255)] * 3,
            offset=[-0.5 / 0.5] * 3,
        )
        preprocessor = Qwen3_5CausalLMPreprocessor(
            tokenizer=tokenizer,
            sequence_length=16,
            video_converter=video_converter,
            add_start_token=False,
        )

        video = np.ones((2, 4, 4, 3))
        prompt = "<|video_pad|> air"

        out = preprocessor.generate_preprocess(
            {"prompts": prompt, "videos": [video]}
        )

        self.assertAllEqual(
            out["token_ids"],
            [5, 5, 5, 5, 31, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        )
        self.assertAllEqual(
            out["padding_mask"],
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

        self.assertEqual(tuple(out["image_grid_thw"].shape), (1, 3))
        self.assertEqual(
            list(ops.convert_to_numpy(out["image_grid_thw"])[0]), [1, 2, 2]
        )
        self.assertIn("vision_indices", out)
        self.assertAllEqual(out["vision_indices"], [0, 1, 2, 3])
        self.assertEqual(tuple(out["position_ids"].shape), (4, 16))

    def _make_box_token_preprocessor(self):
        vocab = dict(self.vocab)
        vocab["<|box_start|>"] = len(vocab)
        vocab["<|box_"] = len(vocab)
        vocab["start|>"] = len(vocab)
        tokenizer = Qwen3_5Tokenizer(vocabulary=vocab, merges=self.merges)
        preprocessor = Qwen3_5CausalLMPreprocessor(
            tokenizer=tokenizer, sequence_length=8
        )
        return vocab, preprocessor, tokenizer.pad_token_id

    @pytest.mark.requires_tf
    def test_generate_postprocess_in_tf_function_and_tf_data(self):
        vocab, preprocessor, pad = self._make_box_token_preprocessor()
        probe = {
            "token_ids": np.array(
                [
                    [
                        vocab["air"],
                        vocab["<|box_start|>"],
                        vocab["\u0120at"],
                        pad,
                        pad,
                    ],
                    [
                        vocab["air"],
                        vocab["<|box_"],
                        vocab["start|>"],
                        vocab["\u0120at"],
                        pad,
                    ],
                ],
                dtype="int32",
            ),
            "padding_mask": np.array(
                [
                    [True, True, True, False, False],
                    [True, True, True, True, False],
                ],
                dtype="bool",
            ),
        }
        self.run_generate_postprocess_tf_test(
            preprocessor, probe, ["air at", "air at"]
        )

    def test_generate_postprocess_strips_extra_special_tokens_eager(self):
        vocab = dict(self.vocab)
        vocab["<|box_start|>"] = len(vocab)
        tokenizer = Qwen3_5Tokenizer(vocabulary=vocab, merges=self.merges)
        preprocessor = Qwen3_5CausalLMPreprocessor(
            tokenizer=tokenizer, sequence_length=8
        )
        batch = preprocessor.generate_preprocess(["airplane at", " airport"])
        ids = ops.convert_to_numpy(batch["token_ids"]).astype("int32").copy()
        ids[0, 1] = vocab["<|box_start|>"]
        probe = {
            "token_ids": ids,
            "padding_mask": ops.convert_to_numpy(batch["padding_mask"]).astype(
                "bool"
            ),
        }
        self.assertEqual(
            preprocessor.generate_postprocess(probe), ["air at", " airport"]
        )

    def test_generate_postprocess_strips_residual_special_strings_eager(self):
        # Two ordinary BPE pieces spell "<|box_start|>" without using its
        # special token id, so only the residual-string safety net strips it.
        vocab, preprocessor, pad = self._make_box_token_preprocessor()
        ids = np.array(
            [
                [
                    vocab["air"],
                    vocab["<|box_"],
                    vocab["start|>"],
                    vocab["\u0120at"],
                    pad,
                ],
                [vocab["air"], vocab["\u0120at"], pad, pad, pad],
            ],
            dtype="int32",
        )
        mask = np.array(
            [
                [True, True, True, True, False],
                [True, True, False, False, False],
            ],
            dtype="bool",
        )
        # Unbatched (str) and batched (list[str]) both strip the residual text.
        self.assertEqual(
            preprocessor.generate_postprocess(
                {"token_ids": ids[0], "padding_mask": mask[0]}
            ),
            "air at",
        )
        self.assertEqual(
            preprocessor.generate_postprocess(
                {"token_ids": ids, "padding_mask": mask}
            ),
            ["air at", "air at"],
        )
