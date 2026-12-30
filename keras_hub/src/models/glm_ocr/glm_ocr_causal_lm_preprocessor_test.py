import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.glm_ocr.glm_ocr_causal_lm_preprocessor import (
    GlmOcrCausalLMPreprocessor,
)
from keras_hub.src.models.glm_ocr.glm_ocr_image_converter import (
    GlmOcrImageConverter,
)
from keras_hub.src.models.glm_ocr.glm_ocr_tokenizer import GlmOcrTokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf

try:
    import torch
    from transformers import GlmOcrConfig
    from transformers.models.glm_ocr.modeling_glm_ocr import GlmOcrModel
except ImportError:
    torch = None


_IMAGE_PROMPT = "a<|begin_of_image|><|image|><|end_of_image|>b"


class GlmOcrCausalLMPreprocessorTest(TestCase):
    def setUp(self):
        super().setUp()
        vocabulary = {
            "<|endoftext|>": 0,
            "<|user|>": 1,
            "<|begin_of_image|>": 2,
            "<|end_of_image|>": 3,
            "<|image|>": 4,
            "<|video|>": 5,
            "a": 6,
            "b": 7,
        }
        self.init_kwargs = {
            "tokenizer": GlmOcrTokenizer(vocabulary, []),
            "image_converter": GlmOcrImageConverter(
                patch_size=2,
                min_pixels=16,
                max_pixels=1000,
                scale=1.0,
                offset=0.0,
            ),
            "sequence_length": 12,
        }
        self.preprocessor = GlmOcrCausalLMPreprocessor(**self.init_kwargs)
        self.image = np.full((8, 12, 3), 17, dtype="uint8")
        self.other_image = np.full((12, 4, 3), 31, dtype="uint8")

    def test_text_only(self):
        x, y, weights = self.run_preprocessor_test(
            cls=GlmOcrCausalLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data={"prompts": ["ab"]},
        )
        self.assertAllEqual(x["token_ids"], [[6, 7] + [0] * 10])
        self.assertAllEqual(x["padding_mask"], [[True] * 3 + [False] * 9])
        self.assertAllEqual(
            x["position_ids"], [[[0] * 3, [1] * 3, [2] * 3] + [[0] * 3] * 9]
        )
        self.assertAllEqual(x["image_grid_thw"], np.zeros((1, 0, 3), "int32"))
        self.assertAllEqual(y, [[7] + [0] * 11])
        self.assertAllEqual(weights, [[True, True] + [False] * 10])
        self.assertFalse(
            any("video" in key for key in self.preprocessor.get_config())
        )

    def test_image_training(self):
        x, y, weights = self.preprocessor(
            {"prompts": [_IMAGE_PROMPT], "images": [self.image]}
        )
        self.assertAllEqual(x["token_ids"], [[6, 2] + [4] * 6 + [3, 7, 0, 0]])
        self.assertAllEqual(x["padding_mask"], [[True] * 11 + [False]])
        self.assertAllEqual(
            x["position_ids"],
            [
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [2, 2, 2],
                    [2, 2, 3],
                    [2, 2, 4],
                    [2, 3, 2],
                    [2, 3, 3],
                    [2, 3, 4],
                    [5, 5, 5],
                    [6, 6, 6],
                    [7, 7, 7],
                    [0, 0, 0],
                ]
            ],
        )
        self.assertAllEqual(x["vision_indices"], [[2, 3, 4, 5, 6, 7]])
        self.assertAllEqual(x["image_grid_thw"], [[[1, 4, 6]]])
        self.assertAllClose(
            x["pixel_values"],
            np.full((1, 24, 1, 2, 2, 3), 17.0),
            atol=1e-5,
            rtol=0,
        )
        self.assertAllEqual(y, [[2] + [4] * 6 + [3, 7, 0, 0, 0]])
        self.assertAllEqual(
            weights, [[True] + [False] * 6 + [True] * 3 + [False] * 2]
        )

    @pytest.mark.requires_tf
    def test_image_training_in_tf_data(self):
        batch = {"prompts": [_IMAGE_PROMPT] * 2, "images": [self.image] * 2}
        dataset = tf.data.Dataset.from_tensor_slices(batch).batch(2)
        self.assertAllClose(
            next(iter(dataset.map(self.preprocessor))),
            self.preprocessor(batch),
        )

    def test_generate_postprocess(self):
        x = self.preprocessor.generate_preprocess(["ab"])
        self.assertEqual(self.preprocessor.generate_postprocess(x), ["ab"])

    @pytest.mark.requires_tf
    def test_media_prompts_as_bytes_and_string_tensors(self):
        images = [self.image] * 2
        expected = self.preprocessor.generate_preprocess(
            {"prompts": [_IMAGE_PROMPT] * 2, "images": images}
        )
        # As `generate` sees them from a `tf.data.Dataset`.
        for prompts in (
            [_IMAGE_PROMPT.encode()] * 2,
            np.array([_IMAGE_PROMPT.encode()] * 2),
            tf.constant([_IMAGE_PROMPT] * 2),
        ):
            x = self.preprocessor.generate_preprocess(
                {"prompts": prompts, "images": images}
            )
            self.assertAllClose(x, expected)

    def test_mixed_batch(self):
        x = self.preprocessor.generate_preprocess(
            {
                "prompts": [_IMAGE_PROMPT * 2, _IMAGE_PROMPT, "ab"],
                "images": [
                    [self.image, self.other_image],
                    self.other_image,
                    None,
                ],
            },
            sequence_length=24,
        )
        self.assertAllEqual(
            x["image_grid_thw"],
            [
                [[1, 4, 6], [1, 6, 2]],
                [[1, 6, 2], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0]],
            ],
        )
        self.assertAllEqual(
            x["token_ids"],
            [
                [6, 2] + [4] * 6 + [3, 7, 6, 2] + [4] * 3 + [3, 7] + [0] * 7,
                [6, 2] + [4] * 3 + [3, 7] + [0] * 17,
                [6, 7] + [0] * 22,
            ],
        )
        self.assertAllEqual(
            x["position_ids"][2], [[0] * 3, [1] * 3] + [[0] * 3] * 22
        )
        self.assertAllClose(
            x["pixel_values"][0, 24, 0, 0, 0], [31.0] * 3, atol=1e-5, rtol=0
        )
        self.assertAllClose(
            x["pixel_values"][2, 0, 0, 0, 0], [0.0] * 3, atol=1e-5, rtol=0
        )

    def test_image_truncation(self):
        with self.assertRaisesRegex(ValueError, "vision tokens do not fit"):
            self.preprocessor.generate_preprocess(
                {"prompts": _IMAGE_PROMPT, "images": self.image},
                sequence_length=5,
            )

    def test_video_errors(self):
        for preprocess in (
            self.preprocessor,
            self.preprocessor.generate_preprocess,
        ):
            with self.assertRaisesRegex(ValueError, "video marker"):
                preprocess("a<|video|>b")
            with self.assertRaisesRegex(ValueError, "video marker"):
                preprocess(
                    {
                        "prompts": _IMAGE_PROMPT + "<|video|>",
                        "images": self.image,
                    }
                )
            with self.assertRaisesRegex(
                ValueError, "Unexpected input keys.*videos"
            ):
                preprocess({"prompts": "ab", "videos": None})

    @pytest.mark.requires_tf
    def test_video_marker_in_tf_data(self):
        dataset = tf.data.Dataset.from_tensor_slices(["a\n<|video|>"])
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "video marker"
        ):
            next(iter(dataset.map(self.preprocessor.generate_preprocess)))

    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_position_ids(self):
        config = GlmOcrConfig(
            text_config={
                "vocab_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "hidden_size": 16,
                "intermediate_size": 32,
                "pad_token_id": 0,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "num_heads": 2,
                "intermediate_size": 32,
                "out_hidden_size": 16,
                "patch_size": 2,
                "spatial_merge_size": 2,
            },
        )
        model = GlmOcrModel(config).eval()
        for prompts, images, grids, length in (
            (
                [_IMAGE_PROMPT * 2],
                [[self.image, self.other_image]],
                [[1, 4, 6], [1, 6, 2]],
                17,
            ),
            (
                [_IMAGE_PROMPT * 2, "ab", _IMAGE_PROMPT],
                [[self.image, self.other_image], None, self.other_image],
                [[1, 4, 6], [1, 6, 2], [1, 6, 2]],
                24,
            ),
        ):
            with self.subTest(batch_size=len(prompts)):
                x = self.preprocessor.generate_preprocess(
                    {"prompts": prompts, "images": images},
                    sequence_length=length,
                )
                ids = torch.as_tensor(
                    ops.convert_to_numpy(x["token_ids"]), dtype=torch.long
                )
                mask = torch.as_tensor(ops.convert_to_numpy(x["padding_mask"]))
                positions, _ = model.get_rope_index(
                    ids,
                    (ids == 4).int(),
                    image_grid_thw=torch.tensor(grids),
                    attention_mask=mask,
                )
                self.assertAllEqual(
                    x["position_ids"],
                    positions.permute(1, 2, 0),
                )
