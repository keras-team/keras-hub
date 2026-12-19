import pytest

from keras_hub.src.models.glm_ocr.glm_ocr_tokenizer import GlmOcrTokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf

_VOCABULARY = {
    "<|endoftext|>": 0,
    "<|user|>": 1,
    "<|begin_of_image|>": 2,
    "<|end_of_image|>": 3,
    "<|image|>": 4,
    "[gMASK]": 5,
    "<sop>": 6,
    "<think>": 7,
    "<|begin_of_video|>": 8,
    "a": 9,
    "b": 10,
    "1": 11,
    "2": 12,
    "3": 13,
    "4": 14,
    "123": 15,
    "Ġ": 16,
    "ĠĠ": 17,
    "ĠĠĠ": 18,
    "ĠĠĠĠ": 19,
    "ĉ": 20,
    "ĉa": 21,
    "č": 22,
    "Ċ": 23,
    "čĊ": 24,
    "Ġa": 25,
    "<|video|>": 26,
}
_MERGES = ["Ġ Ġ", "ĠĠ Ġ", "Ġ ĠĠĠ", "ĠĠ ĠĠ", "ĉ a", "č Ċ"]


class GlmOcrTokenizerTest(TestCase):
    def test_basics(self):
        output = self.run_preprocessing_layer_test(
            cls=GlmOcrTokenizer,
            init_kwargs={"vocabulary": _VOCABULARY, "merges": _MERGES},
            input_data=[
                "a",
                "a<|image|>b<think>a<|begin_of_video|><|video|>b",
                "[gMASK]<sop><|user|>",
                "1234\ta\r\n    ",
                "     a  ",
                "        ",
            ],
            return_output=True,
        )
        self.assertAllEqual(
            output,
            [
                [9],
                [9, 4, 10, 7, 9, 8, 26, 10],
                [5, 6, 1],
                [15, 14, 21, 24, 19],
                [19, 25, 17],
                [19, 19],
            ],
        )

    def test_special_tokens(self):
        tokenizer = GlmOcrTokenizer(_VOCABULARY, _MERGES)
        self.assertEqual(tokenizer.start_token, None)
        self.assertEqual(tokenizer.start_token_id, None)
        self.assertEqual(tokenizer.end_token_id, 0)
        self.assertEqual(tokenizer.pad_token_id, 0)
        self.assertEqual(tokenizer.end_token2_id, 1)
        self.assertEqual(tokenizer.vision_start_token_id, 2)
        self.assertEqual(tokenizer.vision_end_token_id, 3)
        self.assertEqual(tokenizer.image_token_id, 4)
        self.assertEqual(tokenizer.video_token, "<|video|>")
        self.assertEqual(tokenizer.video_token_id, 26)
        self.assertNotIn(tokenizer.video_token, tokenizer.special_tokens)
        self.assertEqual(set(tokenizer.special_token_ids), {0, 1, 2, 3, 5, 6})

    def test_errors_missing_special_tokens(self):
        for token in (
            "<|endoftext|>",
            "<|user|>",
            "<|begin_of_image|>",
            "<|end_of_image|>",
            "<|image|>",
            "<|video|>",
        ):
            with self.subTest(token=token):
                vocabulary = _VOCABULARY.copy()
                del vocabulary[token]
                with self.assertRaisesRegex(
                    ValueError, "Cannot find special token"
                ):
                    GlmOcrTokenizer(vocabulary, _MERGES)

    @pytest.mark.skipif(tf is None, reason="Requires TensorFlow.")
    def test_detokenize_in_tf_function(self):
        tokenizer = GlmOcrTokenizer(_VOCABULARY, _MERGES)
        decode = tf.function(tokenizer.detokenize)
        self.assertAllEqual(
            decode(tf.ragged.constant([[15, 21, 24, 19], [4, 7, 26]])),
            ["123\ta\r\n    ", "<|image|><think><|video|>"],
        )
