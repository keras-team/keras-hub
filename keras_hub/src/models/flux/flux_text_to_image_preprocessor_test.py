import os

from keras import ops

from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.flux.flux_text_to_image_preprocessor import (
    FluxTextToImagePreprocessor,
)
from keras_hub.src.models.flux.flux_text_to_image_test import (
    make_clip_tokenizer,
)
from keras_hub.src.models.t5.t5_preprocessor import T5Preprocessor
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.tests.test_case import TestCase


class FluxTextToImagePreprocessorTest(TestCase):
    def setUp(self):
        self.clip_l_preprocessor = CLIPPreprocessor(
            make_clip_tokenizer(), sequence_length=8, to_lower=False
        )
        self.t5_preprocessor = T5Preprocessor(
            T5Tokenizer(
                proto=os.path.join(
                    self.get_test_data_dir(), "t5_test_vocab.spm"
                )
            ),
            sequence_length=10,
        )
        self.init_kwargs = {
            "clip_l_preprocessor": self.clip_l_preprocessor,
            "t5_preprocessor": self.t5_preprocessor,
        }
        self.input_data = ["airplane", "the quick brown fox"]

    def test_generate_preprocess(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(self.input_data)
        self.assertEqual(sorted(x), ["clip_l", "t5"])
        # CLIP: start (18) and end (19) tokens around "air" and "plane",
        # padded with the end token.
        self.assertAllEqual(x["clip_l"][0], [18, 2, 12, 19, 19, 19, 19, 19])
        # T5: an end token (id 1), padded with id 0.
        self.assertAllEqual(x["t5"][1], [4, 9, 5, 7, 1, 0, 0, 0, 0, 0])
        self.assertEqual(tuple(ops.shape(x["t5"])), (2, 10))

    def test_generate_preprocess_matches_sub_preprocessors(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        x = preprocessor.generate_preprocess(self.input_data)
        clip_l = self.clip_l_preprocessor(
            {"prompts": self.input_data, "images": None}
        )
        self.assertAllEqual(x["clip_l"], clip_l["token_ids"])
        self.assertAllEqual(
            x["t5"], self.t5_preprocessor(self.input_data)["token_ids"]
        )

    def test_missing_t5_preprocessor_raises(self):
        preprocessor = FluxTextToImagePreprocessor(self.clip_l_preprocessor)
        with self.assertRaisesRegex(ValueError, "t5_preprocessor"):
            preprocessor.generate_preprocess(self.input_data)

    def test_sequence_length(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        self.assertEqual(preprocessor.sequence_length, 8)

    def test_serialization(self):
        preprocessor = FluxTextToImagePreprocessor(**self.init_kwargs)
        self.run_serialization_test(preprocessor)
