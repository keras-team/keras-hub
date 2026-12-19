import os
import string

import numpy as np
import pytest

from keras_hub.src.models.siglip.siglip_image_converter import (
    SigLIPImageConverter,
)
from keras_hub.src.models.siglip.siglip_preprocessor import SigLIPPreprocessor
from keras_hub.src.models.siglip.siglip_tokenizer import SigLIPTokenizer
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_enabled_tuple_and_installed_tensors,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_tf_workflow_routing,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    capture_tokenizer_prompts,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class SigLIPPreprocessorTest(TestCase):
    def setUp(self):
        self.tokenizer = SigLIPTokenizer(
            proto=os.path.join(
                self.get_test_data_dir(), "siglip_test_vocab.spm"
            ),
        )
        self.image_converter = SigLIPImageConverter(
            (224, 224),
            [2.0 / 255.0] * 3,
            [-1.0] * 3,
            crop_to_aspect_ratio=False,
            interpolation="bicubic",
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.input_data = {
            "prompts": ["the quick brown fox"],
            "images": [np.zeros([512, 512, 3])],
        }

    def test_preprocessor_basics(self):
        self.run_preprocessing_layer_test(
            cls=SigLIPPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output={
                "token_ids": [[4, 9, 5, 7, 2, 2, 2, 2]],
                "padding_mask": [[1, 1, 1, 1, 1, 0, 0, 0]],
                "images": np.ones([1, 224, 224, 3]) * -1.0,
            },
        )

    def test_canonicalize_text(self):
        # Do upper case and add punctuations in the inputs.
        # The outputs must be identical to the inputs without them.
        input_data = self.input_data.copy()
        input_data["prompts"] = [
            f"{x.upper()}{string.punctuation}" for x in input_data["prompts"]
        ]
        self.run_preprocessing_layer_test(
            cls=SigLIPPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=input_data,
            expected_output={
                "token_ids": [[4, 9, 5, 7, 2, 2, 2, 2]],
                "padding_mask": [[1, 1, 1, 1, 1, 0, 0, 0]],
                "images": np.ones([1, 224, 224, 3]) * -1.0,
            },
        )

        preprocessor = SigLIPPreprocessor(**self.init_kwargs)
        raw_prompts = [
            "  A    B\t\n\f\rC  ",
            "\x0bA\x0b\x0bB\x0b",
            "\xa0A\xa0B\u2003",
            "\u3000X\u2028Y\u2029\x85\x1c\x1f",
            "CAFÉ!",
        ]
        expected = [
            "a b c",
            "a\x0b\x0bb",
            "\xa0a\xa0b\u2003",
            "\u3000x\u2028y\u2029\x85\x1c\x1f",
            "cafÉ",
        ]
        raw = {"prompts": raw_prompts, "images": self.input_data["images"]}
        seen, _ = capture_tokenizer_prompts(self, preprocessor, [raw])
        self.assertEqual(seen, [expected])

        no_canon = SigLIPPreprocessor(
            **self.init_kwargs, canonicalize_text=False
        )
        seen, _ = capture_tokenizer_prompts(self, no_canon, [raw])
        self.assertEqual(seen, [raw_prompts])

        assert_enabled_tuple_and_installed_tensors(
            self,
            SigLIPPreprocessor,
            self.init_kwargs,
            ["THE QUICK!", "BROWN FOX!"],
            np.zeros((2, 32, 32, 3), dtype="float32"),
        )

        if tf is None:
            self.assertEqual(
                preprocessor.canonicalize_inputs(raw_prompts), expected
            )
            self.assertEqual(preprocessor.canonicalize_inputs("CAFÉ!"), "cafÉ")
            self.assertEqual(preprocessor.canonicalize_inputs([]), [])
        else:
            no_conv = SigLIPPreprocessor(
                **dict(self.init_kwargs, image_converter=None)
            )
            with self.assertRaises(ValueError):
                no_conv({"prompts": [], "images": None})
            with self.assertRaises(ValueError):
                no_canon({"prompts": ("a", "b"), "images": raw["images"]})
            direct = preprocessor.canonicalize_inputs(raw_prompts)
            self.assertIsInstance(direct, tf.Tensor)
            self.assertEqual(direct.dtype, tf.string)
            self.assertEqual(
                [x.decode("utf-8") for x in direct.numpy().tolist()], expected
            )
            with self.assertRaises(tf.errors.InvalidArgumentError):
                preprocessor.canonicalize_inputs([])
            with self.assertRaises(ValueError):
                preprocessor.canonicalize_inputs([["a", "b"], ["c"]])
            assert_tf_workflow_routing(
                SigLIPPreprocessor, self.init_kwargs, self.input_data
            )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        for preset in SigLIPPreprocessor.presets:
            self.run_preset_test(
                cls=SigLIPPreprocessor,
                preset=preset,
                input_data=self.input_data,
            )
