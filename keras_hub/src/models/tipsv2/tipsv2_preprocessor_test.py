import os

import numpy as np

from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone
from keras_hub.src.models.tipsv2.tipsv2_image_converter import (
    TIPSv2ImageConverter,
)
from keras_hub.src.models.tipsv2.tipsv2_preprocessor import TIPSv2Preprocessor
from keras_hub.src.models.tipsv2.tipsv2_text_encoder import TIPSv2TextEncoder
from keras_hub.src.models.tipsv2.tipsv2_tokenizer import TIPSv2Tokenizer
from keras_hub.src.models.tipsv2.tipsv2_vision_encoder import (
    TIPSv2VisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase


class TIPSv2PreprocessorTest(TestCase):
    def setUp(self):
        self.tokenizer = TIPSv2Tokenizer(
            # Generated using create_siglip_test_proto.py
            proto=os.path.join(
                self.get_test_data_dir(), "siglip_test_vocab.spm"
            ),
        )
        self.image_converter = TIPSv2ImageConverter(
            image_size=(28, 28), scale=1.0 / 255.0
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        self.input_data = {
            "text": ["the quick brown fox"],
            "images": [np.full([40, 40, 3], 255.0)],
        }

    def test_preprocessor_basics(self):
        self.run_preprocessing_layer_test(
            cls=TIPSv2Preprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output={
                # Pad id 0, no start or end token.
                "token_ids": [[4, 9, 5, 7, 0, 0, 0, 0]],
                "padding_mask": [[1, 1, 1, 1, 0, 0, 0, 0]],
                "images": np.ones([1, 28, 28, 3]),
            },
        )

    def test_sequence_length_override(self):
        preprocessor = TIPSv2Preprocessor(**self.init_kwargs)
        outputs = preprocessor(self.input_data, sequence_length=5)
        self.assertAllEqual(outputs["token_ids"], [[4, 9, 5, 7, 0]])
        self.assertAllEqual(outputs["padding_mask"], [[1, 1, 1, 1, 0]])

    def test_from_preset_loads_image_converter(self):
        # Mirrors the conversion tool, which saves the backbone, tokenizer
        # and image converter but no preprocessor config.
        backbone = TIPSv2Backbone(
            vision_encoder=TIPSv2VisionEncoder(
                patch_size=14,
                hidden_dim=8,
                num_layers=1,
                num_heads=2,
                image_shape=(28, 28, 3),
            ),
            text_encoder=TIPSv2TextEncoder(
                vocabulary_size=11,
                embedding_dim=8,
                hidden_dim=8,
                num_layers=1,
                num_heads=2,
                intermediate_dim=16,
                max_sequence_length=8,
            ),
        )
        preset_dir = os.path.join(self.get_temp_dir(), "tipsv2_preset")
        backbone.save_to_preset(preset_dir)
        self.tokenizer.save_to_preset(preset_dir)
        self.image_converter.save_to_preset(preset_dir)

        preprocessor = TIPSv2Preprocessor.from_preset(preset_dir)
        self.assertIsInstance(
            preprocessor.image_converter, TIPSv2ImageConverter
        )
        self.assertEqual(
            tuple(preprocessor.image_converter.image_size), (28, 28)
        )
