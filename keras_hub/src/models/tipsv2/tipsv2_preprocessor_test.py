import json
import os

import numpy as np
from keras import ops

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
from keras_hub.src.utils.transformers import convert_tipsv2


class TIPSv2PreprocessorTest(TestCase):
    def setUp(self):
        self.tokenizer = TIPSv2Tokenizer(
            # Generated using create_siglip_test_proto.py
            proto=os.path.join(
                self.get_test_data_dir(), "siglip_test_vocab.spm"
            ),
        )
        # Built the way `hf://` loading builds it, from processor_config.json.
        proc_dir = os.path.join(self.get_temp_dir(), "hf_proc_cfg")
        os.makedirs(proc_dir, exist_ok=True)
        with open(os.path.join(proc_dir, "processor_config.json"), "w") as f:
            json.dump(
                {
                    "image_processor": {
                        "do_resize": True,
                        "do_rescale": True,
                        "do_normalize": False,
                        "resample": 2,
                        "rescale_factor": 1.0 / 255.0,
                        "size": {"height": 28, "width": 28},
                    }
                },
                f,
            )
        self.image_converter = TIPSv2ImageConverter(
            **convert_tipsv2.load_image_converter_config(proc_dir, {})
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 8,
        }
        # Non-square and non-constant, so the image branch does a real resize
        # and a skipped converter is visible.
        image = np.linspace(0.0, 255.0, 40 * 60 * 3).reshape(40, 60, 3)
        self.input_data = {
            "prompts": ["the quick brown fox"],
            "images": [image],
        }
        # Branch tests only: resize fidelity against the HF reference is
        # measured separately, not by this expected value.
        self.expected_images = ops.convert_to_numpy(
            self.image_converter(np.stack(self.input_data["images"]))
        )

    def test_preprocessor_basics(self):
        self.run_preprocessing_layer_test(
            cls=TIPSv2Preprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output={
                # Pad id 0, no start or end token.
                "token_ids": [[4, 9, 5, 7, 0, 0, 0, 0]],
                "padding_mask": [[1, 1, 1, 1, 0, 0, 0, 0]],
                "images": self.expected_images,
            },
        )

    def test_sequence_length_override(self):
        preprocessor = TIPSv2Preprocessor(**self.init_kwargs)
        outputs = preprocessor(self.input_data, sequence_length=5)
        self.assertAllEqual(outputs["token_ids"], [[4, 9, 5, 7, 0]])
        self.assertAllEqual(outputs["padding_mask"], [[1, 1, 1, 1, 0]])

    def _tiny_backbone(self):
        return TIPSv2Backbone(
            vision_encoder=TIPSv2VisionEncoder(
                patch_size=14,
                hidden_dim=8,
                num_layers=1,
                num_heads=2,
                intermediate_dim=16,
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

    def test_from_preset_loads_image_converter(self):
        # Mirrors the conversion tool, which saves the backbone, tokenizer
        # and image converter but no preprocessor config.
        backbone = self._tiny_backbone()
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
        # No preprocessor config is saved, so the default length applies.
        self.assertEqual(preprocessor.sequence_length, 64)
        outputs = preprocessor(self.input_data, sequence_length=8)
        self.assertAllEqual(outputs["token_ids"], [[4, 9, 5, 7, 0, 0, 0, 0]])
        self.assertAllClose(outputs["images"], self.expected_images)

    def test_text_only(self):
        preprocessor = TIPSv2Preprocessor(**self.init_kwargs)
        outputs = preprocessor({"prompts": ["the quick brown fox"]})
        self.assertEqual(set(outputs), {"token_ids", "padding_mask"})
        self.assertAllEqual(outputs["token_ids"], [[4, 9, 5, 7, 0, 0, 0, 0]])
        self.assertAllEqual(outputs["padding_mask"], [[1, 1, 1, 1, 0, 0, 0, 0]])

    def test_image_only(self):
        preprocessor = TIPSv2Preprocessor(**self.init_kwargs)
        outputs = preprocessor({"images": self.input_data["images"]})
        self.assertEqual(set(outputs), {"images"})
        self.assertAllClose(outputs["images"], self.expected_images)
        # Resize and rescale pinned independently of the converter: a white
        # non-square image becomes all ones at 28x28.
        outputs = preprocessor({"images": [np.full([40, 60, 3], 255.0)]})
        self.assertAllClose(outputs["images"], np.ones([1, 28, 28, 3]))

    def test_without_image_converter(self):
        preprocessor = TIPSv2Preprocessor(
            tokenizer=self.tokenizer, image_converter=None
        )
        outputs = preprocessor({"images": self.input_data["images"]})
        self.assertAllClose(outputs["images"], self.input_data["images"])

    def test_python_workflow_converts_images_and_y(self):
        preprocessor = TIPSv2Preprocessor(
            tokenizer=self.tokenizer,
            image_converter=None,
            sequence_length=8,
        )
        images = (
            np.random.default_rng(0).random((1, 28, 28, 3)).astype("float32")
        )
        x_out, y_out = preprocessor._call_python(
            {"prompts": ["the quick brown fox"], "images": images},
            y=np.array([1]),
        )
        self.assertTrue(ops.is_tensor(x_out["images"]))
        self.assertTrue(ops.is_tensor(x_out["token_ids"]))
        self.assertTrue(ops.is_tensor(y_out))
        backbone_out = self._tiny_backbone()(x_out)
        self.assertEqual(backbone_out["vision_cls_embedding"].shape, (1, 8))

    def test_rejects_non_dict(self):
        preprocessor = TIPSv2Preprocessor(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "expects a dict"):
            preprocessor(["the quick brown fox"])

    def test_rejects_unknown_keys(self):
        preprocessor = TIPSv2Preprocessor(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "Received: \\['text'\\]"):
            preprocessor({"text": ["the quick brown fox"]})
