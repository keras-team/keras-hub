import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone
from keras_hub.src.models.tipsv2.tipsv2_image_converter import (
    TIPSv2ImageConverter,
)
from keras_hub.src.models.tipsv2.tipsv2_preprocessor import TIPSv2Preprocessor
from keras_hub.src.models.tipsv2.tipsv2_tokenizer import TIPSv2Tokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_tipsv2


class TestTIPSv2Converter(TestCase):
    def setUp(self):
        # Shape of google/tipsv2-* config.json (nested since revision
        # ed1e4dc6), with g/14-like values.
        self.config = {
            "architectures": ["TIPSv2Model"],
            "model_type": "tipsv2",
            "temperature_init_value": 0.005,
            "vision_config": {
                "hidden_size": 1536,
                "num_hidden_layers": 40,
                "patch_size": 14,
                "image_size": 448,
                "use_swiglu_ffn": True,
                "layerscale_value": 1e-5,
                "num_register_tokens": 1,
            },
            "text_config": {
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_attention_heads": 16,
                "num_hidden_layers": 12,
                "vocab_size": 32000,
                "max_position_embeddings": 64,
            },
        }

    def test_nested_config_mapping(self):
        vision, text, temperature = convert_tipsv2._encoder_kwargs(self.config)
        self.assertEqual(
            vision,
            {
                "patch_size": 14,
                "hidden_dim": 1536,
                "num_layers": 40,
                "num_heads": 24,
                "mlp_ratio": 4.0,
                "init_values": 1e-5,
                "num_register_tokens": 1,
                "ffn_layer": "swiglu",
                "image_shape": (448, 448, 3),
                "position_embedding_shape": (448, 448, 3),
                "antialias_in_interpolation": True,
                "interpolation_mode": "bilinear",
            },
        )
        self.assertEqual(
            text,
            {
                "vocabulary_size": 32000,
                "embedding_dim": 1024,
                "hidden_dim": 1024,
                "num_layers": 12,
                "num_heads": 16,
                "intermediate_dim": 4096,
                "max_sequence_length": 64,
            },
        )
        self.assertEqual(temperature, 0.005)

    def test_absent_keys_use_hf_defaults(self):
        # HF's TIPSv2Config fills absent keys with its defaults; the
        # converted model must be built the same way.
        config = {
            "temperature_init_value": 0.01,
            "vision_config": {"hidden_size": 1024, "num_hidden_layers": 24},
            "text_config": {},
        }
        vision, text, _ = convert_tipsv2._encoder_kwargs(config)
        self.assertEqual(vision["num_heads"], 16)
        self.assertEqual(vision["ffn_layer"], "mlp")
        self.assertEqual(vision["image_shape"], (448, 448, 3))
        self.assertEqual(vision["init_values"], 1.0)
        self.assertEqual(vision["num_register_tokens"], 1)
        self.assertEqual(text["max_sequence_length"], 64)
        self.assertEqual(text["intermediate_dim"], 3072)

    def test_keys_hf_model_ignores_are_not_read(self):
        # HF's model takes heads, MLP ratio, register count and the
        # interpolation settings from its `vit_*` factory and
        # `modeling_tips.py`, never from config.json.
        self.config["vision_config"].update(
            {
                "num_register_tokens": 4,
                "num_attention_heads": 3,
                "mlp_ratio": 2,
                "interpolate_antialias": False,
            }
        )
        vision, _, _ = convert_tipsv2._encoder_kwargs(self.config)
        self.assertEqual(vision["num_register_tokens"], 1)
        self.assertEqual(vision["num_heads"], 24)
        self.assertEqual(vision["mlp_ratio"], 4.0)
        self.assertTrue(vision["antialias_in_interpolation"])

    def test_image_converter_config(self):
        self.config["vision_config"]["image_size"] = 224
        config = convert_tipsv2.load_image_converter_config(None, self.config)
        self.assertEqual(
            config,
            {
                "image_size": (224, 224),
                "scale": 1.0 / 255.0,
                "crop_to_aspect_ratio": False,
                "interpolation": "bilinear",
                "antialias": True,
            },
        )

    def test_unknown_vision_geometry_raises(self):
        self.config["vision_config"]["num_hidden_layers"] = 7
        with self.assertRaisesRegex(ValueError, "Unsupported TIPSv2 vision"):
            convert_tipsv2._encoder_kwargs(self.config)

    @pytest.mark.extra_large
    def test_convert_preset(self):
        model = TIPSv2Backbone.from_preset("hf://google/tipsv2-b14")
        self.assertEqual(model.vision_encoder.hidden_dim, 768)
        outputs = model.predict(
            {
                "images": np.ones((1, 448, 448, 3), dtype="float32"),
                "token_ids": np.ones((1, 64), dtype="int32"),
                "padding_mask": np.ones((1, 64), dtype="int32"),
            }
        )
        expected_shapes = {
            "vision_cls_embedding": (1, 768),
            "vision_patch_embeddings": (1, 1024, 768),
            "text_embedding": (1, 768),
        }
        for name, shape in expected_shapes.items():
            self.assertEqual(outputs[name].shape, shape)
            self.assertTrue(np.all(np.isfinite(outputs[name])))

    @pytest.mark.extra_large
    def test_class_detection(self):
        model = Backbone.from_preset(
            "hf://google/tipsv2-b14", load_weights=False
        )
        self.assertIsInstance(model, TIPSv2Backbone)

    @pytest.mark.extra_large
    def test_convert_tokenizer(self):
        tokenizer = TIPSv2Tokenizer.from_preset("hf://google/tipsv2-b14")
        # Ids HF's own tokenizer gives for the lowercased text.
        self.assertAllEqual(
            tokenizer("A Photo Of A Cat"), [262, 332, 326, 262, 1157]
        )

    @pytest.mark.extra_large
    def test_convert_preprocessor(self):
        preprocessor = TIPSv2Preprocessor.from_preset("hf://google/tipsv2-b14")
        converter = preprocessor.image_converter
        self.assertIsInstance(converter, TIPSv2ImageConverter)
        self.assertEqual(tuple(converter.image_size), (448, 448))
        image = np.random.default_rng(0).integers(0, 256, size=(1, 480, 640, 3))
        images = preprocessor({"images": image.astype("float32")})["images"]
        images = ops.convert_to_numpy(images)
        self.assertEqual(images.shape, (1, 448, 448, 3))
        self.assertGreaterEqual(images.min(), 0.0)
        self.assertLessEqual(images.max(), 1.0)
