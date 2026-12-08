import pytest

from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone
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
        self.assertEqual(text["max_sequence_length"], 64)
        self.assertEqual(text["intermediate_dim"], 3072)

    def test_unknown_vision_geometry_raises(self):
        self.config["vision_config"]["num_hidden_layers"] = 7
        with self.assertRaisesRegex(ValueError, "Unsupported TIPSv2 vision"):
            convert_tipsv2._encoder_kwargs(self.config)

    @pytest.mark.extra_large
    def test_convert_preset(self):
        model = TIPSv2Backbone.from_preset("hf://google/tipsv2-b14")
        self.assertEqual(model.vision_encoder.hidden_dim, 768)
