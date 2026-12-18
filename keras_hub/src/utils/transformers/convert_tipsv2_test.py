import json
import os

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
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.transformers import convert_tipsv2


class TestTIPSv2Converter(TestCase):
    def setUp(self):
        # Shape of google/tipsv2-* config.json, with g/14-like values.
        self.config = {
            "architectures": ["TIPSv2Model"],
            "model_type": "tipsv2",
            "temperature_init_value": 0.005,
            "vision_config": {
                "hidden_size": 1536,
                "num_hidden_layers": 40,
                "num_attention_heads": 24,
                "mlp_ratio": 4.0,
                "patch_size": 14,
                "image_size": 448,
                "num_channels": 3,
                "use_swiglu_ffn": True,
                "layerscale_value": 1e-5,
                "num_register_tokens": 1,
                "interpolate_antialias": True,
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

    def _write_processor_config(self, image_processor):
        preset_dir = os.path.join(self.get_temp_dir(), "proc_preset")
        os.makedirs(preset_dir, exist_ok=True)
        with open(os.path.join(preset_dir, "processor_config.json"), "w") as f:
            json.dump({"image_processor": image_processor}, f)
        return preset_dir

    def test_nested_config_mapping(self):
        vision, text, temperature = convert_tipsv2._encoder_kwargs(self.config)
        self.assertEqual(
            vision,
            {
                "patch_size": 14,
                "hidden_dim": 1536,
                "num_layers": 40,
                "num_heads": 24,
                "intermediate_dim": 6144,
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

    def test_missing_keys_raise_key_error(self):
        config = {
            "temperature_init_value": 0.01,
            "vision_config": {"hidden_size": 1024, "num_hidden_layers": 24},
            "text_config": {},
        }
        with self.assertRaises(KeyError):
            convert_tipsv2._encoder_kwargs(config)

    def test_vision_config_keys_are_read(self):
        # vit_small (384, 12) and custom config values are read directly.
        self.config["vision_config"].update(
            {
                "hidden_size": 384,
                "num_hidden_layers": 12,
                "num_attention_heads": 6,
                "mlp_ratio": 4.0,
                "num_register_tokens": 4,
                "interpolate_antialias": False,
                "num_channels": 4,
            }
        )
        vision, _, _ = convert_tipsv2._encoder_kwargs(self.config)
        self.assertEqual(vision["num_heads"], 6)
        self.assertEqual(vision["intermediate_dim"], 1536)
        self.assertEqual(vision["num_register_tokens"], 4)
        self.assertFalse(vision["antialias_in_interpolation"])
        self.assertEqual(vision["image_shape"], (448, 448, 4))

        # so400m non-integer mlp_ratio computes 4304 exactly.
        self.config["vision_config"].update(
            {
                "hidden_size": 1152,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "mlp_ratio": 3.736111111111111,
            }
        )
        vision, _, _ = convert_tipsv2._encoder_kwargs(self.config)
        self.assertEqual(vision["intermediate_dim"], 4304)

    def _tiny_config(self):
        return {
            "temperature_init_value": 0.01,
            "vision_config": {
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "mlp_ratio": 2.0,
                "patch_size": 14,
                "image_size": 56,
                "num_channels": 3,
                "use_swiglu_ffn": False,
                "layerscale_value": 1.0,
                "num_register_tokens": 1,
                "interpolate_antialias": True,
            },
            "text_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "vocab_size": 32,
                "max_position_embeddings": 8,
            },
        }

    def test_convert_backbone_config_dtype_and_image_shape(self):
        kwargs = convert_tipsv2.convert_backbone_config(
            self._tiny_config(),
            cls=TIPSv2Backbone,
            dtype="bfloat16",
            image_shape=(28, 28, 3),
        )
        self.assertEqual(kwargs["dtype"], "bfloat16")
        self.assertEqual(kwargs["vision_encoder"].dtype_policy.name, "bfloat16")
        self.assertEqual(kwargs["text_encoder"].dtype_policy.name, "bfloat16")
        self.assertEqual(
            tuple(kwargs["vision_encoder"].image_shape), (28, 28, 3)
        )
        self.assertEqual(
            tuple(kwargs["vision_encoder"].position_embedding_shape),
            (56, 56, 3),
        )

    def test_convert_weights_interpolates_pos_embed(self):
        tiny_config = self._tiny_config()
        kwargs = convert_tipsv2.convert_backbone_config(
            tiny_config, cls=TIPSv2Backbone, image_shape=(28, 28, 3)
        )
        backbone = TIPSv2Backbone(**kwargs)

        rng = np.random.default_rng(0)
        pos_reads = 0

        class _FakeLoader:
            def port_weight(self, keras_variable, hf_weight_key, hook_fn=None):
                nonlocal pos_reads
                if hf_weight_key == "vision_encoder.pos_embed":
                    pos_reads += 1
                shape = tuple(keras_variable.shape)
                if hf_weight_key.endswith(".qkv.weight"):
                    arr = rng.standard_normal((3 * 16, 16)).astype("float32")
                elif hf_weight_key.endswith(".qkv.bias"):
                    arr = rng.standard_normal((3 * 16,)).astype("float32")
                elif hf_weight_key.endswith("patch_embed.proj.weight"):
                    arr = rng.standard_normal((16, 3, 14, 14)).astype("float32")
                elif hf_weight_key.endswith(".proj.weight"):
                    arr = rng.standard_normal((16, 16)).astype("float32")
                elif hook_fn is not None and len(shape) == 2:
                    arr = rng.standard_normal((shape[1], shape[0])).astype(
                        "float32"
                    )
                else:
                    arr = rng.standard_normal(shape).astype("float32")
                if hook_fn is not None:
                    arr = hook_fn(arr, shape)
                keras_variable.assign(arr)

        convert_tipsv2.convert_weights(backbone, _FakeLoader(), tiny_config)
        self.assertEqual(pos_reads, 1)
        emb = backbone.vision_encoder.embeddings
        expected = emb._interpolate_position_embeddings(
            emb.position_embeddings,
            patch_size=emb.patch_size,
            source_shape=emb.position_embedding_shape,
            target_shape=emb.image_shape,
            antialias=emb.antialias_in_interpolation,
            interpolation=emb.interpolation_mode,
        )
        self.assertAllClose(
            emb.interpolated_position_embeddings, expected, atol=1e-6
        )

    def test_image_converter_config_reads_processor_config(self):
        base = {
            "do_resize": True,
            "do_rescale": True,
            "do_normalize": False,
            "resample": 3,
            "rescale_factor": 1.0 / 255.0,
            "size": {"height": 224, "width": 224},
        }
        preset_dir = self._write_processor_config(base)
        config = convert_tipsv2.load_image_converter_config(
            preset_dir, self.config
        )
        self.assertEqual(
            config,
            {
                "image_size": (224, 224),
                "scale": 1.0 / 255.0,
                "crop_to_aspect_ratio": False,
                "interpolation": "bicubic",
                "antialias": True,
            },
        )

        bad_resample_dir = self._write_processor_config(
            {**base, "resample": 99}
        )
        with self.assertRaisesRegex(ValueError, "Unsupported `resample=99`"):
            convert_tipsv2.load_image_converter_config(
                bad_resample_dir, self.config
            )

        no_resize_dir = self._write_processor_config(
            {**base, "do_resize": False}
        )
        with self.assertRaisesRegex(ValueError, "do_resize=True"):
            convert_tipsv2.load_image_converter_config(
                no_resize_dir, self.config
            )

    @pytest.mark.large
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
        # A100 TF32 worst case across jax/tf/torch: 7.2e-4 (jax text[0]).
        atol = 3e-3 if running_on_gpu() else 1e-4
        self.assertAllClose(
            outputs["vision_cls_embedding"][0, :5],
            [0.267622, -0.128704, -0.073805, -0.263010, -0.333235],
            atol=atol,
        )
        self.assertAllClose(
            outputs["text_embedding"][0, :5],
            [5.561973, -0.515548, -0.317823, -0.149965, 0.847461],
            atol=atol,
        )

    @pytest.mark.large
    def test_class_detection(self):
        model = Backbone.from_preset(
            "hf://google/tipsv2-b14", load_weights=False
        )
        self.assertIsInstance(model, TIPSv2Backbone)

    @pytest.mark.large
    def test_convert_tokenizer(self):
        tokenizer = TIPSv2Tokenizer.from_preset("hf://google/tipsv2-b14")
        # Ids HF's own tokenizer gives for the lowercased text.
        self.assertAllEqual(
            tokenizer("A Photo Of A Cat"), [262, 332, 326, 262, 1157]
        )

    @pytest.mark.large
    def test_convert_preprocessor(self):
        preprocessor = TIPSv2Preprocessor.from_preset("hf://google/tipsv2-b14")
        converter = preprocessor.image_converter
        self.assertIsInstance(converter, TIPSv2ImageConverter)
        self.assertEqual(tuple(converter.image_size), (448, 448))
        image = np.random.default_rng(0).integers(0, 256, size=(1, 480, 640, 3))
        outputs = preprocessor(
            {
                "images": image.astype("float32"),
                "prompts": ["A Photo Of A Cat"],
            }
        )
        images = ops.convert_to_numpy(outputs["images"])
        self.assertEqual(images.shape, (1, 448, 448, 3))
        self.assertGreaterEqual(images.min(), 0.0)
        self.assertLessEqual(images.max(), 1.0)
        self.assertEqual(outputs["token_ids"].shape, (1, 64))
        self.assertEqual(outputs["padding_mask"].shape, (1, 64))
        self.assertAllEqual(
            outputs["token_ids"][0, :5], [262, 332, 326, 262, 1157]
        )
        self.assertAllEqual(outputs["padding_mask"][0, :5], [1, 1, 1, 1, 1])
        self.assertAllEqual(outputs["padding_mask"][0, 5:], [0] * 59)
