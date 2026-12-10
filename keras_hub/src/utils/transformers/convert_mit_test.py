import json
import os

import keras
import numpy as np
import pytest
from absl.testing import parameterized

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.image_classifier import ImageClassifier
from keras_hub.src.models.mit.mit_backbone import MiTBackbone
from keras_hub.src.models.mit.mit_image_classifier import MiTImageClassifier
from keras_hub.src.models.mit.mit_image_converter import MiTImageConverter
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.transformers import convert_mit

# `config.json` of `nvidia/mit-b0` (without the ImageNet label maps).
MIT_B0_CONFIG = {
    "architectures": ["SegformerForImageClassification"],
    "attention_probs_dropout_prob": 0.0,
    "classifier_dropout_prob": 0.1,
    "decoder_hidden_size": 256,
    "depths": [2, 2, 2, 2],
    "downsampling_rates": [1, 4, 8, 16],
    "drop_path_rate": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.0,
    "hidden_sizes": [32, 64, 160, 256],
    "image_size": 224,
    "initializer_range": 0.02,
    "layer_norm_eps": 1e-06,
    "mlp_ratios": [4, 4, 4, 4],
    "model_type": "segformer",
    "num_attention_heads": [1, 2, 5, 8],
    "num_channels": 3,
    "num_encoder_blocks": 4,
    "patch_sizes": [7, 3, 3, 3],
    "sr_ratios": [8, 4, 2, 1],
    "strides": [4, 2, 2, 2],
}

# `preprocessor_config.json` of `nvidia/mit-b0`.
MIT_B0_PREPROCESSOR_CONFIG = {
    "do_normalize": True,
    "do_resize": True,
    "feature_extractor_type": "SegformerFeatureExtractor",
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "reduce_labels": False,
    "resample": 2,
    "size": 512,
}


class MiTConverterConfigTest(TestCase):
    def test_convert_backbone_config(self):
        config = convert_mit.convert_backbone_config(MIT_B0_CONFIG)
        self.assertEqual(
            config,
            {
                "image_shape": (224, 224, 3),
                "num_layers": 4,
                "layerwise_depths": [2, 2, 2, 2],
                "hidden_dims": [32, 64, 160, 256],
                "layerwise_num_heads": [1, 2, 5, 8],
                "layerwise_sr_ratios": [8, 4, 2, 1],
                "layerwise_patch_sizes": [7, 3, 3, 3],
                "layerwise_strides": [4, 2, 2, 2],
                "max_drop_path_rate": 0.1,
            },
        )
        # The converted config builds a backbone with the right structure.
        backbone = MiTBackbone(**config)
        self.assertEqual(backbone.num_layers, 4)
        self.assertEqual(backbone.output_shape, (None, 7, 7, 256))

    @parameterized.named_parameters(
        ("mlp_ratios", {"mlp_ratios": [4, 4, 2, 4]}, "mlp_ratios"),
        ("hidden_act", {"hidden_act": "relu"}, "hidden_act"),
        ("depths_length", {"depths": [2, 2, 2]}, "depths"),
        ("sr_ratios_length", {"sr_ratios": [8, 4, 2]}, "sr_ratios"),
    )
    def test_unsupported_configs_raise(self, overrides, message):
        with self.assertRaisesRegex(ValueError, message):
            convert_mit.convert_backbone_config({**MIT_B0_CONFIG, **overrides})

    def test_image_converter_config(self):
        preset_dir = self.get_temp_dir()
        with open(
            os.path.join(preset_dir, "preprocessor_config.json"), "w"
        ) as f:
            json.dump(MIT_B0_PREPROCESSOR_CONFIG, f)
        config = convert_mit.load_image_converter_config(
            preset_dir, MIT_B0_CONFIG
        )
        mean = MIT_B0_PREPROCESSOR_CONFIG["image_mean"]
        std = MIT_B0_PREPROCESSOR_CONFIG["image_std"]
        # The image size follows the backbone input shape.
        self.assertEqual(config["image_size"], (224, 224))
        self.assertEqual(config["interpolation"], "bilinear")
        self.assertTrue(config["antialias"])
        self.assertFalse(config["crop_to_aspect_ratio"])
        self.assertAllClose(config["scale"], [1 / (255 * s) for s in std])
        self.assertAllClose(
            config["offset"], [-m / s for m, s in zip(mean, std)]
        )
        # The converter normalizes like the reference image processor.
        converter = MiTImageConverter(**config)
        image = np.full((224, 224, 3), 127.0, dtype="float32")
        expected = [(127.0 / 255 - m) / s for m, s in zip(mean, std)]
        output = keras.ops.convert_to_numpy(converter(image))
        self.assertAllClose(output[0, 0], expected, atol=1e-5)

    def test_image_converter_config_without_normalization(self):
        preset_dir = self.get_temp_dir()
        with open(
            os.path.join(preset_dir, "preprocessor_config.json"), "w"
        ) as f:
            json.dump({**MIT_B0_PREPROCESSOR_CONFIG, "do_normalize": False}, f)
        config = convert_mit.load_image_converter_config(
            preset_dir, MIT_B0_CONFIG
        )
        self.assertAllClose(config["scale"], 1.0 / 255.0)
        self.assertIsNone(config["offset"])

    def test_image_converter_config_missing_file(self):
        preset_dir = self.get_temp_dir()
        self.assertIsNone(
            convert_mit.load_image_converter_config(preset_dir, MIT_B0_CONFIG)
        )

    @pytest.mark.extra_large
    def test_convert_preset(self):
        backbone = MiTBackbone.from_preset(
            "hf://nvidia/segformer-b0-finetuned-ade-512-512",
            image_shape=(512, 512, 3),
        )
        output = backbone.predict(np.ones((1, 512, 512, 3), dtype="float32"))
        self.assertEqual(output.shape, (1, 16, 16, 256))


class MiTConverterNumericsTest(TestCase):
    """Compare converted tiny random checkpoints against `transformers`."""

    def setUp(self):
        self.torch = pytest.importorskip("torch")
        self.transformers = pytest.importorskip("transformers")
        self.hf_config = self.transformers.SegformerConfig(
            image_size=64,
            hidden_sizes=[16, 32, 48, 64],
            depths=[1, 2, 2, 1],
            num_attention_heads=[1, 2, 3, 4],
            sr_ratios=[8, 4, 2, 1],
            decoder_hidden_size=32,
            num_labels=7,
        )
        self.images = (
            np.random.default_rng(0)
            .uniform(-1.0, 1.0, size=(2, 64, 64, 3))
            .astype("float32")
        )

    def _save_hf_model(self, hf_cls):
        self.torch.manual_seed(0)
        hf_model = hf_cls(self.hf_config).eval()
        # The default initialization gives near-constant outputs. Use larger
        # weights so that the comparison is meaningful.
        with self.torch.no_grad():
            for name, param in hf_model.named_parameters():
                if param.ndim > 1:
                    param.normal_(0.0, 0.2)
                elif "norm" in name and name.endswith("weight"):
                    param.uniform_(0.5, 1.5)
                else:
                    param.normal_(0.0, 0.1)
        preset_dir = self.get_temp_dir()
        hf_model.save_pretrained(preset_dir)
        return hf_model, preset_dir

    def _hf_forward(self, hf_model):
        torch = self.torch
        pixel_values = torch.tensor(self.images).permute(0, 3, 1, 2)
        with torch.no_grad():
            outputs = hf_model(pixel_values, output_hidden_states=True)
        hidden_states = [
            h.permute(0, 2, 3, 1).numpy() for h in outputs.hidden_states
        ]
        return hidden_states, outputs.logits.numpy()

    def _atol(self):
        # `MiTBackbone`'s MixFFN uses the tanh approximation of GELU while
        # SegFormer uses the exact GELU, which accounts for differences of
        # ~1e-3 with these unit-scale random weights. Errors in the weight
        # mapping give differences of order one. GPUs may also run float32
        # matmuls in reduced precision.
        return 2e-2 if running_on_gpu() else 5e-3

    def test_classifier_matches_hf(self):
        hf_model, preset_dir = self._save_hf_model(
            self.transformers.SegformerForImageClassification
        )
        classifier = MiTImageClassifier.from_preset(preset_dir)
        self.assertEqual(classifier.output_dense.units, 7)

        # Parameter counts.
        hf_backbone_params = sum(
            p.numel()
            for name, p in hf_model.named_parameters()
            if not name.startswith("classifier")
        )
        self.assertEqual(classifier.backbone.count_params(), hf_backbone_params)

        # Every pyramid level and the logits match.
        hf_hidden_states, hf_logits = self._hf_forward(hf_model)
        backbone = classifier.backbone
        for i, hf_hidden in enumerate(hf_hidden_states):
            level = keras.Model(
                backbone.input, backbone.pyramid_outputs[f"P{i + 1}"]
            )
            keras_hidden = keras.ops.convert_to_numpy(level(self.images))
            self.assertEqual(keras_hidden.shape, hf_hidden.shape)
            self.assertAllClose(keras_hidden, hf_hidden, atol=self._atol())
        keras_logits = keras.ops.convert_to_numpy(classifier(self.images))
        self.assertAllClose(keras_logits, hf_logits, atol=self._atol())
        # The comparison must not be trivially satisfied.
        self.assertGreater(np.std(hf_logits), 0.1)

    def test_weights_are_copied_exactly(self):
        safetensors = pytest.importorskip("safetensors")
        _, preset_dir = self._save_hf_model(
            self.transformers.SegformerForImageClassification
        )
        classifier = MiTImageClassifier.from_preset(preset_dir)
        backbone = classifier.backbone
        # Read the checkpoint file the converter reads. `transformers>=5`
        # renames the modules in memory but saves the original key names.
        path = os.path.join(preset_dir, "model.safetensors")
        with safetensors.safe_open(path, framework="np") as f:
            state = {key: f.get_tensor(key) for key in f.keys()}

        def keras_value(variable):
            return keras.ops.convert_to_numpy(variable)

        prefix = "segformer.encoder"
        patch_embedding = backbone.get_layer("patch_and_embed_1")
        self.assertAllEqual(
            keras_value(patch_embedding.proj.kernel),
            state[f"{prefix}.patch_embeddings.1.proj.weight"].transpose(
                2, 3, 1, 0
            ),
        )
        block = backbone.get_layer("hierarchical_encoder_2_1")
        block_prefix = f"{prefix}.block.2.1"
        self.assertAllEqual(
            keras_value(block.attn.k.kernel),
            state[f"{block_prefix}.attention.self.key.weight"].T,
        )
        self.assertAllEqual(
            keras_value(block.attn.sr.kernel),
            state[f"{block_prefix}.attention.self.sr.weight"].transpose(
                2, 3, 1, 0
            ),
        )
        self.assertAllEqual(
            keras_value(block.mlp.dwconv.kernel),
            state[f"{block_prefix}.mlp.dwconv.dwconv.weight"].transpose(
                2, 3, 0, 1
            ),
        )
        self.assertAllEqual(
            keras_value(block.norm2.gamma),
            state[f"{block_prefix}.layer_norm_2.weight"],
        )
        stage_norms = [
            layer
            for layer in backbone.layers
            if isinstance(layer, keras.layers.LayerNormalization)
        ]
        for i, norm in enumerate(stage_norms):
            self.assertAllEqual(
                keras_value(norm.beta), state[f"{prefix}.layer_norm.{i}.bias"]
            )
        self.assertAllEqual(
            keras_value(classifier.output_dense.kernel),
            state["classifier.weight"].T,
        )

    def test_class_detection(self):
        _, preset_dir = self._save_hf_model(
            self.transformers.SegformerForImageClassification
        )
        model = ImageClassifier.from_preset(preset_dir, load_weights=False)
        self.assertIsInstance(model, MiTImageClassifier)
        model = Backbone.from_preset(preset_dir, load_weights=False)
        self.assertIsInstance(model, MiTBackbone)

    def test_image_shape_override(self):
        _, preset_dir = self._save_hf_model(
            self.transformers.SegformerForImageClassification
        )
        backbone = MiTBackbone.from_preset(
            preset_dir, image_shape=(128, 128, 3)
        )
        self.assertEqual(backbone.image_shape, (128, 128, 3))
        self.assertEqual(backbone.output_shape, (None, 4, 4, 64))

    def test_preprocessor_from_preset(self):
        _, preset_dir = self._save_hf_model(
            self.transformers.SegformerForImageClassification
        )
        with open(
            os.path.join(preset_dir, "preprocessor_config.json"), "w"
        ) as f:
            json.dump(MIT_B0_PREPROCESSOR_CONFIG, f)
        classifier = MiTImageClassifier.from_preset(preset_dir)
        image_converter = classifier.preprocessor.image_converter
        self.assertIsInstance(image_converter, MiTImageConverter)
        self.assertEqual(tuple(image_converter.image_size), (64, 64))
        # End to end: raw images of another size are resized and normalized.
        images = np.random.uniform(0, 255, size=(1, 100, 100, 3))
        predictions = classifier.predict(images.astype("float32"))
        self.assertEqual(predictions.shape, (1, 7))

    def test_semantic_segmentation_checkpoint_loads_encoder(self):
        hf_model, preset_dir = self._save_hf_model(
            self.transformers.SegformerForSemanticSegmentation
        )
        backbone = MiTBackbone.from_preset(preset_dir)
        torch = self.torch
        pixel_values = torch.tensor(self.images).permute(0, 3, 1, 2)
        with torch.no_grad():
            hf_hidden = hf_model.segformer(pixel_values).last_hidden_state
        hf_hidden = hf_hidden.permute(0, 2, 3, 1).numpy()
        keras_hidden = keras.ops.convert_to_numpy(backbone(self.images))
        self.assertAllClose(keras_hidden, hf_hidden, atol=self._atol())
        # A classifier with a new head can be built from the encoder.
        classifier = MiTImageClassifier.from_preset(preset_dir, num_classes=3)
        self.assertEqual(classifier.output_dense.units, 3)
