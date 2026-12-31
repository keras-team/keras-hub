import keras
import numpy as np
import pytest

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.image_classifier import ImageClassifier
from keras_hub.src.models.vit.vit_backbone import ViTBackbone
from keras_hub.src.models.vit.vit_image_classifier import ViTImageClassifier
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_vit


@pytest.mark.skipif(
    keras.backend.backend() == "tensorflow",
    reason="TensorFlow GPU CI OOM (ResourceExhaustedError)",
)
class TestViTConverter(TestCase):
    def test_convert_backbone_config_layer_norm_eps(self):
        config = convert_vit.convert_backbone_config(
            {
                "image_size": 16,
                "patch_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "hidden_size": 8,
                "intermediate_size": 16,
                "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0,
                "qkv_bias": True,
                "layer_norm_eps": 1e-12,
            }
        )
        self.assertEqual(config["layer_norm_epsilon"], 1e-12)

    @pytest.mark.extra_large
    def test_convert_preset(self):
        model = ViTImageClassifier.from_preset(
            "hf://google/vit-base-patch16-224"
        )
        output = model.predict(
            {"images": np.ones((1, 224, 224, 3), dtype="float32")}
        )
        self.assertEqual(output.shape, (1, 1000))

    @pytest.mark.extra_large
    def test_class_detection(self):
        model = ImageClassifier.from_preset(
            "hf://google/vit-base-patch16-224",
            load_weights=False,
        )
        self.assertIsInstance(model, ViTImageClassifier)
        model = Backbone.from_preset(
            "hf://google/vit-base-patch16-224",
            load_weights=False,
        )
        self.assertIsInstance(model, ViTBackbone)
