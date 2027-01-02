import os

import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.image_classifier import ImageClassifier
from keras_hub.src.models.vit.vit_backbone import ViTBackbone
from keras_hub.src.models.vit.vit_image_classifier import ViTImageClassifier
from keras_hub.src.tests.test_case import TestCase


@pytest.mark.skipif(
    keras.backend.backend() == "tensorflow",
    reason="TensorFlow GPU CI OOM (ResourceExhaustedError)",
)
class TestViTConverter(TestCase):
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

    def test_convert_prefixed_and_unprefixed_vit_checkpoints(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        config = transformers.ViTConfig(
            image_size=32,
            patch_size=8,
            num_hidden_layers=2,
            num_attention_heads=2,
            hidden_size=16,
            intermediate_size=32,
            num_labels=3,
        )
        rng = np.random.default_rng(0)
        pixel_values = rng.uniform(0, 1, size=(1, 32, 32, 3)).astype("float32")
        pt_pixels = torch.from_numpy(np.transpose(pixel_values, (0, 3, 1, 2)))

        # Unprefixed ViTModel checkpoint (e.g. vit-base-patch16-224-in21k).
        vit_model = transformers.ViTModel(config).eval()
        vit_dir = os.path.join(self.get_temp_dir(), "vit_model")
        vit_model.save_pretrained(vit_dir, safe_serialization=True)
        keras_backbone = ViTBackbone.from_preset(vit_dir)
        with torch.no_grad():
            hf_out = vit_model(pt_pixels).last_hidden_state.numpy()
        keras_out = ops.convert_to_numpy(keras_backbone(pixel_values))
        self.assertAllClose(hf_out, keras_out, atol=5e-3, rtol=5e-3)

        # Prefixed ViTForImageClassification checkpoint.
        cls_model = transformers.ViTForImageClassification(config).eval()
        cls_dir = os.path.join(self.get_temp_dir(), "vit_cls")
        cls_model.save_pretrained(cls_dir, safe_serialization=True)
        keras_cls = ViTImageClassifier.from_preset(cls_dir)
        with torch.no_grad():
            hf_logits = cls_model(pt_pixels).logits.numpy()
        keras_logits = ops.convert_to_numpy(keras_cls(pixel_values))
        self.assertAllClose(hf_logits, keras_logits, atol=5e-3, rtol=5e-3)
