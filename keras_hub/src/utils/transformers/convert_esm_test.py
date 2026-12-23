import json
import os

import numpy as np
import pytest
from absl.testing import parameterized
from safetensors.numpy import save_file

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.esm.esm_backbone import ESMBackbone
from keras_hub.src.models.esm.esm_masked_plm import ESMMaskedPLM
from keras_hub.src.tests.test_case import TestCase


class TestESMConverter(TestCase):
    @parameterized.named_parameters(("tied", True), ("untied", False))
    def test_masked_lm_head(self, tied):
        # A zero-layer preset isolates the prediction head from the encoder.
        preset = self.get_temp_dir()
        config = {
            "model_type": "esm",
            "architectures": ["EsmForMaskedLM"],
            "vocab_size": 6,
            "num_hidden_layers": 0,
            "num_attention_heads": 1,
            "hidden_size": 4,
            "intermediate_size": 8,
            "hidden_dropout_prob": 0.0,
            "position_embedding_type": "rotary",
            "pad_token_id": 1,
            "tie_word_embeddings": tied,
        }
        with open(os.path.join(preset, "config.json"), "w") as f:
            json.dump(config, f)

        rng = np.random.default_rng(42)

        def weight(*shape):
            return rng.standard_normal(shape).astype("float32")

        embeddings = weight(6, 4)
        weights = {
            "esm.embeddings.word_embeddings.weight": embeddings,
            "esm.encoder.emb_layer_norm_after.weight": weight(4),
            "esm.encoder.emb_layer_norm_after.bias": weight(4),
            "lm_head.dense.weight": weight(4, 4),
            "lm_head.dense.bias": weight(4),
            "lm_head.layer_norm.weight": weight(4),
            "lm_head.layer_norm.bias": weight(4),
            "lm_head.bias": weight(6),
        }
        decoder = embeddings if tied else weight(6, 4)
        if not tied:
            weights["lm_head.decoder.weight"] = decoder
        save_file(weights, os.path.join(preset, "model.safetensors"))

        model = ESMMaskedPLM.from_preset(preset, preprocessor=None)
        head = model.masked_lm_head
        dense = head._intermediate_dense
        norm = head._intermediate_layer_norm
        self.assertAllClose(dense.kernel, weights["lm_head.dense.weight"].T)
        self.assertAllClose(dense.bias, weights["lm_head.dense.bias"])
        self.assertAllClose(norm.gamma, weights["lm_head.layer_norm.weight"])
        self.assertAllClose(norm.beta, weights["lm_head.layer_norm.bias"])
        self.assertAllClose(head._kernel, decoder.T)
        self.assertAllClose(head._bias, weights["lm_head.bias"])

    @pytest.mark.extra_large
    def test_convert_tiny_preset(self):
        model = ESMBackbone.from_preset("hf://facebook/esm2_t6_8M_UR50D")
        input_data = {"token_ids": np.ones((1, 10), dtype="int32")}
        output = model.predict(input_data)
        self.assertEqual(output.shape[:2], (1, 10))

    @pytest.mark.large
    def test_class_detection(self):
        model = Backbone.from_preset(
            "hf://facebook/esm2_t6_8M_UR50D",
            load_weights=False,
        )
        self.assertIsInstance(model, ESMBackbone)
