import tempfile

import numpy as np
import pytest

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.llama3.llama3_backbone import Llama3Backbone
from keras_hub.src.models.llama3.llama3_causal_lm import Llama3CausalLM
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_llama3


class TestTask(TestCase):
    @pytest.mark.extra_large
    def test_convert_tiny_preset(self):
        model = Llama3CausalLM.from_preset("hf://ariG23498/tiny-llama3-test")
        prompt = "What is your favorite condiment?"
        model.generate([prompt], max_length=15)

    @pytest.mark.large
    def test_class_detection(self):
        model = CausalLM.from_preset(
            "hf://ariG23498/tiny-llama3-test",
            load_weights=False,
        )
        self.assertIsInstance(model, Llama3CausalLM)
        model = Backbone.from_preset(
            "hf://ariG23498/tiny-llama3-test",
            load_weights=False,
        )
        self.assertIsInstance(model, Llama3Backbone)

    def test_convert_backbone_config_rope_theta(self):
        # transformers < 5 format
        transformers_config = {
            "vocab_size": 100,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_key_value_heads": 2,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
        }
        keras_config = convert_llama3.convert_backbone_config(
            transformers_config
        )
        self.assertEqual(keras_config["rope_max_wavelength"], 10000.0)

        # transformers >= 5 format
        transformers_config = {
            "vocab_size": 100,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_key_value_heads": 2,
            "rope_parameters": {"rope_theta": 20000.0},
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
        }
        keras_config = convert_llama3.convert_backbone_config(
            transformers_config
        )
        self.assertEqual(keras_config["rope_max_wavelength"], 20000.0)

    def test_convert_backbone_config_rms_norm_eps(self):
        transformers_config = {
            "vocab_size": 100,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_key_value_heads": 2,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-2,
            "tie_word_embeddings": True,
        }
        keras_config = convert_llama3.convert_backbone_config(
            transformers_config
        )
        self.assertEqual(keras_config["layer_norm_epsilon"], 1e-2)

        # Falls back to the Keras default when the field is missing.
        del transformers_config["rms_norm_eps"]
        keras_config = convert_llama3.convert_backbone_config(
            transformers_config
        )
        self.assertEqual(keras_config["layer_norm_epsilon"], 1e-6)

    @pytest.mark.large
    def test_hf_numerics_with_large_rms_norm_eps(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        config = transformers.LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rms_norm_eps=1e-2,
            tie_word_embeddings=False,
        )
        torch.manual_seed(0)
        hf_model = transformers.LlamaForCausalLM(config).eval()

        input_ids = np.array([[1, 5, 9, 12, 3, 7]], dtype="int32")
        with torch.no_grad():
            hf_hidden = (
                hf_model.model(torch.tensor(input_ids, dtype=torch.long))
                .last_hidden_state.detach()
                .numpy()
            )

        with tempfile.TemporaryDirectory() as preset_dir:
            hf_model.save_pretrained(preset_dir)
            backbone = Llama3Backbone.from_preset(preset_dir)

        self.assertEqual(backbone.layer_norm_epsilon, 1e-2)
        keras_hidden = backbone.predict(
            {
                "token_ids": input_ids,
                "padding_mask": np.ones_like(input_ids),
            },
            verbose=0,
        )
        self.assertAllClose(keras_hidden, hf_hidden, atol=1e-4, rtol=1e-4)
