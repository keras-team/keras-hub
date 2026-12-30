import numpy as np
import pytest

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.phi3.phi3_backbone import Phi3Backbone
from keras_hub.src.models.phi3.phi3_causal_lm import Phi3CausalLM
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_phi3

HF_MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
HF_PRESET = f"hf://{HF_MODEL_ID}"


class TestPhi3Converter(TestCase):
    @pytest.mark.extra_large
    def test_convert_tiny_preset(self):
        model = Phi3CausalLM.from_preset(HF_PRESET)
        self.assertEqual(
            model.preprocessor.tokenizer.token_to_id("<|user|>"), 32010
        )
        prompt = "What is your favorite condiment?"
        model.generate([prompt], max_length=15)

    @pytest.mark.large
    def test_class_detection(self):
        model = CausalLM.from_preset(HF_PRESET, load_weights=False)
        self.assertIsInstance(model, Phi3CausalLM)
        model = Backbone.from_preset(HF_PRESET, load_weights=False)
        self.assertIsInstance(model, Phi3Backbone)

    @pytest.mark.extra_large
    def test_backbone_and_logits_match_hf(self):
        import torch
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL_ID, torch_dtype=torch.float32
        )
        hf_model.eval()
        keras_model = Phi3CausalLM.from_preset(HF_PRESET)
        backbone = keras_model.backbone

        rng = np.random.default_rng(0)
        token_ids = rng.integers(
            0, hf_model.config.vocab_size, size=(2, 8), dtype=np.int32
        )
        padding_mask = np.ones_like(token_ids)
        hf_inputs = {
            "input_ids": torch.from_numpy(token_ids.astype(np.int64)),
            "attention_mask": torch.from_numpy(padding_mask.astype(np.int64)),
        }
        with torch.no_grad():
            hf_logits = hf_model(**hf_inputs).logits.numpy()
            hf_hidden_states = hf_model.model(
                **hf_inputs
            ).last_hidden_state.numpy()

        keras_hidden_states = np.asarray(
            backbone({"token_ids": token_ids, "padding_mask": padding_mask})
        )
        keras_logits = np.asarray(
            backbone.token_embedding(keras_hidden_states, reverse=True)
        )

        self.assertAllClose(
            hf_hidden_states, keras_hidden_states, atol=1e-4, rtol=1e-4
        )
        self.assertAllClose(hf_logits, keras_logits, atol=1e-4, rtol=1e-4)

    def test_convert_backbone_config(self):
        transformers_config = {
            "vocab_size": 100,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "hidden_size": 32,
            "intermediate_size": 48,
            "attention_dropout": 0.0,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 4096,
            "original_max_position_embeddings": 4096,
            "rope_theta": 10000.0,
            "rope_scaling": None,
            "sliding_window": 2047,
        }
        keras_config = convert_phi3.convert_backbone_config(transformers_config)
        self.assertEqual(keras_config["rope_max_wavelength"], 10000.0)
        self.assertEqual(keras_config["max_sequence_length"], 4096)
        self.assertEqual(keras_config["pretraining_sequence_length"], 4096)
        self.assertEqual(keras_config["sliding_window"], 2047)
        self.assertNotIn("rope_scaling_type", keras_config)
        self.assertEqual(keras_config["num_query_heads"], 4)
        self.assertEqual(keras_config["num_key_value_heads"], 2)
        self.assertEqual(keras_config["layer_norm_epsilon"], 1e-5)

        transformers_config.update(
            {
                "max_position_embeddings": 131072,
                "rope_scaling": {
                    "type": "su",
                    "short_factor": [1.05, 1.05],
                    "long_factor": [1.0299, 1.0499],
                },
                "sliding_window": 262144,
            }
        )
        keras_config = convert_phi3.convert_backbone_config(transformers_config)
        self.assertEqual(keras_config["sliding_window"], 262144)
        self.assertEqual(keras_config["rope_scaling_type"], "su")
        self.assertEqual(
            keras_config["rope_scaling_short_factor"], [1.05, 1.05]
        )
        self.assertEqual(
            keras_config["rope_scaling_long_factor"], [1.0299, 1.0499]
        )
        self.assertEqual(keras_config["pretraining_sequence_length"], 4096)

        transformers_config.pop("rope_scaling")
        transformers_config.pop("rope_theta")
        transformers_config["rope_parameters"] = {
            "rope_theta": 20000.0,
            "rope_type": "longrope",
            "short_factor": [1.05, 1.05],
            "long_factor": [1.0299, 1.0499],
        }
        keras_config = convert_phi3.convert_backbone_config(transformers_config)
        self.assertEqual(keras_config["rope_max_wavelength"], 20000.0)
        self.assertEqual(keras_config["rope_scaling_type"], "su")
        self.assertEqual(
            keras_config["rope_scaling_short_factor"], [1.05, 1.05]
        )
        self.assertEqual(
            keras_config["rope_scaling_long_factor"], [1.0299, 1.0499]
        )
