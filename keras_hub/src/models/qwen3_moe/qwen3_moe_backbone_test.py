import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.qwen3_moe.qwen3_moe_backbone import Qwen3MoeBackbone
from keras_hub.src.models.qwen3_moe.qwen3_moe_decoder import (
    Qwen3MoeTransformerDecoder,
)
from keras_hub.src.models.qwen3_moe.qwen3_moe_decoder import (
    compute_load_balancing_loss,
)
from keras_hub.src.tests.test_case import TestCase


class Qwen3MoeBackboneTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "vocabulary_size": 20,
            "num_layers": 2,
            "num_query_heads": 4,
            "num_key_value_heads": 2,
            "hidden_dim": 16,
            "intermediate_dim": 32,
            "head_dim": 2,
            "moe_intermediate_dim": 16,
            "num_experts": 4,
            "top_k": 2,
            "norm_top_k_prob": True,
            "decoder_sparse_step": 1,
            "layer_norm_epsilon": 1e-6,
            "rope_max_wavelength": 10000,
            "rope_scaling_factor": 1.0,
            "dropout": 0.0,
            "sliding_window_size": 4096,
            "router_aux_loss_coefficient": 0.01,
            "tie_word_embeddings": False,
            "mlp_only_layers": [],
            "dtype": "float32",  # Explicitly set dtype to avoid mixed precision
        }
        self.input_data = {
            "token_ids": ops.ones((2, 7), dtype="int32"),
            "padding_mask": ops.ones((2, 7), dtype="int32"),
        }

    def test_router_softmax_uses_float32(self):
        # HF computes the router softmax in float32 even in bf16 models:
        # bf16 rounding of the router probabilities otherwise flips the
        # discrete expert selection and diverges the whole mixture.
        kwargs = dict(self.init_kwargs)
        kwargs["dtype"] = "bfloat16"
        backbone = Qwen3MoeBackbone(**kwargs)
        seen = []
        original = ops.softmax

        def spy(x, axis=-1):
            seen.append(keras.backend.standardize_dtype(x.dtype))
            return original(x, axis=axis)

        keras.ops.softmax = spy
        try:
            backbone(self.input_data)
        finally:
            keras.ops.softmax = original
        self.assertTrue(len(seen) > 0)
        self.assertEqual(set(seen), {"float32"})

    def test_load_balancing_loss_uses_float32(self):
        rng = np.random.RandomState(0)
        logits = ops.convert_to_tensor(
            rng.normal(size=(8, 4)).astype("float32")
        )
        logits = ops.cast(logits, "bfloat16")
        loss = compute_load_balancing_loss(logits, 4, 2)
        expected = compute_load_balancing_loss(
            ops.cast(logits, "float32"), 4, 2
        )
        self.assertAllClose(loss, expected, atol=0.0, rtol=0.0)

    def test_decoder_wires_config_to_sublayers(self):
        decoder = Qwen3MoeTransformerDecoder(
            intermediate_dim=32,
            num_query_heads=4,
            num_key_value_heads=2,
            moe_intermediate_dim=16,
            num_experts=4,
            top_k=2,
            norm_top_k_prob=True,
            is_sparse_mlp=True,
            head_dim=4,
            activation="gelu",
            layer_norm_epsilon=1e-3,
        )
        decoder.build((None, None, 16))
        self.assertEqual(
            keras.activations.serialize(decoder.mlp.expert_bank.activation),
            "gelu",
        )
        self.assertEqual(decoder._self_attention_layer.layer_norm_epsilon, 1e-3)

        dense = Qwen3MoeTransformerDecoder(
            intermediate_dim=32,
            num_query_heads=4,
            num_key_value_heads=2,
            moe_intermediate_dim=16,
            num_experts=4,
            top_k=2,
            norm_top_k_prob=True,
            is_sparse_mlp=False,
            head_dim=4,
            activation="gelu",
            kernel_initializer="zeros",
        )
        dense.build((None, None, 16))
        self.assertEqual(dense.mlp.activation_fn, "gelu")
        self.assertIsInstance(
            dense.mlp.kernel_initializer, keras.initializers.Zeros
        )

    def test_expert_activation_uses_float32(self):
        # torch computes the activation in float32 internally even for bf16
        # inputs, so the experts cast like the dense mlp does.
        kwargs = dict(self.init_kwargs)
        kwargs["dtype"] = "bfloat16"
        backbone = Qwen3MoeBackbone(**kwargs)
        seen = []
        for layer in backbone._flatten_layers(include_self=False):
            expert_bank = getattr(layer, "expert_bank", None)
            if expert_bank is None:
                continue
            activation = expert_bank.activation

            def spy(x, activation=activation):
                seen.append(keras.backend.standardize_dtype(x.dtype))
                return activation(x)

            expert_bank.activation = spy
        backbone(self.input_data)
        self.assertTrue(len(seen) > 0)
        self.assertEqual(set(seen), {"float32"})

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=Qwen3MoeBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, 7, 16),
            run_quantization_check=False,
        )

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=Qwen3MoeBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def test_architecture_characteristics(self):
        model = Qwen3MoeBackbone(**self.init_kwargs)
        expected_params = 7768
        self.assertEqual(model.count_params(), expected_params)
        expected_layers = 6
        self.assertEqual(len(model.layers), expected_layers)

    def test_auxiliary_loss(self):
        model = Qwen3MoeBackbone(**self.init_kwargs)
        _ = model(self.input_data, training=True)
        self.assertTrue(
            len(model.losses) > 0, "Auxiliary losses should be present"
        )
        for loss in model.losses:
            self.assertGreater(loss, 0.0, "Auxiliary loss should be positive")
