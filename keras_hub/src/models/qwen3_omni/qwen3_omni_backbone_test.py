import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
    Qwen3ASRAudioEncoder,
)
from keras_hub.src.models.qwen3_asr.qwen3_asr_audio_encoder import (
    Qwen3ASRMultiModalProjector,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_decoder import (
    Qwen3OmniTransformerDecoder,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


def _atol():
    # GPUs run float32 matmuls in TF32, and batched and single-sample
    # passes take different kernels. A100 runs reach 2.5e-3.
    return 5e-3 if running_on_gpu() else 1e-5


TEXT_KWARGS = {
    "vocabulary_size": 10,
    "num_layers": 4,
    "num_query_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "hidden_dim": 16,
    "intermediate_dim": 32,
    "moe_intermediate_dim": 16,
    "num_experts": 4,
    "top_k": 2,
    "mrope_section": [2, 1, 1],
}


def _vision_encoder():
    return Qwen3VLVisionEncoder(
        depth=3,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        out_hidden_size=16,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=64,
        deepstack_visual_indexes=(1, 2),
    )


def _audio_encoder(pad_to_longest_chunk=True):
    # `n_window=8` chunks the frames by 16, and three stride-2 convs
    # compress each chunk to 2 output rows.
    return Qwen3ASRAudioEncoder(
        num_mel_bins=8,
        num_layers=1,
        num_attention_heads=2,
        intermediate_dim=16,
        d_model=8,
        n_window=8,
        n_window_infer=16,
        downsample_hidden_size=4,
        max_position_embeddings=4,
        pad_to_longest_chunk=pad_to_longest_chunk,
    )


def _audio_projector():
    return Qwen3ASRMultiModalProjector(d_model=8, output_dim=16)


class Qwen3OmniBackboneTest(TestCase):
    def setUp(self):
        self.init_kwargs = dict(TEXT_KWARGS)
        self.input_data = {
            "token_ids": np.arange(10, dtype="int32").reshape(2, 5),
            "padding_mask": np.ones((2, 5), dtype="int32"),
            "position_ids": np.tile(
                np.arange(5, dtype="int32")[:, None], (2, 1, 3)
            ),
        }

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=Qwen3OmniBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, 5, 16),
            # The MoE blocks and the interleaved M-RoPE attention do not
            # support quantization.
            run_quantization_check=False,
        )

    def test_position_ids_default_to_1d(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        explicit = model(self.input_data)
        default_inputs = {
            k: v for k, v in self.input_data.items() if k != "position_ids"
        }
        self.assertAllClose(model(default_inputs), explicit)

    def test_empty_batch(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        output = model({k: v[:0] for k, v in self.input_data.items()})
        self.assertEqual(tuple(output.shape), (0, 5, 16))

    def test_padding_mask_input_is_int32(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        self.assertEqual(model.input["padding_mask"].dtype, "int32")

    def test_position_ids_change_output(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        # Default weights are small enough to make attention near uniform.
        rng = np.random.RandomState(0)
        model.set_weights([rng.randn(*w.shape) for w in model.get_weights()])
        shifted = dict(self.input_data)
        shifted["position_ids"] = self.input_data["position_ids"].copy()
        shifted["position_ids"][:, :, 1] *= 2
        base = ops.convert_to_numpy(model(self.input_data))
        out = ops.convert_to_numpy(model(shifted))
        self.assertGreater(np.abs(base - out).max(), 1e-6)

    def test_num_parameters(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        self.assertEqual(model.count_params(), 19216)

    def test_auxiliary_loss(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        _ = model(self.input_data, training=True)
        self.assertTrue(
            len(model.losses) > 0, "Auxiliary losses should be present"
        )
        for loss in model.losses:
            self.assertGreater(loss, 0.0, "Auxiliary loss should be positive")

    def test_sparse_experts_use_decoder_activation(self):
        decoder = Qwen3OmniTransformerDecoder(
            intermediate_dim=32,
            num_query_heads=4,
            num_key_value_heads=2,
            moe_intermediate_dim=16,
            head_dim=8,
            num_experts=4,
            top_k=2,
            mrope_section=[2, 1, 1],
            activation="gelu",
        )
        decoder.build((None, None, 16))
        self.assertEqual(
            keras.activations.serialize(
                decoder.sparse_moe.expert_bank.activation
            ),
            "gelu",
        )

    def test_sparse_layer_layout_matches_hf_indexing(self):
        # HF marks layer `i` sparse when `(i + 1) % decoder_sparse_step == 0`;
        # the converter ports expert weights with that same indexing, so the
        # backbone architecture must agree or weights land in dense layers.
        kwargs = dict(self.init_kwargs)
        kwargs["num_layers"] = 4
        kwargs["decoder_sparse_step"] = 2
        model = Qwen3OmniBackbone(**kwargs)
        sparse = [layer.is_sparse_mlp for layer in model.transformer_layers]
        # layers 1 and 3 (zero-based) are sparse, 0 and 2 are dense.
        self.assertEqual(sparse, [False, True, False, True])
        # The forward pass exercises the dense FFN of layers 0 and 2.
        output = model(self.input_data)
        self.assertEqual(ops.shape(output), (2, 5, 16))

    def test_mlp_only_layers_stay_dense(self):
        # Every layer is sparse at the default sparse step of one, except
        # the layers listed in `mlp_only_layers`.
        model = Qwen3OmniBackbone(
            **dict(self.init_kwargs, mlp_only_layers=[1, 2])
        )
        sparse = [layer.is_sparse_mlp for layer in model.transformer_layers]
        self.assertEqual(sparse, [True, False, False, True])
        self.assertTrue(hasattr(model.transformer_layers[0], "sparse_moe"))
        self.assertTrue(hasattr(model.transformer_layers[1], "dense_mlp"))
        self.assertTrue(hasattr(model.transformer_layers[2], "dense_mlp"))
        output = model(self.input_data)
        self.assertEqual(ops.shape(output), (2, 5, 16))

    def test_dropout_forward(self):
        model = Qwen3OmniBackbone(**dict(self.init_kwargs, dropout=0.5))
        self.assertAllClose(model(self.input_data), model(self.input_data))
        first = ops.convert_to_numpy(model(self.input_data, training=True))
        second = ops.convert_to_numpy(model(self.input_data, training=True))
        self.assertGreater(np.abs(first - second).max(), 1e-6)

    def test_fit_enters_training_mode(self):
        # With a learning rate of 0, only dropout can change the loss.
        model = Qwen3OmniBackbone(**dict(self.init_kwargs, dropout=0.5))
        y = np.ones((2, 5, 16), dtype="float32")
        model.compile(optimizer=keras.optimizers.SGD(0.0), loss="mse")
        evaluate = model.evaluate(self.input_data, y, verbose=0)
        fit = model.fit(self.input_data, y, epochs=1, verbose=0).history[
            "loss"
        ][0]
        self.assertGreater(abs(evaluate - fit), 1e-6)

    def test_tie_word_embeddings(self):
        untied = Qwen3OmniBackbone(**self.init_kwargs)
        tied = Qwen3OmniBackbone(**self.init_kwargs, tie_word_embeddings=True)
        embedding = tied.token_embedding
        # No separate output projection.
        self.assertEqual(
            untied.count_params() - tied.count_params(),
            embedding.input_dim * embedding.output_dim,
        )
        hidden = tied(self.input_data)
        logits = embedding(hidden, reverse=True)
        expected = ops.matmul(hidden, ops.transpose(embedding.embeddings))
        self.assertAllClose(logits, expected, atol=1e-5)
        restored = Qwen3OmniBackbone.from_config(tied.get_config())
        self.assertTrue(restored.tie_word_embeddings)
        self.assertEqual(restored.count_params(), tied.count_params())

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=Qwen3OmniBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )


class Qwen3OmniMultimodalBackboneTest(TestCase):
    def setUp(self):
        self.vision_encoder = _vision_encoder()
        self.audio_encoder = _audio_encoder()
        self.audio_projector = _audio_projector()
        self.init_kwargs = dict(
            TEXT_KWARGS,
            vision_encoder=self.vision_encoder,
            audio_encoder=self.audio_encoder,
            audio_projector=self.audio_projector,
        )
        self.input_data = self._inputs()

    def _inputs(self, seq_len=10):
        # One 4x4 patch grid merges into 4 vision tokens at positions 2..5,
        # and one 16-frame clip compresses into 2 audio tokens at 6..7.
        rng = np.random.RandomState(0)
        return {
            "token_ids": np.arange(seq_len, dtype="int32")[None, :],
            "padding_mask": np.ones((1, seq_len), dtype="int32"),
            "position_ids": np.tile(
                np.arange(seq_len, dtype="int32")[:, None], (1, 1, 3)
            ),
            "pixel_values": rng.randn(1, 16, 2, 4, 4, 3).astype("float32"),
            "image_grid_thw": np.array([[[1, 4, 4]]], dtype="int32"),
            "vision_indices": np.array([[2, 3, 4, 5]], dtype="int32"),
            "audio_features": rng.randn(1, 16, 8).astype("float32"),
            "audio_lengths": np.array([16], dtype="int32"),
            "audio_indices": np.array([[6, 7]], dtype="int32"),
        }

    def test_backbone_basics(self):
        self.run_backbone_test(
            cls=Qwen3OmniBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(1, 10, 16),
            variable_length_data=[self._inputs(n) for n in (8, 9)],
            # The media towers are built outside the policy under test.
            # `test_mixed_bfloat16_forward` covers mixed precision.
            run_mixed_precision_check=False,
            run_quantization_check=False,
        )

    def test_functional_symbolic_text_inputs(self):
        backbone = Qwen3OmniBackbone(**self.init_kwargs)
        data = {
            "token_ids": np.arange(10, dtype="int32").reshape(2, 5),
            "padding_mask": np.ones((2, 5), dtype="int32"),
        }
        # Unknown and known sequence lengths, with an unknown batch size.
        for seq_len in (None, 5):
            inputs = {
                "token_ids": keras.Input((seq_len,), dtype="int32"),
                "padding_mask": keras.Input((seq_len,), dtype="int32"),
            }
            model = keras.Model(inputs, backbone(inputs))
            self.assertEqual(model.output.shape, (None, seq_len, 16))
            self.assertAllClose(model(data), backbone(data))

    def test_mixed_bfloat16_forward(self):
        previous = keras.mixed_precision.global_policy()
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
        try:
            # The vision tower runs in float32 by default, whatever the
            # global policy, or in the dtype it is given.
            for vision_dtype, vision_compute_dtype in [
                (None, "float32"),
                ("mixed_bfloat16", "bfloat16"),
            ]:
                config = self.vision_encoder.get_config()
                config["dtype"] = vision_dtype
                vision_encoder = Qwen3VLVisionEncoder.from_config(config)
                for layer in (
                    vision_encoder,
                    vision_encoder.get_layer("blocks_0"),
                ):
                    self.assertEqual(layer.compute_dtype, vision_compute_dtype)
                backbone = Qwen3OmniBackbone(
                    **dict(self.init_kwargs, vision_encoder=vision_encoder)
                )
                self.assertEqual(backbone.compute_dtype, "bfloat16")
                output = backbone(self.input_data)
                self.assertDTypeEqual(output, "bfloat16")
                output = ops.convert_to_numpy(ops.cast(output, "float32"))
                self.assertTrue(np.all(np.isfinite(output)))
        finally:
            keras.mixed_precision.set_global_policy(previous)

    def test_single_frame_pixels_match_repeated_frames(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        still = dict(self.input_data)
        still["pixel_values"] = self.input_data["pixel_values"][:, :, :1]
        repeated = dict(self.input_data)
        repeated["pixel_values"] = np.repeat(still["pixel_values"], 2, axis=2)
        # A still frame sums the patch kernel over time before the matmul.
        self.assertAllClose(model(still), model(repeated), atol=_atol())

    def test_bfloat16_preset_reloads_in_float32(self):
        vision_encoder = Qwen3VLVisionEncoder(
            **self.vision_encoder.get_config() | {"dtype": "bfloat16"}
        )
        model = Qwen3OmniBackbone(
            **dict(self.init_kwargs, vision_encoder=vision_encoder),
            dtype="bfloat16",
        )
        preset_dir = self.get_temp_dir()
        model.save_to_preset(preset_dir)
        revived = Qwen3OmniBackbone.from_preset(preset_dir, dtype="float32")
        self.assertEqual(revived.dtype_policy.name, "float32")
        self.assertEqual(revived.vision_encoder.dtype_policy.name, "float32")
        self.assertEqual(revived.audio_encoder.dtype_policy.name, "float32")

    def test_audio_inputs_keep_output_shape(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        keys = (
            "token_ids",
            "padding_mask",
            "position_ids",
            "audio_features",
            "audio_lengths",
            "audio_indices",
        )
        output = model({k: self.input_data[k] for k in keys})
        self.assertEqual(ops.shape(output), (1, 10, 16))
        # Causal attention keeps the positions before audio tokens
        # identical to the text-only call; the audio tokens and
        # the positions attending to them move.
        text_output = model({k: self.input_data[k] for k in keys[:3]})
        self.assertAllClose(output[:, :6], text_output[:, :6], atol=_atol())
        difference = np.abs(
            ops.convert_to_numpy(output[:, 6:])
            - ops.convert_to_numpy(text_output[:, 6:])
        )
        self.assertGreater(difference.max(), 1e-6)

    def test_vision_inputs_keep_output_shape(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        keys = (
            "token_ids",
            "padding_mask",
            "position_ids",
            "pixel_values",
            "image_grid_thw",
            "vision_indices",
        )
        output = model({k: self.input_data[k] for k in keys})
        self.assertEqual(ops.shape(output), (1, 10, 16))
        output = ops.convert_to_numpy(output)
        self.assertTrue(np.all(np.isfinite(output)))

    def test_vision_and_audio_inputs_keep_output_shape(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        output = model(self.input_data)
        self.assertEqual(ops.shape(output), (1, 10, 16))

    def test_vision_inputs_change_output(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        other = dict(self.input_data)
        other["pixel_values"] = self.input_data["pixel_values"] + 1.0
        base = ops.convert_to_numpy(model(self.input_data))
        out = ops.convert_to_numpy(model(other))
        self.assertGreater(np.abs(base - out).max(), 1e-6)

    def test_audio_inputs_change_output(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        other = dict(self.input_data)
        other["audio_features"] = self.input_data["audio_features"] + 1.0
        base = ops.convert_to_numpy(model(self.input_data))
        out = ops.convert_to_numpy(model(other))
        self.assertGreater(np.abs(base - out).max(), 1e-6)

    def test_text_only_call_matches_zero_size_media(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        text_inputs = {
            k: self.input_data[k] for k in ("token_ids", "padding_mask")
        }
        zero_inputs = dict(text_inputs)
        zero_inputs["pixel_values"] = np.zeros(
            (1, 0, 2, 4, 4, 3), dtype="float32"
        )
        zero_inputs["image_grid_thw"] = np.zeros((1, 0, 3), dtype="int32")
        zero_inputs["vision_indices"] = np.zeros((1, 0), dtype="int32")
        # `audio_features` and `audio_lengths` are flattened across the
        # batch, so they have no leading batch dimension.
        zero_inputs["audio_features"] = np.zeros((0, 0, 8), dtype="float32")
        zero_inputs["audio_lengths"] = np.zeros((0,), dtype="int32")
        zero_inputs["audio_indices"] = np.zeros((1, 0), dtype="int32")
        self.assertAllClose(model(text_inputs), model(zero_inputs))

    def test_text_only_predict_on_multimodal_backbone(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        text_inputs = {
            k: self.input_data[k] for k in ("token_ids", "padding_mask")
        }
        self.assertAllClose(
            model.predict(text_inputs, verbose=0),
            model(text_inputs),
            atol=_atol(),
        )

    def test_partial_vision_inputs_raise(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        inputs = dict(self.input_data)
        del inputs["vision_indices"]
        with self.assertRaisesRegex(ValueError, "vision_indices"):
            model(inputs)

    def test_partial_audio_inputs_raise(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        inputs = dict(self.input_data)
        del inputs["audio_lengths"]
        with self.assertRaisesRegex(ValueError, "audio_lengths"):
            model(inputs)

    def test_batch_matches_single_samples(self):
        # Media indices are positions within each sample, so a batch gives
        # the same result as each of its samples on its own.
        model = Qwen3OmniBackbone(**self.init_kwargs)
        other = dict(self.input_data)
        other["pixel_values"] = self.input_data["pixel_values"] + 1.0
        other["audio_features"] = self.input_data["audio_features"] + 1.0
        batch = {
            k: np.concatenate([self.input_data[k], other[k]])
            for k in self.input_data
        }
        output = ops.convert_to_numpy(model(batch))
        self.assertAllClose(output[:1], model(self.input_data), atol=_atol())
        self.assertAllClose(output[1:], model(other), atol=_atol())

    def test_deepstack_depends_on_vision_indices(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        moved = dict(self.input_data)
        moved["vision_indices"] = np.array([[3, 4, 5, 6]], dtype="int32")
        base = ops.convert_to_numpy(model(self.input_data))
        out = ops.convert_to_numpy(model(moved))
        self.assertGreater(np.abs(base - out).max(), 1e-6)

    def test_config_roundtrip(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        clone = Qwen3OmniBackbone.from_config(model.get_config())
        self.assertEqual(
            clone.vision_encoder.deepstack_visual_indexes,
            self.vision_encoder.deepstack_visual_indexes,
        )
        self.assertEqual(clone.audio_encoder.num_mel_bins, 8)
        self.assertEqual(clone.audio_projector.output_dim, 16)
        self.assertEqual(clone.mrope_section, [2, 1, 1])
        # The recreated backbone has the nested towers and gives the same
        # output for the same input once the weights are copied.
        self.assertEqual(clone.count_params(), model.count_params())
        clone.set_weights(model.get_weights())
        self.assertAllClose(clone(self.input_data), model(self.input_data))

    def test_mismatched_vision_width(self):
        with self.assertRaisesRegex(ValueError, "out_hidden_size"):
            Qwen3OmniBackbone(**dict(self.init_kwargs, hidden_dim=32))

    def test_mismatched_audio_width(self):
        with self.assertRaisesRegex(ValueError, "output_dim"):
            Qwen3OmniBackbone(
                **dict(
                    self.init_kwargs,
                    audio_projector=Qwen3ASRMultiModalProjector(
                        d_model=8, output_dim=32
                    ),
                )
            )

    def test_audio_encoder_requires_projector(self):
        with self.assertRaisesRegex(ValueError, "audio_projector"):
            Qwen3OmniBackbone(**dict(self.init_kwargs, audio_projector=None))

    def test_audio_encoder_requires_longest_chunk_padding(self):
        with self.assertRaisesRegex(ValueError, "pads audio chunks"):
            Qwen3OmniBackbone(
                **dict(self.init_kwargs, audio_encoder=_audio_encoder(False))
            )

    def test_num_parameters(self):
        model = Qwen3OmniBackbone(**self.init_kwargs)
        self.assertEqual(model.vision_encoder.count_params(), 25136)
        self.assertEqual(model.count_params(), 45552)

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=Qwen3OmniBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
