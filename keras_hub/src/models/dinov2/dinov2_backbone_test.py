import os

import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.dinov2.dinov2_backbone import DINOV2Backbone
from keras_hub.src.models.dinov2.dinov2_layers import DINOV2Embedding
from keras_hub.src.tests.test_case import TestCase


class DINOV2BackboneTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "patch_size": 14,
            "num_layers": 2,
            "hidden_dim": 16,
            "num_heads": 2,
            "intermediate_dim": 16 * 4,
            "layer_scale_init_value": 1.0,
            "num_register_tokens": 0,
            "use_swiglu_ffn": False,
            "image_shape": (70, 70, 3),
            "name": "dinov2_backbone",
        }
        self.input_data = {
            "images": ops.ones((2, 70, 70, 3)),
        }

    def test_backbone_basics(self):
        patch_size = self.init_kwargs["patch_size"]
        image_size = self.init_kwargs["image_shape"][0]
        hidden_dim = self.init_kwargs["hidden_dim"]
        sequence_length = (image_size // patch_size) ** 2 + 1
        self.run_vision_backbone_test(
            cls=DINOV2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, sequence_length, hidden_dim),
            expected_pyramid_output_keys=["stem", "stage1", "stage2"],
            expected_pyramid_image_sizes=[(sequence_length, hidden_dim)] * 3,
            run_data_format_check=False,
        )

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=DINOV2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def test_litert_export(self):
        self.run_litert_export_test(
            cls=DINOV2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            comparison_mode="statistical",
            output_thresholds={"*": {"max": 1e-4, "mean": 1e-5}},
        )

    @pytest.mark.large
    def test_position_embedding_interpolation(self):
        model = DINOV2Backbone(**self.init_kwargs)
        model_output = model(self.input_data)

        # Test not using interpolation in `save` and `load_model`.
        path = os.path.join(self.get_temp_dir(), "model.keras")
        model.save(path)
        restored_model = keras.models.load_model(path)
        restored_output = restored_model(self.input_data)
        self.assertAllClose(
            model_output, restored_output, atol=0.000001, rtol=0.000001
        )

        # Test using interpolation in `save_to_preset` and `from_preset` if
        # image_shape is different.
        path = os.path.join(self.get_temp_dir(), "model")
        model.save_to_preset(path)
        restored_model = DINOV2Backbone.from_preset(
            path,
            image_shape=(128, 128, 3),  # From 64 to 128.
        )
        input_data = {
            "images": ops.ones((2, 128, 128, 3)),
        }
        restored_output = restored_model(input_data)
        self.assertNotEqual(model_output.shape, restored_output.shape)

    def test_position_embedding_interpolation_defaults_to_bicubic(self):
        # 140px -> 70px resizes a 10x10 grid to 5x5, a downsample where
        # bicubic and bilinear differ.
        model = DINOV2Backbone(
            **{**self.init_kwargs, "position_embedding_shape": (140, 140, 3)}
        )
        embeddings = model.embeddings
        self.assertEqual(embeddings.interpolation_mode, "bicubic")
        args = (embeddings.position_embeddings, 14, (140, 140), (70, 70))
        interpolate = DINOV2Embedding._interpolate_position_embeddings
        bicubic = interpolate(*args, interpolation="bicubic")
        self.assertAllClose(
            embeddings.interpolated_position_embeddings, bicubic
        )
        # The static helper's default (used by convert_dinov2) is bicubic too.
        self.assertAllClose(interpolate(*args), bicubic)
        self.assertNotAllClose(
            bicubic, interpolate(*args, interpolation="bilinear")
        )

    def test_position_embedding_finetune_round_trip(self):
        # Native resolution, so the save-time write-back is an exact copy.
        init_kwargs = {
            **self.init_kwargs,
            "position_embedding_shape": self.init_kwargs["image_shape"],
        }
        model = DINOV2Backbone(**init_kwargs)
        interpolated = model.embeddings.interpolated_position_embeddings
        rng = np.random.default_rng(0)
        # Non-uniform, since LayerNorm cancels a constant shift. The positive
        # update is the case the signed-sum check missed (its signed
        # difference from the stored table sums below zero); a negative one
        # was always written back.
        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                update = sign * rng.uniform(
                    0.05, 0.1, size=tuple(interpolated.shape)
                )
                update = update.astype("float32")
                interpolated.assign(ops.convert_to_numpy(interpolated) + update)
                tuned_table = ops.convert_to_numpy(interpolated)
                tuned_output = model(self.input_data)

                path = os.path.join(self.get_temp_dir(), "dinov2.weights.h5")
                model.save_weights(path)
                reloaded = DINOV2Backbone(**init_kwargs)
                reloaded.load_weights(path)
                self.assertAllClose(
                    reloaded.embeddings.interpolated_position_embeddings,
                    tuned_table,
                    atol=1e-6,
                )
                self.assertAllClose(
                    tuned_output,
                    reloaded(self.input_data),
                    atol=1e-6,
                    rtol=1e-6,
                )

    def test_position_embedding_sub_epsilon_nudge_no_overwrite(self):
        # At g/14 scale (448 -> 224), a 1-ulp float32 perturbation sums above
        # epsilon(); using ops.max keeps the update check scale-invariant and
        # avoids overwriting position_embeddings on save or overflowing fp16.
        for dtype in ("float32", "float16"):
            with self.subTest(dtype=dtype):
                emb = DINOV2Embedding(
                    hidden_dim=1536,
                    patch_size=14,
                    image_shape=(224, 224),
                    num_register_tokens=1,
                    use_mask_token=False,
                    position_embedding_shape=(448, 448),
                    antialias_in_interpolation=True,
                    interpolation_mode="bilinear",
                    dtype=dtype,
                )
                emb.build((1, 224, 224, 3))
                if dtype == "float32":
                    interp = ops.convert_to_numpy(
                        emb.interpolated_position_embeddings
                    )
                    nudged = np.nextafter(interp, np.float32(np.inf)).astype(
                        "float32"
                    )
                    emb.interpolated_position_embeddings.assign(nudged)
                before = ops.convert_to_numpy(emb.position_embeddings).copy()
                self.assertFalse(
                    bool(emb._is_interpolated_position_embeddings_updated())
                )
                emb.save_own_variables({})
                after = ops.convert_to_numpy(emb.position_embeddings)
                self.assertAllClose(after, before, atol=0.0, rtol=0.0)

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_smallest_preset(self):
        self.skipTest("Presets are not uploaded yet.")
        self.run_preset_test(
            cls=DINOV2Backbone,
            preset="dinov2_base",
            input_data=self.input_data,
            expected_output_shape=(2, 1374, 768),
        )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_all_presets(self):
        self.skipTest("Presets are not uploaded yet.")
        for preset in DINOV2Backbone.presets:
            self.run_preset_test(
                cls=DINOV2Backbone,
                preset=preset,
                input_data=self.input_data,
            )


class DINOV2BackboneWithRegistersTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "patch_size": 14,
            "num_layers": 2,
            "hidden_dim": 16,
            "num_heads": 2,
            "intermediate_dim": 16 * 4,
            "layer_scale_init_value": 1.0,
            "num_register_tokens": 4,
            "use_swiglu_ffn": True,
            "image_shape": (70, 70, 3),
            "name": "dinov2_backbone",
        }
        self.input_data = {
            "images": ops.ones((2, 70, 70, 3)),
        }

    def test_backbone_basics(self):
        patch_size = self.init_kwargs["patch_size"]
        image_size = self.init_kwargs["image_shape"][0]
        hidden_dim = self.init_kwargs["hidden_dim"]
        num_register_tokens = self.init_kwargs["num_register_tokens"]
        sequence_length = (
            (image_size // patch_size) ** 2 + 1 + num_register_tokens
        )
        self.run_vision_backbone_test(
            cls=DINOV2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            expected_output_shape=(2, sequence_length, hidden_dim),
            expected_pyramid_output_keys=["stem", "stage1", "stage2"],
            expected_pyramid_image_sizes=[(sequence_length, hidden_dim)] * 3,
            run_data_format_check=False,
        )

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=DINOV2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    def test_litert_export(self):
        self.run_litert_export_test(
            cls=DINOV2Backbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
            comparison_mode="statistical",
            output_thresholds={"*": {"max": 1e-4, "mean": 1e-5}},
        )

    @pytest.mark.kaggle_key_required
    @pytest.mark.extra_large
    def test_smallest_preset(self):
        self.skipTest("Presets are not uploaded yet.")
        self.run_preset_test(
            cls=DINOV2Backbone,
            preset="dinov2_with_registers_base",
            input_data=self.input_data,
            expected_output_shape=(2, 1374, 768),
        )
