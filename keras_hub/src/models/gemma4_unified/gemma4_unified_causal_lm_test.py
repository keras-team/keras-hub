import copy
import os
from unittest.mock import patch

import numpy as np
import pytest
from absl.testing import parameterized
from keras import ops

from keras_hub.src.models.gemma4.gemma4_assistant_causal_lm import (
    Gemma4AssistantCausalLM,
)
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.models.gemma4.gemma4_causal_lm import Gemma4CausalLM
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_converter import (
    Gemma4UnifiedAudioConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_embedder import (
    Gemma4UnifiedAudioEmbedder,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm import (
    Gemma4UnifiedCausalLM,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_causal_lm_preprocessor import (  # noqa: E501
    Gemma4UnifiedCausalLMPreprocessor,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_video_converter import (
    Gemma4UnifiedVideoConverter,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_vision_embedder import (
    Gemma4UnifiedVisionEmbedder,
)
from keras_hub.src.tests.mocks.mock_gemma4_tokenizer import MockGemma4Tokenizer
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    multi_audio_clip_inputs,
)
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    raw_image_preprocessor_kwargs,
)
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    save_tiny_unified_preset,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


class Gemma4UnifiedCausalLMTest(TestCase, parameterized.TestCase):
    def setUp(self):
        self.tokenizer = MockGemma4Tokenizer()

        # === Text model ===
        self.text_preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            image_converter=None,
            tokenizer=self.tokenizer,
            sequence_length=64,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )

        text_backbone_init_kwargs = {
            "vocabulary_size": (
                self.text_preprocessor.tokenizer.vocabulary_size()
            ),
            "image_size": None,
            "num_layers": 6,
            "num_query_heads": 2,
            "num_key_value_heads": 1,
            "hidden_dim": 8,
            "intermediate_dim": 16,
            "head_dim": 4,
            "use_sliding_window_attention": True,
            "sliding_window_size": 16,
            "attention_logit_soft_cap": None,
            "final_logit_soft_cap": None,
            "vision_encoder": None,
        }

        self.text_backbone = Gemma4UnifiedBackbone(**text_backbone_init_kwargs)
        self.text_init_kwargs = {
            "preprocessor": self.text_preprocessor,
            "backbone": self.text_backbone,
        }
        self.text_train_data = (
            {
                "prompts": ["the quick brown fox", "the quick brown fox"],
                "responses": ["the earth is round", "the earth is round"],
            },
        )
        self.text_input_data = self.text_preprocessor(*self.text_train_data)[0]

        # === Multimodal model (Vision + Audio + Text) ===
        self.mock_audio_converter = Gemma4UnifiedAudioConverter(
            audio_samples_per_token=8,
            sampling_rate=100,
        )
        self.preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            audio_converter=self.mock_audio_converter,
            tokenizer=self.tokenizer,
            audio_input_feat_size=8,
            **raw_image_preprocessor_kwargs(),
        )

        vision_embedder = Gemma4UnifiedVisionEmbedder(
            hidden_dim=8,
            model_patch_size=12,
            mm_posemb_size=4,
            num_soft_tokens=4,
        )
        audio_embedder = Gemma4UnifiedAudioEmbedder(
            hidden_dim=8,
            audio_embed_dim=8,
        )
        backbone_init_kwargs = copy.deepcopy(text_backbone_init_kwargs)
        backbone_init_kwargs["vision_encoder"] = vision_embedder
        backbone_init_kwargs["audio_encoder"] = audio_embedder
        self.backbone = Gemma4UnifiedBackbone(**backbone_init_kwargs)
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }

        # Python / NumPy inputs so the suite also runs without TensorFlow.
        # Every prompt has exactly one `<|image|>` for its one image.
        self.train_data = (
            {
                "prompts": [
                    "the quick brown fox <|image|> <|audio|>",
                    "the quick brown fox <|image|> <|audio|>",
                ],
                "responses": ["the earth is round", "the earth is round"],
                "images": np.ones([2, 1, 16, 16, 3], dtype="float32"),
                "audio": np.ones((2, 32), dtype="float32"),
            },
        )
        self.input_data = self.preprocessor(*self.train_data)[0]

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_causal_lm_basics(self, modality_type):
        if modality_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            train_data = self.train_data
        else:
            init_kwargs = self.text_init_kwargs
            train_data = self.text_train_data

        self.run_task_test(
            cls=Gemma4UnifiedCausalLM,
            init_kwargs=init_kwargs,
            train_data=train_data,
            expected_output_shape=(2, 64, self.tokenizer.vocabulary_size()),
        )

    def test_text_early_stopping(self):
        causal_lm = Gemma4UnifiedCausalLM(**self.text_init_kwargs)
        call_with_cache = causal_lm.call_with_cache

        def wrapper(*args, **kwargs):
            """Modify output logits to always favour end_token_id."""
            logits, hidden_states, cache = call_with_cache(*args, **kwargs)
            index = self.text_preprocessor.tokenizer.end_token_id
            update = ops.ones_like(logits)[:, :, index] * 1.0e9
            update = ops.expand_dims(update, axis=-1)
            logits = ops.slice_update(logits, (0, 0, index), update)
            return logits, hidden_states, cache

        with patch.object(causal_lm, "call_with_cache", wraps=wrapper):
            prompt = ["the quick brown fox", "the quick"]
            output = causal_lm.generate(prompt)
            self.assertEqual(prompt, output)

    def test_text_generate_compilation(self):
        causal_lm = Gemma4UnifiedCausalLM(**self.text_init_kwargs)
        # Assert we do not recompile with successive calls.
        causal_lm.generate("the quick brown fox")
        first_fn = causal_lm.generate_function
        causal_lm.generate("the quick brown fox")
        second_fn = causal_lm.generate_function
        self.assertEqual(first_fn, second_fn)
        # Assert we do recompile after compile is called.
        causal_lm.compile(sampler="greedy")
        self.assertIsNone(causal_lm.generate_function)

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_saved_model(self, modality_type):
        if modality_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            input_data = self.input_data
        else:
            init_kwargs = self.text_init_kwargs
            input_data = self.text_input_data

        model = Gemma4UnifiedCausalLM(**init_kwargs)
        model_output = model(input_data)

        path = os.path.join(self.get_temp_dir(), "model.weights.h5")
        model.save_weights(path)

        restored_model = Gemma4UnifiedCausalLM(**init_kwargs)
        _ = restored_model(input_data)
        restored_model.load_weights(path)

        self.assertEqual(len(model.weights), len(restored_model.weights))
        weights = model.get_weights()
        restored_weights = restored_model.get_weights()
        for w1, w2 in zip(weights, restored_weights):
            self.assertAllClose(w1, w2, atol=1e-5, rtol=1e-5)

        restored_output = restored_model(input_data)
        self.assertAllClose(model_output, restored_output, atol=1e-5, rtol=1e-5)

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_model_saving(self, modality_type):
        if modality_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            input_data = self.input_data
        else:
            init_kwargs = self.text_init_kwargs
            input_data = self.text_input_data
        self.run_model_saving_test(
            cls=Gemma4UnifiedCausalLM,
            init_kwargs=init_kwargs,
            input_data=input_data,
        )

    def test_multimodal_generate_images_audio_and_videos(self):
        """End-to-end generate() with images, raw audio, and videos."""
        video_converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            max_soft_tokens=4,
            pooling_kernel_size=3,
            num_frames=2,
        )
        mm_preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            audio_converter=self.mock_audio_converter,
            video_converter=video_converter,
            tokenizer=self.tokenizer,
            audio_input_feat_size=8,
            num_frames_per_video=2,
            num_vision_tokens_per_frame=4,
            **raw_image_preprocessor_kwargs(),
        )
        lm = Gemma4UnifiedCausalLM(
            preprocessor=mm_preprocessor,
            backbone=self.backbone,
        )
        img_out = lm.generate(
            {
                "prompts": "the quick <|image|>",
                "images": np.ones((16, 16, 3), dtype="float32"),
            },
            max_length=20,
        )
        self.assertIsInstance(img_out, str)

        # Greedy sampling makes both calls deterministic, so `strip_prompt`
        # can be checked against the unstripped output instead of searching
        # random-weight text for prompt words.
        lm.compile(sampler="greedy")

        def check_strip_prompt(inputs, max_length):
            full = lm.generate(inputs, max_length=max_length)
            stripped = lm.generate(
                inputs, max_length=max_length, strip_prompt=True
            )
            self.assertIsInstance(stripped, str)
            self.assertTrue(full.startswith("the quick"), msg=full)
            self.assertTrue(
                full.rstrip().endswith(stripped.strip()),
                msg=f"{full!r} vs {stripped!r}",
            )
            self.assertLess(len(stripped.strip()), len(full.strip()))

        check_strip_prompt(
            {
                "prompts": "the quick <|audio|>",
                "audio": np.ones((32,), dtype="float32"),
            },
            max_length=20,
        )
        check_strip_prompt(
            {
                "prompts": "the quick <|video|>",
                "videos": np.ones((2, 16, 16, 3), dtype="float32"),
            },
            max_length=32,
        )

    def test_generate_multi_audio_padding_compaction(self):
        """`generate` prefill compacts audio like the backbone does."""
        lm = Gemma4UnifiedCausalLM(preprocessor=None, backbone=self.backbone)
        # Clip 0 has 3 real frames, clip 1 has 5: without compaction clip
        # 0's padding frame 3 is scattered onto clip 1's first position.
        inputs, mutated = multi_audio_clip_inputs(64, [3, 5])
        for data in (inputs, mutated):
            data["padding_mask"] = data["padding_mask"].copy()
            data["padding_mask"][0, 20:] = False

        class _StopAfterPrefill(Exception):
            pass

        prefills = []
        build_cache = lm._build_cache

        def capture(*args, **kwargs):
            hidden_states, _ = build_cache(*args, **kwargs)
            prefills.append(ops.convert_to_numpy(hidden_states))
            raise _StopAfterPrefill()

        with patch.object(lm, "_build_cache", side_effect=capture):
            for data in (inputs, mutated):
                with self.assertRaises(_StopAfterPrefill):
                    lm.generate_step(data)
        self.assertAllClose(prefills[0], prefills[1], atol=0.0, rtol=0.0)

    @pytest.mark.large
    def test_local_preset(self):
        from keras_hub.src.models.causal_lm import CausalLM

        preset_dir, _, _, preproc, model = save_tiny_unified_preset(
            os.path.join(self.get_temp_dir(), "local_preset"),
            self.get_test_data_dir(),
            include_task=True,
        )
        input_data = preproc(
            {"prompts": ["the quick brown fox"], "responses": ["round"]}
        )[0]
        expected_out = model(input_data)

        reloaded = Gemma4UnifiedCausalLM.from_preset(preset_dir)
        self.assertIsInstance(reloaded, Gemma4UnifiedCausalLM)
        self.assertAllClose(reloaded(input_data), expected_out, atol=1e-4)

        generic = CausalLM.from_preset(preset_dir)
        self.assertIsInstance(generic, Gemma4UnifiedCausalLM)
        self.assertAllClose(generic(input_data), expected_out, atol=1e-4)

    @pytest.mark.large
    def test_multimodal_preset_round_trip(self):
        preset_dir, _, _, preproc, model = save_tiny_unified_preset(
            os.path.join(self.get_temp_dir(), "local_mm_preset"),
            self.get_test_data_dir(),
            include_task=True,
            include_multimodal=True,
        )
        input_data = preproc(
            {
                "prompts": ["the quick <|image|>"],
                "responses": ["round"],
                "images": [np.ones((1, 16, 16, 3), dtype="float32")],
            }
        )[0]
        expected_out = model(input_data)

        reloaded = Gemma4UnifiedCausalLM.from_preset(preset_dir)
        self.assertIsInstance(
            reloaded.backbone.vision_encoder, Gemma4UnifiedVisionEmbedder
        )
        self.assertIsInstance(
            reloaded.backbone.audio_encoder, Gemma4UnifiedAudioEmbedder
        )
        self.assertIsInstance(
            reloaded.preprocessor.audio_converter, Gemma4UnifiedAudioConverter
        )
        self.assertIsInstance(
            reloaded.preprocessor.video_converter, Gemma4UnifiedVideoConverter
        )
        self.assertAllClose(reloaded(input_data), expected_out, atol=1e-4)


class Gemma4UnifiedCausalLMBehaviorTest(TestCase, parameterized.TestCase):
    """Lightweight unit tests for Gemma4UnifiedCausalLM behavior."""

    def setUp(self):
        self.tokenizer = MockGemma4Tokenizer()
        self.text_preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            image_converter=None,
            tokenizer=self.tokenizer,
            sequence_length=20,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )
        self.backbone_kwargs = {
            "vocabulary_size": self.tokenizer.vocabulary_size(),
            "image_size": None,
            "num_layers": 6,
            "num_query_heads": 2,
            "num_key_value_heads": 1,
            "hidden_dim": 8,
            "intermediate_dim": 16,
            "head_dim": 4,
            "use_sliding_window_attention": True,
            "sliding_window_size": 16,
            "attention_logit_soft_cap": None,
            "final_logit_soft_cap": None,
            "vision_encoder": None,
        }
        self.text_input_data = self.text_preprocessor(
            {
                "prompts": ["the quick brown fox", "the quick brown fox"],
                "responses": ["the earth is round", "the earth is round"],
            }
        )[0]

    def test_subclasses_gemma4_causal_lm(self):
        self.assertTrue(issubclass(Gemma4UnifiedCausalLM, Gemma4CausalLM))

    @parameterized.named_parameters(
        ("backbone_and_task_cap", True), ("task_cap_only", False)
    )
    def test_final_logit_soft_cap_applied_once(self, backbone_has_cap):
        cap = 2.0
        tol = 5e-3 if running_on_gpu() else 1e-5
        kwargs = copy.deepcopy(self.backbone_kwargs)
        kwargs["final_logit_soft_cap"] = cap if backbone_has_cap else None
        backbone = Gemma4UnifiedBackbone(**kwargs)
        if backbone_has_cap:
            causal_lm = Gemma4UnifiedCausalLM(None, backbone, cap)
        else:
            with self.assertWarnsRegex(UserWarning, "final_logit_cap"):
                causal_lm = Gemma4UnifiedCausalLM(None, backbone, cap)
        self.assertNotIn("final_logit_cap", causal_lm.get_config())
        self.assertEqual(backbone.get_config()["final_logit_soft_cap"], cap)

        embeddings = ops.convert_to_numpy(backbone.token_embedding.embeddings)

        def capped_once(hidden_states):
            raw = ops.convert_to_numpy(hidden_states) @ embeddings.T
            once = cap * np.tanh(raw / cap)
            twice = cap * np.tanh(np.tanh(raw / cap))
            self.assertGreater(np.max(np.abs(once - twice)), 0.1)
            return once

        logits = causal_lm(self.text_input_data)
        self.assertAllClose(
            logits,
            capped_once(backbone(self.text_input_data)),
            atol=tol,
            rtol=tol,
        )

        token_ids = self.text_input_data["token_ids"]
        batch_size, max_length = ops.shape(token_ids)
        cache = ops.zeros(
            (
                batch_size,
                backbone.num_layers,
                2,
                max_length,
                backbone.num_key_value_heads,
                backbone.head_dim,
            )
        )
        logits, hidden_states, _ = causal_lm.call_with_cache(
            token_ids=token_ids,
            cache=cache,
            cache_update_index=0,
            padding_mask=self.text_input_data["padding_mask"],
        )
        self.assertAllClose(
            logits, capped_once(hidden_states), atol=tol, rtol=tol
        )

    def test_final_logit_cap_mismatch_raises(self):
        kwargs = copy.deepcopy(self.backbone_kwargs)
        kwargs["final_logit_soft_cap"] = 2.0
        backbone = Gemma4UnifiedBackbone(**kwargs)
        with self.assertRaisesRegex(ValueError, "from_preset"):
            Gemma4UnifiedCausalLM(
                preprocessor=None, backbone=backbone, final_logit_cap=30.0
            )

    def test_assistant_weight_tracking_and_cache(self):
        target = Gemma4UnifiedCausalLM(
            preprocessor=self.text_preprocessor,
            backbone=Gemma4UnifiedBackbone(**self.backbone_kwargs),
        )
        assistant_bb = Gemma4Backbone(
            vocabulary_size=self.tokenizer.vocabulary_size(),
            image_size=16,
            num_layers=2,
            num_query_heads=2,
            num_key_value_heads=1,
            hidden_dim=4,
            intermediate_dim=8,
            head_dim=4,
            layer_types=["sliding_attention", "full_attention"],
        )
        assistant = Gemma4AssistantCausalLM(
            preprocessor=None,
            backbone=assistant_bb,
            backbone_hidden_size=8,
            num_centroids=1,
            centroid_intermediate_top_k=1,
            use_ordered_embeddings=False,
        )
        before_count = len(target.weights)
        target.generate(
            "the quick brown fox", max_length=12, assistant_model=assistant
        )
        self.assertEqual(len(target.weights), before_count)
        self.assertFalse(hasattr(target, "_assistant_model"))

    def test_normalize_generate_inputs_no_mutation_and_audio_rank(self):
        lm = Gemma4UnifiedCausalLM(
            preprocessor=self.text_preprocessor,
            backbone=Gemma4UnifiedBackbone(**self.backbone_kwargs),
        )
        audio = np.zeros((16,), dtype="float32")
        caller_dict = {"prompts": "the quick", "audio": [audio]}
        normalized, is_scalar = lm._normalize_generate_inputs(caller_dict)
        self.assertTrue(is_scalar)
        # Caller dict must not be mutated.
        self.assertEqual(caller_dict["prompts"], "the quick")
        # [np.ndarray] must stay rank-2 (batch of 1), not wrapped to rank-3.
        self.assertEqual(np.asarray(normalized[0]["audio"]).ndim, 2)

    def test_scalar_prompt_videos_are_batched_once(self):
        video_converter = Gemma4UnifiedVideoConverter(
            patch_size=4,
            max_soft_tokens=4,
            pooling_kernel_size=3,
            num_frames=4,
        )
        preprocessor = Gemma4UnifiedCausalLMPreprocessor(
            tokenizer=self.tokenizer,
            image_converter=None,
            video_converter=video_converter,
            sequence_length=64,
            num_frames_per_video=4,
            num_vision_tokens_per_frame=4,
            max_images_per_prompt=0,
            num_vision_tokens_per_image=0,
        )
        lm = Gemma4UnifiedCausalLM(
            preprocessor=preprocessor,
            backbone=Gemma4UnifiedBackbone(**self.backbone_kwargs),
        )
        frame = np.ones((16, 16, 3), dtype="float32")
        video = np.stack([frame] * 4)
        forms = {
            "4d_ndarray": video,
            "4d_backend_tensor": ops.convert_to_tensor(video),
            "list_of_3d_frames": [frame] * 4,
            "batched_list": [video],
        }
        for name, videos in forms.items():
            normalized, is_scalar = lm._normalize_generate_inputs(
                {"prompts": "<|video|> hi", "videos": videos}
            )
            self.assertTrue(is_scalar)
            out = preprocessor.generate_preprocess(normalized[0])
            # (batch=1, frames=4, soft tokens=4, 3 * 12 * 12 patch dim).
            self.assertEqual(
                tuple(out["pixel_values"].shape), (1, 4, 4, 432), msg=name
            )
