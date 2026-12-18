import copy
import os

import numpy as np
import pytest
from absl.testing import parameterized

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.gemma4.gemma4_backbone import Gemma4Backbone
from keras_hub.src.models.gemma4.gemma4_decoder_block import (
    Gemma4TextDecoderBlock,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_embedder import (
    Gemma4UnifiedAudioEmbedder,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_backbone import (
    Gemma4UnifiedBackbone,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_decoder_block import (
    Gemma4UnifiedTextDecoderBlock,
)
from keras_hub.src.models.gemma4_unified.gemma4_unified_vision_embedder import (
    Gemma4UnifiedVisionEmbedder,
)
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    multi_audio_clip_inputs,
)
from keras_hub.src.tests.mocks.mock_gemma4_unified_fixtures import (
    save_tiny_unified_preset,
)
from keras_hub.src.tests.test_case import TestCase


class Gemma4UnifiedBackboneTest(TestCase, parameterized.TestCase):
    def setUp(self):
        self.batch_size = 2
        self.vocabulary_size = 256
        self.text_sequence_length = 64
        self.num_vision_tokens_per_image = 4

        # === Vision + Text Backbone (Unified / encoder-free) ===
        vision_embedder = Gemma4UnifiedVisionEmbedder(
            hidden_dim=8,
            model_patch_size=4,
            mm_posemb_size=4,
            num_soft_tokens=self.num_vision_tokens_per_image,
        )

        self.init_kwargs = {
            "vocabulary_size": self.vocabulary_size,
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
            "vision_encoder": vision_embedder,
        }

        # Pixel values: (B, n_images, n_patches, patch_dim)
        patch_dim = 3 * 4 * 4  # model_patch_size=4
        dummy_pixel_values = np.random.rand(
            self.batch_size,
            2,
            self.num_vision_tokens_per_image,
            patch_dim,
        ).astype("float32")
        dummy_pixel_pos = np.ones(
            (
                self.batch_size,
                2,
                self.num_vision_tokens_per_image,
                2,
            ),
            dtype="int32",
        )
        dummy_text_token_ids = np.random.rand(
            self.batch_size, self.text_sequence_length
        )

        self.input_data = {
            "token_ids": dummy_text_token_ids,
            "pixel_values": dummy_pixel_values,
            "pixel_position_ids": dummy_pixel_pos,
            "padding_mask": np.ones(
                (self.batch_size, self.text_sequence_length),
                dtype="int32",
            ),
            "position_ids": np.tile(
                np.arange(self.text_sequence_length, dtype="int32")[
                    np.newaxis, :
                ],
                (self.batch_size, 1),
            ),
        }
        # 4 vision tokens per image × 2 images = 8 vision tokens
        vision_mask_0 = (
            [False] * 20 + [True] * 4 + [False] * 16 + [True] * 4 + [False] * 20
        )
        vision_mask_1 = (
            [False] * 16 + [True] * 4 + [False] * 16 + [True] * 4 + [False] * 24
        )
        self.input_data["vision_mask"] = np.array(
            [vision_mask_0, vision_mask_1]
        )
        self.input_data["vision_indices"] = np.array(
            [
                list(range(20, 24)) + list(range(40, 44)),
                list(range(16, 20)) + list(range(36, 40)),
            ]
        )

        # === Text-only Backbone ===
        self.text_init_kwargs = copy.deepcopy(self.init_kwargs)
        del self.text_init_kwargs["vision_encoder"]

        self.text_backbone_input_data = copy.deepcopy(self.input_data)
        del self.text_backbone_input_data["pixel_values"]
        del self.text_backbone_input_data["pixel_position_ids"]
        del self.text_backbone_input_data["vision_mask"]
        del self.text_backbone_input_data["vision_indices"]

    def test_audio_backbone_basics(self):
        """Backbone with unified audio embedder."""
        input_feat_size = 8
        num_audio_tokens_per_clip = 4
        audio_encoder = Gemma4UnifiedAudioEmbedder(
            hidden_dim=8,
            audio_embed_dim=input_feat_size,
        )
        audio_init_kwargs = {
            **self.text_init_kwargs,
            "audio_encoder": audio_encoder,
            "num_audio_tokens_per_clip": num_audio_tokens_per_clip,
        }
        num_clips = 1
        T = 16
        audio_input_data = {
            **self.text_backbone_input_data,
            "audio_mel": np.random.rand(
                self.batch_size, num_clips, T, input_feat_size
            ).astype("float32"),
            "audio_mel_mask": np.ones(
                (self.batch_size, num_clips, T), dtype="int32"
            ),
            "audio_indices": np.zeros(
                (self.batch_size, num_clips * num_audio_tokens_per_clip),
                dtype="int32",
            ),
            "audio_mask": np.zeros(
                (self.batch_size, self.text_sequence_length),
                dtype="int32",
            ),
        }
        backbone = Gemma4UnifiedBackbone(**audio_init_kwargs)
        output = backbone(audio_input_data)
        self.assertEqual(
            output.shape,
            (self.batch_size, self.text_sequence_length, 8),
        )

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_backbone_basics(self, backbone_type):
        if backbone_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            input_data = self.input_data
        else:
            init_kwargs = self.text_init_kwargs
            input_data = self.text_backbone_input_data

        self.run_backbone_test(
            cls=Gemma4UnifiedBackbone,
            init_kwargs=init_kwargs,
            input_data=input_data,
            expected_output_shape=(
                self.batch_size,
                self.text_sequence_length,
                8,
            ),
            variable_length_data=[input_data],
            run_quantization_check=False,
            run_mixed_precision_check=(backbone_type != "text_and_vision"),
        )

    @parameterized.named_parameters(
        ("text_and_vision", "text_and_vision"), ("text_only", "text_only")
    )
    def test_saved_model(self, backbone_type):
        if backbone_type == "text_and_vision":
            init_kwargs = self.init_kwargs
            input_data = self.input_data
        else:
            init_kwargs = self.text_init_kwargs
            input_data = self.text_backbone_input_data

        self.run_model_saving_test(
            cls=Gemma4UnifiedBackbone,
            init_kwargs=init_kwargs,
            input_data=input_data,
        )

    def test_moe_architecture(self):
        """MoE blocks should run end-to-end."""
        init_kwargs = copy.deepcopy(self.text_init_kwargs)
        init_kwargs["enable_moe_block"] = True
        init_kwargs["num_experts"] = 4
        init_kwargs["expert_intermediate_dim"] = 8
        init_kwargs["num_experts_per_token"] = 2
        model = Gemma4UnifiedBackbone(**init_kwargs)
        output = model(self.text_backbone_input_data)
        self.assertEqual(
            output.shape,
            (self.batch_size, self.text_sequence_length, 8),
        )

    def test_subclasses_gemma4_backbone(self):
        self.assertTrue(issubclass(Gemma4UnifiedBackbone, Gemma4Backbone))
        model = Gemma4UnifiedBackbone(**self.text_init_kwargs)
        self.assertIsInstance(
            model.transformer_layers[0], Gemma4UnifiedTextDecoderBlock
        )
        self.assertIsInstance(
            model.transformer_layers[0], Gemma4TextDecoderBlock
        )

    def test_zero_patch_text_only_multimodal_backbone(self):
        """Multimodal backbone handles (1, 0, 0, patch_dim) text-only input."""
        model = Gemma4UnifiedBackbone(**self.init_kwargs)
        patch_dim = 3 * 4 * 4
        data = {
            "token_ids": np.ones((1, self.text_sequence_length), dtype="int32"),
            "padding_mask": np.ones(
                (1, self.text_sequence_length), dtype="int32"
            ),
            "position_ids": np.arange(self.text_sequence_length, dtype="int32")[
                np.newaxis, :
            ],
            "pixel_values": np.zeros((1, 0, 0, patch_dim), dtype="float32"),
            "pixel_position_ids": np.zeros((1, 0, 0, 2), dtype="int32"),
            "vision_mask": np.zeros(
                (1, self.text_sequence_length), dtype="int32"
            ),
            "vision_indices": np.zeros((1, 0), dtype="int32"),
        }
        out = model(data)
        self.assertEqual(tuple(out.shape), (1, self.text_sequence_length, 8))

    def test_multi_image_padding_compaction(self):
        """Image-0 -1 padding slots must not scatter onto image-1 positions."""
        model = Gemma4UnifiedBackbone(**self.init_kwargs)
        patch_dim = 3 * 4 * 4
        rng = np.random.default_rng(7)
        pv1 = rng.standard_normal((1, 2, 4, patch_dim)).astype("float32")
        pv2 = pv1.copy()
        # Unequal valid counts: image 0 has 1 valid patch (slot 0) and 3
        # padding slots (1..3); image 1 has 3 valid patches (0..2) and 1
        # padding slot (3). Without compaction, num_patches_per_image = 4//2 = 2
        # scatters image 0's padding slot 1 onto image 1's first token position.
        pv2[0, 0, 1:, :] = rng.standard_normal((3, patch_dim)).astype("float32")

        pos = np.full((1, 2, 4, 2), -1, dtype="int32")
        pos[0, 0, 0, :] = [0, 0]
        pos[0, 1, :3, :] = [[0, 0], [1, 0], [0, 1]]

        vision_mask = np.zeros((1, self.text_sequence_length), dtype="int32")
        vision_mask[0, 4:5] = 1
        vision_mask[0, 12:15] = 1
        vision_indices = np.array([[4, 12, 13, 14]], dtype="int32")

        base = {
            "token_ids": np.ones((1, self.text_sequence_length), dtype="int32"),
            "padding_mask": np.ones(
                (1, self.text_sequence_length), dtype="int32"
            ),
            "position_ids": np.arange(self.text_sequence_length, dtype="int32")[
                np.newaxis, :
            ],
            "pixel_position_ids": pos,
            "vision_mask": vision_mask,
            "vision_indices": vision_indices,
        }
        out1 = model({**base, "pixel_values": pv1})
        out2 = model({**base, "pixel_values": pv2})
        self.assertAllClose(out1, out2, atol=0.0, rtol=0.0)

    def _audio_compaction_inputs(self, valid_frames):
        inputs, mutated = multi_audio_clip_inputs(
            self.text_sequence_length, valid_frames
        )
        position_ids = np.arange(self.text_sequence_length, dtype="int32")[
            np.newaxis, :
        ]
        for data in (inputs, mutated):
            data["position_ids"] = position_ids
            # The backbone takes integer masks.
            data["padding_mask"] = data["padding_mask"].astype("int32")
            data["audio_mask"] = data["audio_mask"].astype("int32")
        return inputs, mutated

    def test_multi_audio_padding_compaction(self):
        """Clip-0 padding frames must not reach clip-1 token positions."""
        model = Gemma4UnifiedBackbone(
            **self.text_init_kwargs,
            audio_encoder=Gemma4UnifiedAudioEmbedder(
                hidden_dim=8, audio_embed_dim=8
            ),
            num_audio_tokens_per_clip=5,
        )
        # 3 + 5 valid frames: without compaction each clip contributes
        # 8 // 2 = 4 frames, so clip 0's padding frame 3 lands on clip 1's
        # first position.
        data, mutated = self._audio_compaction_inputs([3, 5])
        self.assertAllClose(model(data), model(mutated), atol=0.0, rtol=0.0)
        # 2 + 5 = 7 valid frames is not divisible by the clip count; without
        # compaction the scatter receives 6 updates for 7 indices.
        data, _ = self._audio_compaction_inputs([2, 5])
        out = model(data)
        self.assertEqual(tuple(out.shape), (1, self.text_sequence_length, 8))

    def test_image_size_optional_and_lora_names(self):
        init_kwargs = dict(self.init_kwargs)
        del init_kwargs["image_size"]
        model = Gemma4UnifiedBackbone(**init_kwargs)
        self.assertIsNone(model.image_size)
        names = model.default_lora_layer_names()
        # The encoder-free embedders have no SigLIP `query_proj`/`value_proj`.
        self.assertNotIn("query_proj", names)
        self.assertNotIn("value_proj", names)
        self.assertEqual(names, Backbone.default_lora_layer_names(model))

    @pytest.mark.large
    def test_local_preset(self):
        preset_dir, _, _, preprocessor, _ = save_tiny_unified_preset(
            os.path.join(self.get_temp_dir(), "local_backbone_preset"),
            self.get_test_data_dir(),
        )
        input_data = preprocessor(
            {"prompts": ["the quick brown fox"], "responses": ["round"]}
        )[0]
        self.run_preset_test(
            cls=Gemma4UnifiedBackbone,
            preset=preset_dir,
            input_data=input_data,
        )
