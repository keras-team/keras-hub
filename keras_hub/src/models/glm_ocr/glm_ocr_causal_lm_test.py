from unittest.mock import patch

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.glm_ocr.glm_ocr_backbone_test import _TEXT_KWARGS
from keras_hub.src.models.glm_ocr.glm_ocr_backbone_test import _VISION_KWARGS
from keras_hub.src.models.glm_ocr.glm_ocr_causal_lm import GlmOcrCausalLM
from keras_hub.src.models.glm_ocr.glm_ocr_causal_lm_preprocessor import (
    GlmOcrCausalLMPreprocessor,
)
from keras_hub.src.models.glm_ocr.glm_ocr_decoder_test import _copy_weights
from keras_hub.src.models.glm_ocr.glm_ocr_image_converter import (
    GlmOcrImageConverter,
)
from keras_hub.src.models.glm_ocr.glm_ocr_tokenizer import GlmOcrTokenizer
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder import (
    GlmOcrVisionEncoder,
)
from keras_hub.src.models.glm_ocr.glm_ocr_vision_encoder_test import (
    _copy_vision_weights,
)
from keras_hub.src.samplers.beam_sampler import BeamSampler
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu

try:
    import torch
    from transformers import GlmOcrConfig
    from transformers import GlmOcrForConditionalGeneration
except ImportError:
    torch = None


def _atol():
    return 5e-3 if running_on_gpu() else 1e-5


_IMAGE = "<|begin_of_image|><|image|><|end_of_image|>"


class GlmOcrCausalLMTest(TestCase):
    def setUp(self):
        super().setUp()
        vocabulary = {
            "a": 1,
            "b": 2,
            "<|endoftext|>": 3,
            "<|user|>": 4,
            "<|begin_of_image|>": 5,
            "<|end_of_image|>": 6,
            "<|video|>": 7,
            "<|image|>": 31,
        }
        vocabulary.update(zip("cdefghijklmnopqrstuvwxy", range(8, 31)))
        vocabulary["!"] = 0
        tokenizer = GlmOcrTokenizer(vocabulary, [])
        self.text_kwargs = {
            "backbone": GlmOcrBackbone(**_TEXT_KWARGS),
            "preprocessor": GlmOcrCausalLMPreprocessor(
                tokenizer, sequence_length=16
            ),
        }
        self.image_kwargs = {
            "backbone": GlmOcrBackbone(
                **_TEXT_KWARGS,
                vision_encoder=GlmOcrVisionEncoder(**_VISION_KWARGS),
            ),
            "preprocessor": GlmOcrCausalLMPreprocessor(
                tokenizer,
                image_converter=GlmOcrImageConverter(
                    patch_size=2, min_pixels=16, max_pixels=512
                ),
                sequence_length=16,
            ),
        }
        rng = np.random.default_rng(239)
        self.image = rng.integers(0, 256, (4, 8, 3), dtype="uint8")
        self.other_image = rng.integers(0, 256, (8, 8, 3), dtype="uint8")

    def test_task(self):
        self.run_task_test(
            cls=GlmOcrCausalLM,
            init_kwargs=self.text_kwargs,
            train_data=(["ab", "aba", "ba", "bba"],),
            expected_output_shape=(4, 16, 32),
            atol=_atol(),
            rtol=0,
        )

    def test_generate(self):
        self.run_generate_test(
            cls=GlmOcrCausalLM, init_kwargs=self.text_kwargs, prompt="ab"
        )

    def test_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=GlmOcrCausalLM,
            init_kwargs=self.image_kwargs,
            prompt={"prompts": "a" + _IMAGE, "images": self.image},
        )

    def test_early_stopping(self):
        model = GlmOcrCausalLM(**self.text_kwargs)
        tokenizer = model.preprocessor.tokenizer
        self.run_early_stopping_test(
            cls=GlmOcrCausalLM,
            init_kwargs=self.text_kwargs,
            prompt=["a", "abba"],
            stop_token_ids=(tokenizer.end_token2_id,),
        )
        call_with_cache = model.call_with_cache
        for stop_id in (tokenizer.end_token_id, tokenizer.end_token2_id):
            with self.subTest(stop_id=stop_id):

                def force_stop(*args, **kwargs):
                    logits, hidden_states, cache = call_with_cache(
                        *args, **kwargs
                    )
                    logits = ops.one_hot(
                        ops.full(ops.shape(logits)[:2], stop_id, dtype="int32"),
                        32,
                    )
                    return logits, hidden_states, cache

                with (
                    patch.object(model, "call_with_cache", wraps=force_stop),
                    patch.object(
                        model.preprocessor,
                        "generate_postprocess",
                        side_effect=lambda x: x,
                    ),
                ):
                    output = model.generate(
                        ["a", "abba"], stop_token_ids="auto"
                    )
                self.assertAllEqual(output["token_ids"][0, :2], [1, stop_id])
                self.assertAllEqual(
                    output["token_ids"][1, :5], [1, 2, 2, 1, stop_id]
                )
                self.assertAllEqual(
                    output["padding_mask"][0], [True] * 2 + [False] * 14
                )
                self.assertAllEqual(
                    output["padding_mask"][1], [True] * 5 + [False] * 11
                )

    def test_beam_with_mixed_prompts(self):
        model = GlmOcrCausalLM(**self.image_kwargs)
        model.compile(sampler=BeamSampler(num_beams=2))
        inputs = {
            "prompts": ["ab", "ababa" + _IMAGE + "b"],
            "images": [None, self.other_image],
        }
        batched = model.generate(inputs, max_length=13, stop_token_ids=None)
        for i, prompt in enumerate(inputs["prompts"]):
            single = model.generate(
                {"prompts": prompt, "images": inputs["images"][i]},
                max_length=13,
                stop_token_ids=None,
            )
            self.assertEqual(batched[i], single)

    def test_score_and_save(self):
        model = GlmOcrCausalLM(**self.image_kwargs)
        inputs = model.preprocessor.generate_preprocess(
            {"prompts": ["a" + _IMAGE + "b"], "images": [self.other_image]}
        )
        logits = model(inputs)
        self.assertAllClose(model.score(inputs), logits, atol=_atol(), rtol=0)
        targets = inputs["token_ids"]
        expected_loss = -ops.take_along_axis(
            ops.log_softmax(logits), targets[..., None], axis=-1
        )[..., 0]
        self.assertAllClose(
            model.score(inputs, scoring_mode="loss", target_ids=targets),
            expected_loss,
            atol=_atol(),
            rtol=0,
        )
        self.run_model_saving_test(
            cls=GlmOcrCausalLM,
            init_kwargs=self.image_kwargs,
            input_data=inputs,
            atol=_atol(),
            rtol=0,
        )

    def test_cache_matches_full_forward_after_image(self):
        model = GlmOcrCausalLM(**self.image_kwargs)
        prompt = "a" + _IMAGE + "b"
        inputs = model.preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [self.other_image]},
            sequence_length=10,
        )
        model.preprocessor = None
        cached_logits = []
        call_with_cache = model.call_with_cache

        def capture(*args, **kwargs):
            output = call_with_cache(*args, **kwargs)
            cached_logits.append(output[0])
            return output

        with patch.object(model, "call_with_cache", wraps=capture):
            outputs = model.generate(inputs, stop_token_ids=None)
        self.assertLen(cached_logits, 2)
        extended = self.image_kwargs["preprocessor"].generate_preprocess(
            {"prompts": [prompt + "a"], "images": [self.other_image]},
            sequence_length=10,
        )
        extended["token_ids"] = outputs["token_ids"]
        self.assertAllClose(
            cached_logits[1], model(extended)[:, 8:9], atol=_atol(), rtol=0
        )

    @pytest.mark.skipif(
        torch is None, reason="Requires torch and transformers."
    )
    def test_hf_logits_and_greedy_generation(self):
        config = GlmOcrConfig(
            image_token_id=31,
            tie_word_embeddings=False,
            text_config={
                "vocab_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "hidden_size": 16,
                "intermediate_size": 32,
                "pad_token_id": 3,
                "tie_word_embeddings": False,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                },
            },
            vision_config={
                **_VISION_KWARGS,
                "temporal_patch_size": 2,
                "rms_norm_eps": 0.01,
                "hidden_act": "silu",
                "attention_bias": True,
            },
            attn_implementation="eager",
        )
        torch.manual_seed(239)
        hf = GlmOcrForConditionalGeneration(config).eval()
        model = GlmOcrCausalLM(**self.image_kwargs)
        preprocessor = model.preprocessor
        model.preprocessor = None
        backbone = model.backbone
        with torch.no_grad():
            text = hf.model.language_model
            hf.lm_head.weight.mul_(5)
            text.embed_tokens.weight.mul_(1.25)
            _copy_vision_weights(backbone.vision_encoder, hf.model.visual)
            backbone.token_embedding.embeddings.assign(text.embed_tokens.weight)
            backbone.token_embedding.reverse_embeddings.assign(
                hf.lm_head.weight.T
            )
            for layer, hf_layer in zip(
                backbone.transformer_layers, text.layers
            ):
                _copy_weights(layer, hf_layer)
            backbone.layer_norm.scale.assign(text.norm.weight)

        prompts = ["a" + _IMAGE + "b", "abababab" + _IMAGE + "a"]
        images = [self.image, self.other_image]
        lengths = [6, 15]
        patch_counts = [8, 16]
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                lengths_batch = lengths[:batch_size]
                width = max(lengths_batch)
                inputs = preprocessor.generate_preprocess(
                    {
                        "prompts": prompts[:batch_size],
                        "images": images[:batch_size],
                    },
                    sequence_length=width + 12,
                )
                self.assertAllEqual(
                    ops.sum(ops.cast(inputs["padding_mask"], "int32"), axis=1),
                    lengths_batch,
                )
                right_ids = ops.convert_to_numpy(inputs["token_ids"])
                left_ids = np.full((batch_size, width), 3, dtype="int64")
                mask = np.zeros_like(left_ids)
                for i, length in enumerate(lengths_batch):
                    left_ids[i, -length:] = right_ids[i, :length]
                    mask[i, -length:] = 1
                patches = ops.convert_to_numpy(inputs["pixel_values"])
                patches = np.concatenate(
                    [patches[i, : patch_counts[i]] for i in range(batch_size)]
                )
                hf_ids = torch.tensor(left_ids)
                # HF expects both frames of each still-image patch.
                hf_inputs = {
                    "input_ids": hf_ids,
                    "attention_mask": torch.tensor(mask),
                    "mm_token_type_ids": (hf_ids == 31).int(),
                    "pixel_values": torch.tensor(patches)
                    .repeat(1, 2, 1, 1, 1)
                    .permute(0, 4, 1, 2, 3)
                    .flatten(1),
                    "image_grid_thw": torch.as_tensor(
                        ops.convert_to_numpy(inputs["image_grid_thw"])[:, 0]
                    ),
                }
                with torch.no_grad():
                    expected = hf(**hf_inputs, use_cache=False).logits
                    generation = hf.generate(
                        **hf_inputs,
                        max_new_tokens=12,
                        eos_token_id=None,
                        pad_token_id=3,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                actual = ops.convert_to_numpy(model(inputs))
                self.assertGreater(expected.abs().max().item(), 1.0)
                for i, length in enumerate(lengths_batch):
                    self.assertAllClose(
                        actual[i, :length],
                        expected[i, -length:],
                        atol=_atol(),
                        rtol=0,
                    )

                step_logits = []
                call_with_cache = model.call_with_cache

                def capture(*args, **kwargs):
                    output = call_with_cache(*args, **kwargs)
                    step_logits.append(output[0])
                    return output

                with patch.object(model, "call_with_cache", wraps=capture):
                    output = model.generate(inputs, stop_token_ids=None)
                generated = output["token_ids"]
                scores = ops.stack(step_logits, axis=1)
                for i, length in enumerate(lengths_batch):
                    tokens = generation.sequences[i, -12:]
                    self.assertGreater(torch.unique(tokens).numel(), 1)
                    self.assertAllEqual(
                        generated[i, length : length + 12], tokens
                    )
                    top2 = torch.stack(generation.scores)[:, i].topk(2).values
                    self.assertGreater(
                        (top2[:, 0] - top2[:, 1]).min().item(), _atol()
                    )
                    offset = length - min(lengths_batch)
                    self.assertAllClose(
                        scores[i, offset : offset + 12, 0],
                        torch.stack(generation.scores)[:, i],
                        atol=_atol(),
                        rtol=0,
                    )
