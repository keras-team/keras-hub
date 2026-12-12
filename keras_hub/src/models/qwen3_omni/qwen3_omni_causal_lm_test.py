from unittest.mock import patch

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
from keras_hub.src.models.qwen3_omni.qwen3_omni_audio_converter import (
    Qwen3OmniAudioConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_causal_lm import (
    Qwen3OmniCausalLM,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_causal_lm_preprocessor import (
    Qwen3OmniCausalLMPreprocessor,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_image_converter import (
    Qwen3OmniImageConverter,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_tokenizer import (
    Qwen3OmniTokenizer,
)
from keras_hub.src.models.qwen3_omni.qwen3_omni_video_converter import (
    Qwen3OmniVideoConverter,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_vision_encoder import (
    Qwen3VLVisionEncoder,
)
from keras_hub.src.samplers.beam_sampler import BeamSampler
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu

SEQUENCE_LENGTH = 12


def _atol(cpu):
    # GPU kernels differ from the CPU ones by up to ~1e-3 in float32.
    return 2e-3 if running_on_gpu() else cpu


class Qwen3OmniCausalLMTest(TestCase):
    def setUp(self):
        self.merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i"]
        self.merges += ["p l", "n e", "Ġa t", "p o", "r t", "Ġt h"]
        self.merges += ["ai r", "pl a", "po rt", "Ġai r", "Ġa i"]
        self.merges += ["pla ne"]
        self.vocab = []
        for merge in self.merges:
            a, b = merge.split(" ")
            self.vocab.extend([a, b, a + b])
        self.vocab += ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
        self.vocab += ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
        self.vocab += ["<|video_pad|>", "<|audio_start|>", "<|audio_end|>"]
        self.vocab += ["<|audio_pad|>", "<think>", "!"]
        self.vocab = sorted(set(self.vocab))
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        self.preprocessor = Qwen3OmniCausalLMPreprocessor(
            Qwen3OmniTokenizer(vocabulary=self.vocab, merges=self.merges),
            sequence_length=SEQUENCE_LENGTH,
        )
        self.text_kwargs = {
            "vocabulary_size": self.preprocessor.tokenizer.vocabulary_size(),
            "num_layers": 3,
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
        self.backbone = Qwen3OmniBackbone(**self.text_kwargs)
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }
        self.train_data = ([" airplane at airport", " airplane at airport"],)
        self.input_data = self.preprocessor(*self.train_data)[0]

    def _multimodal_model(self, preprocessor=None, tie_word_embeddings=False):
        vision_encoder = Qwen3VLVisionEncoder(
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
        # `n_window=8` chunks the frames by 16, and three stride-2 convs
        # compress each chunk to 2 output rows.
        audio_encoder = Qwen3ASRAudioEncoder(
            num_mel_bins=8,
            num_layers=1,
            num_attention_heads=2,
            intermediate_dim=16,
            d_model=8,
            n_window=8,
            n_window_infer=16,
            downsample_hidden_size=4,
            max_position_embeddings=4,
            pad_to_longest_chunk=True,
        )
        audio_projector = Qwen3ASRMultiModalProjector(d_model=8, output_dim=16)
        backbone = Qwen3OmniBackbone(
            **self.text_kwargs,
            tie_word_embeddings=tie_word_embeddings,
            vision_encoder=vision_encoder,
            audio_encoder=audio_encoder,
            audio_projector=audio_projector,
        )
        model = Qwen3OmniCausalLM(backbone, preprocessor)
        # Default weights make attention nearly uniform and hide errors.
        rng = np.random.RandomState(0)
        model.set_weights([0.3 * rng.randn(*w.shape) for w in model.weights])
        return model

    def _media_preprocessor(self, sequence_length=24):
        image_converter = Qwen3OmniImageConverter(
            patch_size=4,
            temporal_patch_size=2,
            merge_size=2,
            min_pixels=64,
            max_pixels=1024,
        )
        return Qwen3OmniCausalLMPreprocessor(
            self.preprocessor.tokenizer,
            image_converter=image_converter,
            video_converter=Qwen3OmniVideoConverter(
                image_converter=image_converter,
                min_pixels=64,
                max_pixels=1024,
            ),
            audio_converter=Qwen3OmniAudioConverter(
                num_mels=8,
                n_window=8,
                min_length=1600,
            ),
            sequence_length=sequence_length,
        )

    def test_causal_lm_basics(self):
        self.run_task_test(
            cls=Qwen3OmniCausalLM,
            init_kwargs=self.init_kwargs,
            train_data=self.train_data,
            expected_output_shape=(
                2,
                SEQUENCE_LENGTH,
                self.text_kwargs["vocabulary_size"],
            ),
        )

    def test_generate(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        # String input.
        prompt = " airplane at airport"
        output = causal_lm.generate(" airplane at airport")
        self.assertTrue(prompt in output)
        # Int tensor input.
        prompt_ids = self.preprocessor.generate_preprocess([prompt])
        causal_lm.preprocessor = None
        outputs = causal_lm.generate(prompt_ids, stop_token_ids=None)
        self.assertAllEqual(
            outputs["token_ids"][:, :5],
            prompt_ids["token_ids"][:, :5],
        )
        self.assertAllEqual(
            outputs["padding_mask"][:, :5],
            prompt_ids["padding_mask"][:, :5],
        )

    def test_pad_token_in_prompt_padding_does_not_stop(self):
        # `<|endoftext|>` is both the pad token and `end_token2`.
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        rng = np.random.RandomState(0)
        causal_lm.set_weights(
            [0.3 * rng.randn(*w.shape) for w in causal_lm.weights]
        )
        causal_lm.compile(sampler="greedy")
        end_token2_id = self.preprocessor.tokenizer.end_token2_id
        self.assertEqual(
            end_token2_id, self.preprocessor.tokenizer.pad_token_id
        )
        x = self.preprocessor.generate_preprocess([" airplane at airport"])
        causal_lm.preprocessor = None
        free = causal_lm.generate(x, stop_token_ids=None)
        stopped = causal_lm.generate(x, stop_token_ids=[end_token2_id])
        length = int(np.sum(ops.convert_to_numpy(x["padding_mask"])))
        tokens = ops.convert_to_numpy(free["token_ids"])[0, length:]
        ends = np.flatnonzero(tokens == end_token2_id)
        # Generation runs up to the first generated stop token.
        generated = ends[0] + 1 if len(ends) else len(tokens)
        self.assertGreater(generated, 1)
        mask = ops.convert_to_numpy(stopped["padding_mask"])[0, length:]
        self.assertEqual(int(mask.sum()), generated)
        self.assertAllEqual(
            ops.convert_to_numpy(stopped["token_ids"])[0, length:][mask],
            tokens[:generated],
        )

    def test_generate_text_only_on_multimodal_backbone(self):
        causal_lm = self._multimodal_model(self.preprocessor)
        prompt = " airplane at airport"
        output = causal_lm.generate(prompt)
        self.assertTrue(prompt in output)

    def test_generate_with_beam_sampler(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        rng = np.random.RandomState(0)
        # Larger weights keep the beams on text tokens: with small weights
        # the special tokens dominate and generation stops at once.
        causal_lm.set_weights(
            [0.5 * rng.randn(*w.shape) for w in causal_lm.weights]
        )
        causal_lm.compile(sampler=BeamSampler(num_beams=2))
        # Prompts of equal length. `BeamSampler` does not give the same row
        # for prompts of unequal length.
        prompts = [" airplane at airport", " airport at airplane"]
        outputs = causal_lm.generate(prompts)
        self.assertEqual(len(outputs), 2)
        for prompt, output in zip(prompts, outputs):
            self.assertTrue(output.startswith(prompt))
            self.assertGreater(len(output), len(prompt))
            # Batch rows must not depend on each other.
            self.assertEqual(causal_lm.generate(prompt), output)

    def test_generate_single_prompt_with_media(self):
        preprocessor = self._media_preprocessor()
        causal_lm = self._multimodal_model(preprocessor)
        causal_lm.compile(sampler="greedy")
        prompt = "<|vision_start|><|image_pad|><|vision_end|> airplane"
        image = np.random.RandomState(0).randint(
            0, 255, (16, 16, 3), dtype="uint8"
        )
        single = causal_lm.generate({"prompts": prompt, "images": [image]})
        reordered = causal_lm.generate({"images": [image], "prompts": prompt})
        batched = causal_lm.generate({"prompts": [prompt], "images": [[image]]})
        self.assertIsInstance(single, str)
        self.assertIsInstance(reordered, str)
        self.assertEqual(single, reordered)
        self.assertEqual([single], batched)
        # Bytes prompts and `None` entries are single prompts too, and the
        # caller's dict is left as it was.
        inputs = {"prompts": prompt.encode(), "images": [image], "videos": None}
        self.assertEqual(causal_lm.generate(inputs), single)
        self.assertEqual(inputs["prompts"], prompt.encode())
        self.assertIsNone(inputs["videos"])
        # So is a 0D NumPy prompt.
        inputs = {"prompts": np.array(prompt), "images": [image]}
        self.assertEqual(causal_lm.generate(inputs), single)

    def test_generate_with_audio(self):
        preprocessor = self._media_preprocessor()
        causal_lm = self._multimodal_model(preprocessor)
        causal_lm.compile(sampler="greedy")
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        single = causal_lm.generate({"prompts": prompt, "audio": [audio]})
        self.assertIsInstance(single, str)
        self.assertTrue(single.startswith(" airplane"))
        batched = causal_lm.generate({"prompts": [prompt], "audio": [[audio]]})
        self.assertEqual([single], batched)

    def test_embed_prompt_scatters_audio_embeddings(self):
        # Greedy output with random weights collapses onto the same tokens
        # whatever the input, so the audio interleave is checked on the
        # embeddings themselves: the generation path must place the audio
        # rows at the audio token positions and leave the rest as text.
        causal_lm = self._multimodal_model(self._media_preprocessor())
        backbone = causal_lm.backbone
        token_ids = ops.convert_to_tensor([[3, 4, 5, 6, 7, 8]])
        audio_indices = ops.convert_to_tensor([[2, 3]])
        rng = np.random.RandomState(0)
        audio_embeddings = ops.convert_to_tensor(
            rng.randn(2, backbone.hidden_dim).astype("float32")
        )
        x, _ = causal_lm._embed_prompt(
            token_ids,
            None,
            [],
            None,
            audio_embeddings=audio_embeddings,
            audio_indices=audio_indices,
        )
        x = ops.convert_to_numpy(x)[0]
        text = ops.convert_to_numpy(backbone.token_embedding(token_ids))[0]
        audio_embeddings = ops.convert_to_numpy(audio_embeddings)
        for pos in (0, 1, 4, 5):
            self.assertAllClose(x[pos], text[pos], atol=_atol(1e-5))
        self.assertAllClose(x[2], audio_embeddings[0], atol=_atol(1e-5))
        self.assertAllClose(x[3], audio_embeddings[1], atol=_atol(1e-5))

    def test_generate_with_image_and_audio(self):
        preprocessor = self._media_preprocessor(sequence_length=32)
        causal_lm = self._multimodal_model(preprocessor)
        causal_lm.compile(sampler="greedy")
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        )
        image = np.random.RandomState(0).randint(
            0, 255, (16, 16, 3), dtype="uint8"
        )
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        output = causal_lm.generate(
            {"prompts": prompt, "images": [image], "audio": [audio]}
        )
        self.assertIsInstance(output, str)
        self.assertTrue(output.startswith(" airplane"))

    def test_generate_media_with_beam_sampler(self):
        causal_lm = self._multimodal_model(self._media_preprocessor())
        causal_lm.compile(sampler=BeamSampler(num_beams=2))
        prompt = "<|vision_start|><|image_pad|><|vision_end|> airplane"
        rng = np.random.RandomState(0)
        images = [rng.randint(0, 255, (16, 16, 3), dtype="uint8")] * 2
        images[1] = 255 - images[1]
        # Prompts of equal length. `BeamSampler` scores the re-fed prompt
        # slots of the longer prompts in a batch, so only those match the
        # single prompt runs.
        outputs = causal_lm.generate(
            {"prompts": [prompt, prompt], "images": [[images[0]], [images[1]]]}
        )
        self.assertLen(outputs, 2)
        for image, output in zip(images, outputs):
            # The output drops the special tokens of the prompt.
            self.assertTrue(output.startswith(" airplane"))
            self.assertGreater(len(output), len(" airplane"))
            # Each beam keeps its own sample's vision features.
            single = causal_lm.generate({"prompts": prompt, "images": [image]})
            self.assertEqual(single, output)

    def test_unequal_prompt_lengths_keep_media_features(self):
        causal_lm = self._multimodal_model(self._media_preprocessor())
        causal_lm.compile(sampler="greedy")
        image = np.random.RandomState(0).randint(
            0, 255, (16, 16, 3), dtype="uint8"
        )
        prompt = "<|vision_start|><|image_pad|><|vision_end|> airplane"
        alone = causal_lm.generate({"prompts": prompt, "images": [image]})
        # A short text prompt makes the sampler re-feed the image slots of
        # the longer row, which must keep their vision features.
        batched = causal_lm.generate(
            {"prompts": [" air", prompt], "images": [[], [image]]}
        )
        self.assertEqual(len(batched), 2)
        self.assertEqual(batched[1], alone)

        # Same for audio: the re-fed slots must keep their audio features.
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        alone = causal_lm.generate({"prompts": prompt, "audio": [audio]})
        batched = causal_lm.generate(
            {"prompts": [" air", prompt], "audio": [[], [audio]]}
        )
        self.assertEqual(len(batched), 2)
        self.assertEqual(batched[1], alone)

    def test_generate_strip_prompt(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        prompt = " airplane at airport"
        output = causal_lm.generate(prompt, strip_prompt=True)
        self.assertFalse(output.startswith(prompt))

    def test_early_stopping(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        call_with_cache = causal_lm.call_with_cache

        def wrapper(*args, **kwargs):
            logits, hidden_states, cache = call_with_cache(*args, **kwargs)
            index = self.preprocessor.tokenizer.end_token_id
            update = ops.ones_like(logits)[:, :, index] * 1.0e9
            update = ops.expand_dims(update, axis=-1)
            logits = ops.slice_update(logits, (0, 0, index), update)
            return logits, hidden_states, cache

        with patch.object(causal_lm, "call_with_cache", wraps=wrapper):
            prompt = [" airplane at airport", " airplane"]
            output = causal_lm.generate(prompt)
            self.assertEqual(prompt, output)

    def test_generate_compilation(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        causal_lm.generate(" airplane at airport")
        first_fn = causal_lm.generate_function
        causal_lm.generate(" airplane at airport")
        second_fn = causal_lm.generate_function
        self.assertEqual(first_fn, second_fn)
        causal_lm.compile(sampler="greedy")
        self.assertIsNone(causal_lm.generate_function)

    def test_score_logits(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        x = self.preprocessor.generate_preprocess(
            [" airplane at airport", " airplane"]
        )
        scores = causal_lm.score(x["token_ids"], x["padding_mask"])
        self.assertEqual(
            ops.shape(scores),
            (2, SEQUENCE_LENGTH, self.preprocessor.tokenizer.vocabulary_size()),
        )
        # Calling the model skips the preprocessor, unlike `predict`. The
        # plain ids get 1D positions, which only differ on padding.
        expected = causal_lm(x)
        mask = ops.convert_to_numpy(x["padding_mask"]).astype(bool)
        self.assertAllClose(
            ops.convert_to_numpy(scores)[mask],
            ops.convert_to_numpy(expected)[mask],
            atol=1e-5,
        )

    def test_score_multimodal_matches_forward(self):
        causal_lm = self._multimodal_model(
            self._media_preprocessor(sequence_length=32)
        )
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        )
        image = np.random.RandomState(0).randint(
            0, 255, (16, 16, 3), dtype="uint8"
        )
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        x = causal_lm.preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [[image]], "audio": [[audio]]}
        )
        # The preprocessor output is a valid `score` call: the media keys
        # are fed to the backbone together with the token ids.
        scores = causal_lm.score(**x)
        expected = causal_lm(x)
        mask = ops.convert_to_numpy(x["padding_mask"]).astype(bool)
        self.assertAllClose(
            ops.convert_to_numpy(scores)[mask],
            ops.convert_to_numpy(expected)[mask],
            atol=_atol(1e-5),
        )

    def test_score_loss(self):
        causal_lm = self._multimodal_model(self._media_preprocessor())
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        x = causal_lm.preprocessor.generate_preprocess(
            {"prompts": [prompt], "audio": [[audio]]}
        )
        target_ids = np.roll(ops.convert_to_numpy(x["token_ids"]), -1, axis=1)
        loss = causal_lm.score(
            **x,
            scoring_mode="loss",
            target_ids=target_ids,
        )
        self.assertEqual(ops.shape(loss), ops.shape(x["token_ids"]))
        logits = causal_lm.score(**x)
        per_token_loss_fn = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction="none"
        )
        expected = per_token_loss_fn(target_ids, logits)
        self.assertAllClose(
            ops.convert_to_numpy(loss),
            ops.convert_to_numpy(expected),
            atol=_atol(1e-5),
        )
        with self.assertRaisesRegex(ValueError, "target_ids"):
            causal_lm.score(x["token_ids"], scoring_mode="loss")

    def test_score_invalid_scoring_mode(self):
        causal_lm = Qwen3OmniCausalLM(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "Unsupported scoring_mode"):
            causal_lm.score(self.input_data["token_ids"], scoring_mode="probs")

    def test_text_only_inputs_with_media_towers(self):
        # The preprocessor has no image or audio converter.
        causal_lm = self._multimodal_model(preprocessor=self.preprocessor)
        vocabulary_size = self.text_kwargs["vocabulary_size"]
        x = {
            "token_ids": np.ones((2, 8), dtype="int32"),
            "padding_mask": np.ones((2, 8), dtype="int32"),
        }
        self.assertEqual(causal_lm(x).shape, (2, 8, vocabulary_size))
        output = causal_lm.predict(self.train_data[0], verbose=0)
        self.assertEqual(output.shape, (2, SEQUENCE_LENGTH, vocabulary_size))
        causal_lm.compile(optimizer="sgd")
        causal_lm.fit(self.train_data[0], epochs=1, verbose=0)

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=Qwen3OmniCausalLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.large
    def test_preset_roundtrip(self):
        causal_lm = self._multimodal_model(
            self._media_preprocessor(sequence_length=32)
        )
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        )
        image = np.random.RandomState(0).randint(
            0, 255, (16, 16, 3), dtype="uint8"
        )
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        x = causal_lm.preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [[image]], "audio": [[audio]]}
        )
        expected = causal_lm(x)

        import os

        preset_dir = os.path.join(self.get_temp_dir(), "preset")
        causal_lm.save_to_preset(preset_dir)
        restored = Qwen3OmniCausalLM.from_preset(preset_dir)
        self.assertAllClose(
            ops.convert_to_numpy(restored(x)),
            ops.convert_to_numpy(expected),
            atol=1e-5,
        )

        # The standalone converter classes resolve on the saved preset.
        from keras_hub.src.layers.preprocessing.audio_converter import (
            AudioConverter,
        )
        from keras_hub.src.layers.preprocessing.image_converter import (
            ImageConverter,
        )
        from keras_hub.src.layers.preprocessing.video_converter import (
            VideoConverter,
        )

        self.assertIsInstance(
            ImageConverter.from_preset(preset_dir), Qwen3OmniImageConverter
        )
        self.assertIsInstance(
            AudioConverter.from_preset(preset_dir), Qwen3OmniAudioConverter
        )
        self.assertIsInstance(
            VideoConverter.from_preset(preset_dir), Qwen3OmniVideoConverter
        )
