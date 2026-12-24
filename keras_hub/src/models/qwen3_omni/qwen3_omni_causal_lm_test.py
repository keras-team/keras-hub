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
from keras_hub.src.samplers.greedy_sampler import GreedySampler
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

    def _media_preprocessor(self, sequence_length=24, min_length=1600):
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
                min_length=min_length,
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
        self.run_generate_test(
            cls=Qwen3OmniCausalLM,
            init_kwargs=self.init_kwargs,
            prompt=" airplane at airport",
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

    @pytest.mark.tf_only
    def test_tf_data_audio_predict_matches_eager_batches(self):
        from keras_hub.src.utils.tensor_utils import tf

        audio_converter = Qwen3OmniAudioConverter(num_mels=8)
        preprocessor = Qwen3OmniCausalLMPreprocessor(
            self.preprocessor.tokenizer,
            audio_converter=audio_converter,
            sequence_length=32,
        )
        audio_encoder = Qwen3ASRAudioEncoder(
            num_mel_bins=8,
            num_layers=1,
            num_attention_heads=2,
            intermediate_dim=16,
            d_model=8,
            n_window=50,
            n_window_infer=100,
            downsample_hidden_size=4,
            max_position_embeddings=13,
            pad_to_longest_chunk=True,
        )
        backbone = Qwen3OmniBackbone(
            **self.text_kwargs,
            audio_encoder=audio_encoder,
            audio_projector=Qwen3ASRMultiModalProjector(
                d_model=8, output_dim=16
            ),
        )
        rng = np.random.RandomState(0)
        lengths = (4800, 3200, 6400, 1600)
        waves = [
            rng.uniform(-1, 1, size=(length,)).astype("float32")
            for length in lengths
        ]
        prompt = "<|audio_pad|>"
        expected = []
        for wave in waves:
            inputs = preprocessor.generate_preprocess(
                {"prompts": [prompt], "audio": [[wave]]}
            )
            expected.append(ops.convert_to_numpy(backbone(inputs)))
        inputs = preprocessor.generate_preprocess(
            {"prompts": [" airplane"], "audio": np.zeros((1, 0, 0))}
        )
        expected.append(ops.convert_to_numpy(backbone(inputs)))

        def data():
            for wave in waves:
                yield {
                    "prompts": tf.constant([prompt]),
                    "audio": tf.constant(wave[None, None, :]),
                }
            yield {
                "prompts": tf.constant([" airplane"]),
                "audio": tf.zeros((1, 0, 0), tf.float32),
            }

        dataset = tf.data.Dataset.from_generator(
            data,
            output_signature={
                "prompts": tf.TensorSpec((1,), tf.string),
                "audio": tf.TensorSpec((1, None, None), tf.float32),
            },
        )
        dataset = dataset.map(
            lambda batch: preprocessor.generate_preprocess(batch)
        )
        predicted = backbone.predict(dataset, verbose=0)
        self.assertEqual(predicted.shape, (5, 32, 16))
        for i, expected_batch in enumerate(expected):
            self.assertAllClose(
                predicted[i : i + 1],
                expected_batch,
                atol=_atol(1e-5),
                rtol=1e-5,
            )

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
            {
                "vision_embeddings": None,
                "deepstack_features": [],
                "vision_indices": None,
                "audio_embeddings": audio_embeddings,
                "audio_indices": audio_indices,
            },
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

    @pytest.mark.tf_only
    def test_unequal_prompt_lengths_refeed_audio_features(self):
        class RecordingSampler(GreedySampler):
            def __init__(self):
                super().__init__()
                self.probabilities = []

            def get_next_token(self, probabilities):
                self.probabilities.append(ops.convert_to_numpy(probabilities))
                return super().get_next_token(probabilities)

        preprocessor = self._media_preprocessor()
        causal_lm = self._multimodal_model(preprocessor)
        sampler = RecordingSampler()
        causal_lm.compile(sampler=sampler, run_eagerly=True)
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(3200,))
            .astype("float32")
        )
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        alone = causal_lm.generate({"prompts": prompt, "audio": [audio]})
        alone_probabilities = sampler.probabilities[0][0]

        sampler.probabilities.clear()
        batched = causal_lm.generate(
            {"prompts": [prompt, " air"], "audio": [[audio], []]}
        )
        self.assertEqual(batched[0], alone)
        # The sampler starts at the short row's length, so the long row's
        # first generated token comes `long_length - short_length` steps in.
        long_x = preprocessor.generate_preprocess(
            {"prompts": [prompt], "audio": [[audio]]}
        )
        short_x = preprocessor.generate_preprocess([" air"])
        long_length = int(ops.convert_to_numpy(long_x["padding_mask"])[0].sum())
        short_length = int(
            ops.convert_to_numpy(short_x["padding_mask"])[0].sum()
        )
        step = long_length - short_length
        self.assertAllClose(
            sampler.probabilities[step][0],
            alone_probabilities,
            atol=_atol(1e-5),
            rtol=1e-4,
        )

    def test_early_stopping(self):
        self.run_early_stopping_test(
            cls=Qwen3OmniCausalLM,
            init_kwargs=self.init_kwargs,
            prompt=[" airplane at airport", " airplane"],
        )

    def test_generate_compilation(self):
        self.run_generate_compilation_test(
            cls=Qwen3OmniCausalLM,
            init_kwargs=self.init_kwargs,
            prompt=" airplane at airport",
        )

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

    def test_fit_enters_training_mode(self):
        # With a learning rate of 0, only dropout can change the loss.
        backbone = Qwen3OmniBackbone(**dict(self.text_kwargs, dropout=0.5))
        causal_lm = Qwen3OmniCausalLM(backbone, self.preprocessor)
        causal_lm.compile(optimizer=keras.optimizers.SGD(0.0))
        evaluate = causal_lm.evaluate(self.train_data[0], verbose=0)
        if isinstance(evaluate, list):
            evaluate = evaluate[0]
        fit = causal_lm.fit(self.train_data[0], epochs=1, verbose=0).history[
            "loss"
        ][0]
        self.assertGreater(abs(evaluate - fit), 1e-6)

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

    def test_generate_with_video(self):
        causal_lm = self._multimodal_model(self._media_preprocessor())
        causal_lm.compile(sampler="greedy")
        prompt = "<|vision_start|><|video_pad|><|vision_end|> airplane"
        video = np.random.RandomState(0).randint(
            0, 255, (4, 16, 16, 3), dtype="uint8"
        )
        output = causal_lm.generate(
            {"prompts": prompt, "videos": [video], "video_fps": [2.0]}
        )
        self.assertIn(" airplane", output)
        # 4 frames make 2 temporal patches of 2x2 merged tokens each.
        x = causal_lm.preprocessor.generate_preprocess(
            {"prompts": [prompt], "videos": [[video]], "video_fps": [[2.0]]}
        )
        self.assertAllEqual(x["image_grid_thw"][0], [[2, 4, 4]])

    @pytest.mark.requires_tf
    def test_generate_tf_dataset(self):
        from keras_hub.src.utils.tensor_utils import tf

        causal_lm = self._multimodal_model(self._media_preprocessor())
        causal_lm.compile(sampler="greedy")
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        ds = tf.data.Dataset.from_tensor_slices(
            {
                "prompts": [prompt, prompt],
                "audio": np.zeros((2, 3200), dtype="float32"),
            }
        ).batch(2)
        outputs = causal_lm.generate(ds, max_length=24)
        self.assertEqual(len(outputs), 2)
        self.assertIsInstance(outputs[0], str)

    def test_generate_single_prompt_with_backend_tensor_audio(self):
        causal_lm = self._multimodal_model(self._media_preprocessor())
        causal_lm.compile(sampler="greedy")
        audio_input = ops.convert_to_tensor(
            np.random.uniform(size=(3200,)).astype("float32")
        )
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        output = causal_lm.generate({"prompts": prompt, "audio": audio_input})
        self.assertIsInstance(output, str)

    @pytest.mark.requires_tf
    def test_batched_inputs_are_decided_by_prompts(self):
        from keras_hub.src.utils.tensor_utils import tf

        causal_lm = self._multimodal_model(self._media_preprocessor())
        video = np.zeros((4, 16, 16, 3), dtype="uint8")
        fps = tf.constant(2.0)
        batches, input_is_scalar = causal_lm._normalize_generate_inputs(
            {"prompts": ["airplane"], "videos": [[video]], "video_fps": fps}
        )
        self.assertFalse(input_is_scalar)
        self.assertIs(batches[0]["video_fps"], fps)

    @pytest.mark.skipif(
        keras.config.backend() == "jax",
        reason="jax traces the sampler loop, so no probability capture.",
    )
    def test_generate_media_with_beam_sampler_after_shorter_prompt(self):
        class RecordingBeamSampler(BeamSampler):
            def __init__(self, num_beams):
                super().__init__(num_beams=num_beams)
                self.probabilities = []

            def compute_probabilities(self, logits):
                probabilities = super().compute_probabilities(logits)
                self.probabilities.append(ops.convert_to_numpy(probabilities))
                return probabilities

        causal_lm = self._multimodal_model(self._media_preprocessor())
        sampler = RecordingBeamSampler(num_beams=2)
        causal_lm.compile(sampler=sampler, run_eagerly=True)
        prompt = (
            " airplane at airport <|vision_start|><|image_pad|><|vision_end|>"
            " airplane"
        )
        image = np.random.RandomState(0).randint(
            0, 255, (16, 16, 3), dtype="uint8"
        )
        step_probabilities = []
        for row_image in (image, 255 - image):
            sampler.probabilities.clear()
            output = causal_lm.generate(
                {"prompts": [" airplane", prompt], "images": [[], [row_image]]}
            )[1]
            self.assertTrue(output.startswith(" airplane at airport"))
            step_probabilities.append(list(sampler.probabilities))
        beams_flat, beams_media = [], []
        for first, second in zip(*step_probabilities):
            beams_flat.append(np.abs(first[:2] - second[:2]).max())
            beams_media.append(np.abs(first[2:] - second[2:]).max())
        self.assertEqual(max(beams_flat), 0.0)
        self.assertGreater(max(beams_media), 1e-6)

    def test_cache_matches_full_forward_multimodal(self):
        preprocessor = self._media_preprocessor(sequence_length=24)
        # No preprocessor on the model: the inputs are preprocessed already.
        causal_lm = self._multimodal_model()
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        )
        rng = np.random.RandomState(0)
        image = rng.randint(0, 255, (16, 16, 3), dtype="uint8")
        audio = rng.uniform(-1, 1, size=(5120,)).astype("float32")
        inputs = preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [[image]], "audio": [[audio]]}
        )
        numpy_inputs = {k: ops.convert_to_numpy(v) for k, v in inputs.items()}
        prompt_length = int(numpy_inputs["padding_mask"][0].sum())
        media = causal_lm._media_features(inputs)
        new_token = np.array([[7]], dtype="int32")
        token_ids = numpy_inputs["token_ids"].copy()
        token_ids[0, prompt_length] = 7
        position_ids = ops.transpose(numpy_inputs["position_ids"], (0, 2, 1))
        embeddings, updates = causal_lm._embed_prompt(token_ids, media)
        _, cache = causal_lm._build_cache(
            token_ids,
            numpy_inputs["padding_mask"],
            position_ids,
            embeddings=embeddings,
            deepstack_updates=updates,
        )
        prompt_max = int(numpy_inputs["position_ids"][0, :prompt_length].max())
        delta = prompt_max + 1 - prompt_length
        step_positions = np.full((1, 3, 1), prompt_length + delta, "int32")
        logits, _, _ = causal_lm.call_with_cache(
            new_token, cache, prompt_length, position_ids=step_positions
        )

        full = dict(numpy_inputs)
        full["padding_mask"] = numpy_inputs["padding_mask"].copy()
        full["padding_mask"][0, prompt_length] = True
        full["token_ids"] = token_ids
        full["position_ids"] = numpy_inputs["position_ids"].copy()
        full["position_ids"][0, prompt_length] = prompt_length + delta
        full_logits = causal_lm.predict_on_batch(
            {
                k: v.astype("int32") if k == "padding_mask" else v
                for k, v in full.items()
            }
        )
        self.assertAllClose(
            logits[:, 0],
            full_logits[:, prompt_length],
            atol=_atol(1e-4),
            rtol=1e-4,
        )

    def test_generate_multimodal_matches_full_forward(self):
        preprocessor = self._media_preprocessor(sequence_length=24)
        causal_lm = self._multimodal_model()
        causal_lm.compile(sampler="greedy")
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        )
        rng = np.random.RandomState(0)
        image = rng.randint(0, 255, (16, 16, 3), dtype="uint8")
        audio = rng.uniform(-1, 1, size=(5120,)).astype("float32")
        media_inputs = {
            "prompts": [prompt],
            "images": [[image]],
            "audio": [[audio]],
        }
        inputs = preprocessor.generate_preprocess(media_inputs)
        outputs = causal_lm.generate(inputs, stop_token_ids=None)
        generated = ops.convert_to_numpy(outputs["token_ids"])

        # Greedy decoding without a cache, one token at a time.
        numpy_inputs = {k: ops.convert_to_numpy(v) for k, v in inputs.items()}
        max_length = numpy_inputs["token_ids"].shape[1]
        prompt_length = int(numpy_inputs["padding_mask"][0].sum())
        prompt_max = int(numpy_inputs["position_ids"][0, :prompt_length].max())
        delta = prompt_max + 1 - prompt_length
        token_ids = numpy_inputs["token_ids"].copy()
        position_ids = numpy_inputs["position_ids"].copy()
        padding_mask = numpy_inputs["padding_mask"].astype("int32")
        for i in range(prompt_length, max_length):
            padding_mask[0, i] = 1
            position_ids[0, i] = i + delta
            step_inputs = dict(numpy_inputs)
            step_inputs.update(
                token_ids=token_ids,
                padding_mask=padding_mask,
                position_ids=position_ids,
            )
            logits = causal_lm.predict_on_batch(step_inputs)
            token_ids[0, i] = int(np.argmax(logits[0, i - 1]))
        self.assertAllEqual(generated, token_ids)

    def test_generate_audio_clip_shorter_than_one_chunk(self):
        preprocessor = self._media_preprocessor(min_length=0)
        causal_lm = self._multimodal_model(preprocessor)
        causal_lm.compile(sampler="greedy")
        prompt = "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        audio = (
            np.random.RandomState(0)
            .uniform(-1, 1, size=(1280,))
            .astype("float32")
        )
        output = causal_lm.generate({"prompts": prompt, "audio": [audio]})
        self.assertIsInstance(output, str)
        self.assertTrue(output.startswith(" airplane"))
        x = preprocessor.generate_preprocess(
            {"prompts": [prompt], "audio": [[audio]]}
        )
        audio_id = self.preprocessor.tokenizer.token_to_id("<|audio_pad|>")
        token_ids = ops.convert_to_numpy(x["token_ids"])[0]
        self.assertEqual(int((token_ids == audio_id).sum()), 1)
        self.assertAllEqual(x["audio_lengths"], [8])

    def test_fit_with_media(self):
        preprocessor = self._media_preprocessor()
        causal_lm = self._multimodal_model(preprocessor)
        prompt = (
            "<|vision_start|><|image_pad|><|video_pad|><|vision_end|>"
            "<|audio_start|><|audio_pad|><|audio_end|> airplane"
        )
        rng = np.random.RandomState(0)
        image = rng.randint(0, 255, (16, 16, 3), dtype="uint8")
        video = rng.randint(0, 255, (4, 16, 16, 3), dtype="uint8")
        audio = rng.uniform(-1, 1, size=(3200,)).astype("float32")
        x = {
            "prompts": [prompt] * 2,
            "images": [[image], [image]],
            "videos": [[video], [video]],
            "audio": [[audio], [audio]],
            "video_fps": [[2.0], [2.0]],
        }
        embedding = causal_lm.backbone.token_embedding.embeddings
        patch_kernel = causal_lm.backbone.vision_encoder.patch_embed.proj.kernel
        audio_kernel = causal_lm.backbone.audio_encoder.conv2d1.kernel
        projector_kernel = causal_lm.backbone.audio_projector.linear_1.kernel
        old_embedding = ops.convert_to_numpy(embedding)
        old_patch_kernel = ops.convert_to_numpy(patch_kernel)
        old_audio_kernel = ops.convert_to_numpy(audio_kernel)
        old_projector_kernel = ops.convert_to_numpy(projector_kernel)
        causal_lm.fit(x=x, batch_size=2, epochs=1, verbose=0)
        self.assertNotAllClose(old_embedding, ops.convert_to_numpy(embedding))
        # The loss reaches the vision encoder through the injected features.
        self.assertNotAllClose(
            old_patch_kernel, ops.convert_to_numpy(patch_kernel)
        )
        # And the audio tower through the audio embeddings.
        self.assertNotAllClose(
            old_audio_kernel, ops.convert_to_numpy(audio_kernel)
        )
        self.assertNotAllClose(
            old_projector_kernel, ops.convert_to_numpy(projector_kernel)
        )

    @pytest.mark.large
    def test_saved_model_multimodal(self):
        backbone = self._multimodal_model(tie_word_embeddings=True).backbone
        self.assertTrue(backbone.tie_word_embeddings)
        preprocessor = self._media_preprocessor(sequence_length=32)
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
        input_data = preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [[image]], "audio": [[audio]]}
        )
        self.run_model_saving_test(
            cls=Qwen3OmniCausalLM,
            init_kwargs={
                "backbone": backbone,
                "preprocessor": preprocessor,
            },
            input_data=input_data,
        )
