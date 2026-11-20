import unittest

import numpy as np

import keras_hub
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_tokenizer import (
    OCR_MARKER_TOKENS,
)


class NoTensorflow(unittest.TestCase):
    def test_backbone_works(self):
        backbone = keras_hub.models.BertBackbone.from_preset(
            "bert_tiny_en_uncased",
        )
        backbone.predict(
            {
                "token_ids": np.ones((4, 128)),
                "padding_mask": np.ones((4, 128)),
                "segment_ids": np.ones((4, 128)),
            }
        )

    def test_tokenizer_works(self):
        # `WordPieceTokenizer` has a pure Python path, so `BertTokenizer` no
        # longer requires tensorflow-text. This previously asserted that
        # `from_preset` raised "pip install tensorflow-text".
        tokenizer = keras_hub.models.BertTokenizer.from_preset(
            "bert_tiny_en_uncased",
        )
        outputs = np.array(tokenizer("the quick brown fox"))
        self.assertEqual(outputs.ndim, 1)
        self.assertGreater(outputs.shape[0], 0)
        self.assertEqual(outputs.dtype, np.int32)
        # Round trip: detokenize and verify we recover the original text.
        decoded = tokenizer.detokenize(outputs)
        self.assertEqual(decoded, "the quick brown fox")

    def test_preprocessor_works(self):
        # Preprocessing layers default to the pure Python path, so model
        # preprocessors can be built and run without tensorflow-text.
        preprocessor = (
            keras_hub.models.BertTextClassifierPreprocessor.from_preset(
                "bert_tiny_en_uncased",
                sequence_length=8,
            )
        )
        x, y = preprocessor(["the quick brown fox"], [1])
        self.assertEqual(np.shape(x["token_ids"]), (1, 8))
        self.assertEqual(np.shape(x["padding_mask"]), (1, 8))
        self.assertEqual(np.shape(x["segment_ids"]), (1, 8))
        self.assertEqual(np.asarray(y).tolist(), [1])

    def test_tf_workflow_errors(self):
        # Explicitly requesting the TensorFlow path raises an informative
        # error on first use rather than at construction time.
        tokenizer = keras_hub.models.BertTokenizer.from_preset(
            "bert_tiny_en_uncased",
            _allow_python_workflow=False,
        )
        with self.assertRaisesRegex(ImportError, "pip install tensorflow-text"):
            tokenizer("the quick brown fox")

    def test_image_converter_works(self):
        # `Gemma4ImageConverter` has `keras.ops` branches for every TensorFlow
        # op, guarded by `in_tf_function()`, so it runs without TensorFlow.
        converter = keras_hub.layers.Gemma4ImageConverter(
            patch_size=4, max_soft_tokens=1
        )
        outputs = converter(np.ones((1, 12, 12, 3), dtype="float32"))
        self.assertIn("pixel_values", outputs)
        self.assertIn("pixel_position_ids", outputs)

    def test_muse_glimmer_generate_preprocess_works(self):
        # The `generate()` path of the MuseGlimmer preprocessor builds the
        # vision inputs without TensorFlow.
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["<|end_of_text|>", "<|begin_of_text|>", "<|eot|>"]
        vocab += ["<|finetune_right_pad|>", "<|image|>"]
        vocab += ["<|image_start|>", "<|image_end|>", "<|vid_start|>"]
        vocab += ["<|vid_end|>", "<|vid_frame_separator|>"]
        vocab = {token: i for i, token in enumerate(sorted(set(vocab)))}
        tokenizer = keras_hub.models.MuseGlimmerTokenizer(
            vocabulary=vocab,
            merges=merges,
            image_token_id=vocab["<|image|>"],
            unsplittable_tokens=["<|image|>"],
        )
        converter = keras_hub.layers.MuseGlimmerImageConverter(
            patch_size=4,
            patch_temporal=2,
            merge_size=2,
            max_image_tokens=64,
            image_mean=0.0,
            image_std=255.0,
        )
        preprocessor = keras_hub.models.MuseGlimmerCausalLMPreprocessor(
            tokenizer=tokenizer,
            image_converter=converter,
            sequence_length=8,
        )
        outputs = preprocessor.generate_preprocess(
            {
                "prompts": "<|image|> airplane",
                "images": np.ones((8, 8, 3), dtype="float32"),
            }
        )
        # An 8x8 image gives 4 patches of `2 * 3 * 4**2` values and one
        # merged vision token.
        self.assertEqual(np.shape(outputs["pixel_values"]), (4, 96))
        self.assertEqual(np.shape(outputs["image_grid_thw"]), (1, 3))
        self.assertEqual(np.shape(outputs["vision_indices"]), (1,))

    def test_muse_glimmer_video_generate_preprocess_works(self):
        # The video layout (frame sampling, timestamps and separators) is
        # also built without TensorFlow.
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += list("Time:0123456789.s")
        vocab += ["<|end_of_text|>", "<|begin_of_text|>", "<|eot|>"]
        vocab += ["<|finetune_right_pad|>", "<|video|>"]
        vocab += ["<|image_start|>", "<|image_end|>", "<|vid_start|>"]
        vocab += ["<|vid_end|>", "<|vid_frame_separator|>"]
        vocab = {token: i for i, token in enumerate(sorted(set(vocab)))}
        tokenizer = keras_hub.models.MuseGlimmerTokenizer(
            vocabulary=vocab,
            merges=merges,
            video_token_id=vocab["<|video|>"],
            unsplittable_tokens=["<|video|>"],
        )
        converter = keras_hub.layers.MuseGlimmerVideoConverter(
            patch_size=4,
            patch_temporal=2,
            merge_size=2,
            fps=2.0,
            num_frames=4,
            max_video_frame_tokens=16,
            image_mean=0.0,
            image_std=255.0,
        )
        preprocessor = keras_hub.models.MuseGlimmerCausalLMPreprocessor(
            tokenizer=tokenizer,
            video_converter=converter,
            sequence_length=64,
        )
        outputs = preprocessor.generate_preprocess(
            {
                "prompts": "<|video|> airplane",
                "videos": np.ones((4, 8, 8, 3), dtype="float32"),
                "video_fps": 2.0,
            }
        )
        # 4 frames give 2 temporal groups with one merged token each.
        self.assertEqual(np.shape(outputs["pixel_values"]), (8, 96))
        self.assertEqual(np.shape(outputs["image_grid_thw"]), (1, 3))
        self.assertEqual(np.shape(outputs["vision_indices"]), (2,))

    def test_seq_2_seq_generate_preprocess_works(self):
        # Without `decoder_text`, the empty decoder prompt is built in Python.
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["<s>", "<pad>", "</s>", "<mask>"]
        vocab = {token: i for i, token in enumerate(sorted(set(vocab)))}
        tokenizer = keras_hub.models.BartTokenizer(
            vocabulary=vocab, merges=merges
        )
        preprocessor = keras_hub.models.BartSeq2SeqLMPreprocessor(
            tokenizer=tokenizer,
            encoder_sequence_length=5,
            decoder_sequence_length=8,
        )
        batched = preprocessor.generate_preprocess([" airplane at airport"])
        self.assertEqual(np.shape(batched["decoder_token_ids"]), (1, 8))
        unbatched = preprocessor.generate_preprocess(" airplane at airport")
        self.assertEqual(np.shape(unbatched["decoder_token_ids"]), (8,))

    def test_whisper_generate_preprocess_works(self):
        # Whisper's audio converter, prefix packing and postprocessing all
        # have a pure Python path.
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab = {token: i for i, token in enumerate(sorted(set(vocab)))}
        special_tokens = {
            token: len(vocab) + i
            for i, token in enumerate(
                [
                    "<|endoftext|>",
                    "<|startoftranscript|>",
                    "<|notimestamps|>",
                    "<|transcribe|>",
                    "<|translate|>",
                ]
            )
        }
        tokenizer = keras_hub.models.WhisperTokenizer(
            vocabulary=vocab, merges=merges, special_tokens=special_tokens
        )
        audio_converter = keras_hub.layers.WhisperAudioConverter(
            num_mels=80, max_audio_length=1
        )
        preprocessor = keras_hub.models.WhisperAudioToTextPreprocessor(
            audio_converter=audio_converter,
            tokenizer=tokenizer,
            decoder_sequence_length=8,
        )
        audio = np.zeros((2, 16000), dtype="float32")
        batched = preprocessor.generate_preprocess(
            {"audio": audio, "text": " airplane"}
        )
        self.assertEqual(np.shape(batched["encoder_features"]), (2, 100, 80))
        self.assertEqual(np.shape(batched["decoder_token_ids"]), (2, 8))
        unbatched = preprocessor.generate_preprocess({"audio": audio[0]})
        self.assertEqual(np.shape(unbatched["decoder_token_ids"]), (8,))
        outputs = preprocessor.generate_postprocess(batched)
        self.assertEqual(outputs, [" airplane", " airplane"])

    def test_tf_only_layer_errors(self):
        # Layers that can only run on the TensorFlow path raise an informative
        # error at construction rather than failing on first call.
        def skip_fn(word):
            return word

        with self.assertRaisesRegex(ImportError, "requires `tensorflow`"):
            keras_hub.layers.RandomDeletion(
                rate=0.5, max_deletions=1, skip_fn=skip_fn
            )

    def _build_unlimited_ocr_causal_lm(self):
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["!", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]
        vocab += ["<｜▁pad▁｜>", "<image>"]
        vocab += list(OCR_MARKER_TOKENS)
        # The characters of the prompt "document parsing."
        vocab += list("document" + "Ġparsing.")
        vocab = {token: i for i, token in enumerate(sorted(set(vocab)))}
        tokenizer = keras_hub.models.UnlimitedOCRTokenizer(
            vocabulary=vocab, merges=merges
        )
        converter = keras_hub.layers.UnlimitedOCRImageConverter(
            global_size=64,
            tile_size=40,
            min_tiles=2,
            max_tiles=6,
            patch_size=8,
            downsample_ratio=4,
        )
        preprocessor = keras_hub.models.UnlimitedOCRCausalLMPreprocessor(
            tokenizer, image_converter=converter, sequence_length=128
        )
        vision_encoder = keras_hub.models.UnlimitedOCRVisionEncoder(
            sam_hidden_dim=16,
            sam_num_layers=2,
            sam_num_heads=2,
            sam_mlp_dim=32,
            sam_output_channels=8,
            sam_patch_size=8,
            sam_image_size=128,
            sam_window_size=4,
            sam_global_attn_indexes=(1,),
            sam_downsample_channels=(12, 16),
            clip_hidden_dim=16,
            clip_num_layers=2,
            clip_num_heads=2,
            clip_intermediate_dim=32,
            clip_image_size=48,
            clip_patch_size=16,
        )
        backbone = keras_hub.models.UnlimitedOCRBackbone(
            vocabulary_size=tokenizer.vocabulary_size(),
            num_layers=2,
            num_query_heads=2,
            hidden_dim=16,
            intermediate_dim=32,
            moe_intermediate_dim=8,
            num_shared_experts=2,
            num_experts=4,
            top_k=2,
            vision_encoder=vision_encoder,
            image_token_id=tokenizer.image_token_id,
            global_image_size=64,
            local_image_size=40,
            sliding_window=128,
        )
        return keras_hub.models.UnlimitedOCRCausalLM(
            backbone=backbone, preprocessor=preprocessor
        )

    def test_unlimited_ocr_generate_works(self):
        causal_lm = self._build_unlimited_ocr_causal_lm()
        # The prompt of the model card, with a page-sized image.
        image = np.random.RandomState(0).randint(0, 256, (900, 700, 3))
        inputs = {
            "prompts": "<image>document parsing.",
            "images": image.astype("float32"),
        }
        # A scalar prompt gives a string, for any order of the keys.
        output = causal_lm.generate(inputs, stop_token_ids=None)
        self.assertIsInstance(output, str)
        self.assertIn("document parsing.", output)
        # The model generates new tokens after the prompt.
        self.assertGreater(len(output), len("document parsing.") + 8)
        output = causal_lm.generate(
            {"images": inputs["images"], "prompts": inputs["prompts"]},
            stop_token_ids=None,
        )
        self.assertIsInstance(output, str)
        # A batch of prompts gives a list.
        output = causal_lm.generate(
            {"prompts": [inputs["prompts"]], "images": [inputs["images"]]},
            stop_token_ids=None,
        )
        self.assertIsInstance(output, list)
        self.assertIn("document parsing.", output[0])
        generated = causal_lm.generate(
            inputs, stop_token_ids=None, strip_prompt=True
        )
        self.assertTrue(generated)
        self.assertNotIn("document parsing.", generated)

    def test_unlimited_ocr_preprocess_and_fit_works(self):
        causal_lm = self._build_unlimited_ocr_causal_lm()
        preprocessor = causal_lm.preprocessor
        image = np.random.RandomState(0).randint(0, 256, (900, 700, 3))
        inputs = {
            "prompts": "<image>document parsing.",
            "images": image.astype("float32"),
        }
        batch = {"prompts": [inputs["prompts"]], "images": [inputs["images"]]}
        # The training path returns `(x, y, sample_weight)`.
        x, y, sample_weight = preprocessor(batch)
        for key in (
            "token_ids",
            "padding_mask",
            "pixel_values",
            "pixel_values_local",
            "patches_grid",
        ):
            self.assertIn(key, x)
        self.assertEqual(np.shape(x["token_ids"]), (1, 128))
        self.assertEqual(np.shape(y), (1, 128))
        self.assertEqual(np.shape(sample_weight), (1, 128))
        # A single sample has no batch axis.
        x, _, _ = preprocessor(inputs)
        self.assertEqual(np.shape(x["token_ids"]), (128,))
        causal_lm.fit(x=batch, batch_size=1, epochs=1, verbose=0)
        # The task also trains on preprocessed data.
        causal_lm.preprocessor = None
        x, y, sample_weight = preprocessor(batch)
        causal_lm.fit(x, y, sample_weight=sample_weight, verbose=0)
