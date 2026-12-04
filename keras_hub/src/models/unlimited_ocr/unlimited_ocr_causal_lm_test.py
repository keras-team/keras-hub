from unittest.mock import patch

import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.unlimited_ocr.unlimited_ocr_backbone import (
    UnlimitedOCRBackbone,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_causal_lm import (
    UnlimitedOCRCausalLM,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_causal_lm_preprocessor import (  # noqa: E501
    UnlimitedOCRCausalLMPreprocessor,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_image_converter import (
    UnlimitedOCRImageConverter,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRExperts,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_tokenizer import (
    UnlimitedOCRTokenizer,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_vision_encoder import (
    UnlimitedOCRVisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.tensor_utils import tf


class UnlimitedOCRCausalLMTest(TestCase):
    def setUp(self):
        super().setUp()
        merges = ["Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e"]
        merges += ["Ġa t", "p o", "r t", "Ġt h", "ai r", "pl a", "po rt"]
        merges += ["Ġai r", "Ġa i", "pla ne"]
        vocab = []
        for merge in merges:
            a, b = merge.split(" ")
            vocab.extend([a, b, a + b])
        vocab += ["!", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]
        vocab += ["<｜▁pad▁｜>", "<image>"]
        vocab += ["<|User|>", "<|Assistant|>", "<|EOT|>"]
        vocab = sorted(set(vocab))
        vocab = dict([(token, i) for i, token in enumerate(vocab)])
        tokenizer = UnlimitedOCRTokenizer(vocabulary=vocab, merges=merges)
        # A 64 pixel view gives 2x2 global tokens. A 40 pixel tile gives 2x2
        # local tokens.
        image_converter = UnlimitedOCRImageConverter(
            global_size=64,
            tile_size=40,
            min_tiles=2,
            max_tiles=6,
            patch_size=8,
            downsample_ratio=4,
        )
        self.preprocessor = UnlimitedOCRCausalLMPreprocessor(
            tokenizer, image_converter=image_converter, sequence_length=40
        )
        self.vocabulary_size = tokenizer.vocabulary_size()
        vision_encoder = UnlimitedOCRVisionEncoder(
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
        self.backbone_kwargs = {
            "vocabulary_size": self.vocabulary_size,
            "num_layers": 2,
            "num_query_heads": 2,
            "hidden_dim": 16,
            "intermediate_dim": 32,
            "moe_intermediate_dim": 8,
            "num_shared_experts": 2,
            "num_experts": 4,
            "top_k": 2,
            "vision_encoder": vision_encoder,
            "image_token_id": tokenizer.image_token_id,
            "global_image_size": 64,
            "local_image_size": 40,
            "sliding_window": 128,
        }
        self.backbone = UnlimitedOCRBackbone(**self.backbone_kwargs)
        self.init_kwargs = {
            "preprocessor": self.preprocessor,
            "backbone": self.backbone,
        }
        # Two 50x100 images. Each has two tiles and 17 image tokens.
        images = np.random.randint(0, 256, (2, 50, 100, 3)).astype("float32")
        self.train_data = (
            {
                "prompts": [
                    "<image>airplane at airport",
                    "<image>airplane",
                ],
                "images": images,
            },
        )
        self.input_data = self.preprocessor(*self.train_data)[0]

    def test_causal_lm_basics(self):
        self.run_task_test(
            cls=UnlimitedOCRCausalLM,
            init_kwargs=self.init_kwargs,
            train_data=self.train_data,
            expected_output_shape=(2, 40, self.vocabulary_size),
        )

    def test_score_matches_forward_pass(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        expected = causal_lm(self.input_data)
        self.assertAllClose(causal_lm.score(self.input_data), expected)

    def test_score_loss_and_intercept(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        token_ids = self.input_data["token_ids"]
        seen = []

        def intercept(x, i):
            seen.append(i)
            return x

        loss = causal_lm.score(
            self.input_data,
            scoring_mode="loss",
            target_ids=token_ids,
            layer_intercept_fn=intercept,
        )
        self.assertEqual(tuple(loss.shape), tuple(token_ids.shape))
        self.assertEqual(seen, [-1, *range(self.backbone.num_layers)])

        logits = causal_lm(self.input_data)
        expected = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction="none"
        )(token_ids, logits)
        self.assertAllClose(loss, expected, atol=1e-5, rtol=1e-5)
        padding_mask = ops.convert_to_numpy(self.input_data["padding_mask"])
        self.assertTrue((padding_mask == 0).any())
        padded_loss = ops.convert_to_numpy(loss)[padding_mask == 0]
        self.assertTrue((padded_loss > 0).all())
        with self.assertRaises(ValueError):
            causal_lm.score(self.input_data, scoring_mode="loss")
        with self.assertRaises(ValueError):
            causal_lm.score(self.input_data, scoring_mode="bad")

    def test_generate_with_images(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        prompt = "<image>airplane at airport"
        output = causal_lm.generate({"prompts": [prompt], "images": [image]})
        # The preprocessor removes the image tokens. The text stays.
        self.assertIn("airplane at airport", output[0])

    def test_generate_scalar_prompt_with_image(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        prompt = "<image>airplane at airport"
        # The result must not depend on the order of the dict keys.
        for inputs in (
            {"prompts": prompt, "images": image},
            {"images": image, "prompts": prompt},
            {"prompts": prompt, "images": [image]},
        ):
            output = causal_lm.generate(inputs)
            self.assertIsInstance(output, str)
            self.assertIn("airplane at airport", output)
        # A list of prompts gives a list.
        output = causal_lm.generate({"prompts": [prompt], "images": [image]})
        self.assertIsInstance(output, list)

    def test_generate_text_only(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        output = causal_lm.generate("airplane at airport")
        self.assertIn("airplane at airport", output)

    def test_generate_strip_prompt(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        prompt = "airplane at airport"
        output = causal_lm.generate(prompt, strip_prompt=True)
        self.assertFalse(output.startswith(prompt))

    def test_generate_matches_full_forward(self):
        self._assert_generate_matches_full_forward(
            UnlimitedOCRCausalLM(**self.init_kwargs)
        )

    def test_generate_matches_full_forward_when_the_prompt_ends_in_an_image(
        self,
    ):
        # The first decode step feeds the last prompt token as plain text.
        # The first generated token must still come from the prefill pass,
        # which merges the image features into that token.
        self._assert_generate_matches_full_forward(
            UnlimitedOCRCausalLM(**self.init_kwargs), prompt="airplane<image>"
        )

    def test_generate_with_grouped_key_value_heads(self):
        # The cache holds one key and value head for the 2 query heads.
        backbone = UnlimitedOCRBackbone(
            **{**self.backbone_kwargs, "num_key_value_heads": 1}
        )
        causal_lm = UnlimitedOCRCausalLM(
            backbone=backbone, preprocessor=self.preprocessor
        )
        _, cache = causal_lm._build_cache(ops.ones((2, 5), dtype="int32"))
        self.assertEqual(tuple(cache.shape), (2, 2, 2, 5, 1, 8))
        self._assert_generate_matches_full_forward(causal_lm)

    def _assert_tokens_are_near_argmax(self, logits, token_ids, prompt_lengths):
        # The cached decode and the full forward pass differ by about 1e-2
        # on a GPU, so a near tie can flip the `argmax`. Check that the logit
        # of each generated token is within a tolerance of the row maximum.
        tolerance = 5e-2 if running_on_gpu() else 1e-4
        for row, length in enumerate(prompt_lengths):
            positions = np.arange(length - 1, token_ids.shape[1] - 1)
            row_logits = logits[row, positions]
            chosen = row_logits[
                np.arange(len(positions)), token_ids[row, positions + 1]
            ]
            gap = row_logits.max(axis=-1) - chosen
            self.assertLessEqual(float(gap.max()), tolerance)

    def _assert_generate_matches_full_forward(
        self, causal_lm, prompt="<image>airplane"
    ):
        # With a window longer than the sequence, the R-SWA equals full
        # causal attention. A greedy generation with the cache must then
        # pick the argmax of the full forward pass at each position. This
        # checks the image merge, the cache and the positions.
        causal_lm.compile(sampler="greedy")
        # Large logits keep the argmax stable across the two code paths.
        # The model must not generate the image token. A full forward pass
        # would merge image features into it, but a decode step would not.
        embedding = causal_lm.backbone.token_embedding.reverse_embeddings
        values = np.random.normal(scale=3.0, size=embedding.shape)
        values[:, self.preprocessor.tokenizer.image_token_id] = 0.0
        embedding.assign(values.astype("float32"))
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        inputs = self.preprocessor.generate_preprocess(
            {"prompts": [prompt], "images": [image]}
        )
        padding_mask = ops.convert_to_numpy(inputs["padding_mask"])
        prompt_length = int(np.sum(padding_mask))
        causal_lm.preprocessor = None
        outputs = causal_lm.generate(inputs, stop_token_ids=None)
        token_ids = ops.convert_to_numpy(outputs["token_ids"])
        full_inputs = dict(inputs)
        full_inputs["token_ids"] = ops.convert_to_tensor(token_ids)
        full_inputs["padding_mask"] = ops.ones_like(inputs["padding_mask"])
        logits = ops.convert_to_numpy(causal_lm(full_inputs))
        self._assert_tokens_are_near_argmax(logits, token_ids, [prompt_length])

    def test_ragged_generate_keeps_image_cache_of_longer_row(self):
        # The short row sets the first decode index. The decode loop then
        # feeds the image placeholders of the long row as plain text. The
        # cache must keep the image features that the prefill wrote.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        causal_lm.compile(sampler="greedy")
        embedding = causal_lm.backbone.token_embedding.reverse_embeddings
        values = np.random.normal(scale=3.0, size=embedding.shape)
        values[:, self.preprocessor.tokenizer.image_token_id] = 0.0
        embedding.assign(values.astype("float32"))
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        inputs = self.preprocessor.generate_preprocess(
            {
                "prompts": ["airplane", "airplane at <image>airport"],
                "images": [image],
            }
        )
        prompt_lengths = ops.convert_to_numpy(inputs["padding_mask"]).sum(
            axis=-1
        )
        placeholder = ops.convert_to_numpy(inputs["token_ids"])[1]
        placeholder = np.flatnonzero(
            placeholder == self.preprocessor.tokenizer.image_token_id
        )
        # The long row has placeholders in the re-fed region.
        self.assertGreater(placeholder.max(), prompt_lengths.min() - 1)
        causal_lm.preprocessor = None
        outputs = causal_lm.generate(inputs, stop_token_ids=None)
        token_ids = ops.convert_to_numpy(outputs["token_ids"])
        full_inputs = dict(inputs)
        full_inputs["token_ids"] = ops.convert_to_tensor(token_ids)
        full_inputs["padding_mask"] = ops.ones_like(inputs["padding_mask"])
        logits = ops.convert_to_numpy(causal_lm(full_inputs))
        self._assert_tokens_are_near_argmax(logits, token_ids, prompt_lengths)

    def test_ragged_contrastive_generate_matches_single_row(self):
        # The contrastive sampler keeps the hidden states of all positions.
        # The decode loop feeds the image placeholders of the long row as
        # plain text. The history must keep the prefill hidden states.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        causal_lm.compile(sampler="contrastive")
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        prompts = ["airplane", "airplane at <image>airport"]
        ragged = self.preprocessor.generate_preprocess(
            {"prompts": prompts, "images": [image]}
        )
        single = self.preprocessor.generate_preprocess(
            {"prompts": prompts[1:], "images": [image]}
        )
        causal_lm.preprocessor = None
        for seed in range(3):
            with self.subTest(seed=seed):
                rng = np.random.RandomState(seed)
                for weight in causal_lm.weights:
                    values = rng.normal(scale=0.5, size=weight.shape)
                    weight.assign(values.astype("float32"))
                ragged_ids = causal_lm.generate(ragged, stop_token_ids=None)
                single_ids = causal_lm.generate(single, stop_token_ids=None)
                self.assertAllEqual(
                    ops.convert_to_numpy(ragged_ids["token_ids"])[1],
                    ops.convert_to_numpy(single_ids["token_ids"])[0],
                )

    def test_ragged_generate_when_the_longer_row_ends_in_an_image(self):
        # The long row ends in an image placeholder. Its first generated
        # token must come from the prefill output at its last prompt token.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        causal_lm.compile(sampler="greedy")
        embedding = causal_lm.backbone.token_embedding.reverse_embeddings
        values = np.random.normal(scale=3.0, size=embedding.shape)
        values[:, self.preprocessor.tokenizer.image_token_id] = 0.0
        embedding.assign(values.astype("float32"))
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        inputs = self.preprocessor.generate_preprocess(
            {
                "prompts": ["airplane", "airplane at <image>"],
                "images": [image],
            }
        )
        prompt_lengths = ops.convert_to_numpy(inputs["padding_mask"]).sum(
            axis=-1
        )
        last_ids = ops.convert_to_numpy(inputs["token_ids"])[
            1, prompt_lengths[1] - 1
        ]
        self.assertEqual(last_ids, self.preprocessor.tokenizer.image_token_id)
        causal_lm.preprocessor = None
        outputs = causal_lm.generate(inputs, stop_token_ids=None)
        token_ids = ops.convert_to_numpy(outputs["token_ids"])
        full_inputs = dict(inputs)
        full_inputs["token_ids"] = ops.convert_to_tensor(token_ids)
        full_inputs["padding_mask"] = ops.ones_like(inputs["padding_mask"])
        logits = ops.convert_to_numpy(causal_lm(full_inputs))
        self._assert_tokens_are_near_argmax(logits, token_ids, prompt_lengths)

    def test_ragged_generate_matches_reference_window_mask(self):
        # The window (3) is shorter than the decode length. The prompts have
        # different lengths, so each row has its own prefill length. The
        # generated tokens must equal the argmax of a full forward pass that
        # uses an explicit R-SWA mask with the prefill length of the row.
        window = 3
        tokenizer = self.preprocessor.tokenizer
        backbone = UnlimitedOCRBackbone(
            **{**self.backbone_kwargs, "sliding_window": window}
        )
        causal_lm = UnlimitedOCRCausalLM(
            backbone=backbone, preprocessor=self.preprocessor
        )
        causal_lm.compile(sampler="greedy")
        # Large logits keep the argmax stable across the two code paths.
        # The image token gets a zero logit, so generation never picks it.
        embedding = backbone.token_embedding.reverse_embeddings
        values = np.random.normal(scale=3.0, size=embedding.shape)
        values[:, tokenizer.image_token_id] = 0.0
        embedding.assign(values.astype("float32"))

        inputs = self.preprocessor.generate_preprocess(
            ["airplane at airport", "airplane"]
        )
        prompt_lengths = ops.convert_to_numpy(inputs["padding_mask"]).sum(
            axis=-1
        )
        self.assertNotEqual(prompt_lengths[0], prompt_lengths[1])
        causal_lm.preprocessor = None
        outputs = causal_lm.generate(inputs, stop_token_ids=None)
        token_ids = ops.convert_to_numpy(outputs["token_ids"])
        sequence_length = token_ids.shape[1]
        self.assertGreater(sequence_length - prompt_lengths.min(), window)

        query = np.arange(sequence_length)[:, None]
        key = np.arange(sequence_length)[None, :]

        def predictions(masks):
            x = backbone.token_embedding(token_ids)
            for layer in backbone.transformer_layers:
                x = layer(x, decoder_attention_mask=np.stack(masks))
            x = backbone.layer_norm(x)
            return ops.convert_to_numpy(
                backbone.token_embedding(x, reverse=True)
            )

        reference_masks = [
            (key <= query) & ((key < length) | (key > query - window))
            for length in prompt_lengths
        ]
        logits = predictions(reference_masks)
        self._assert_tokens_are_near_argmax(logits, token_ids, prompt_lengths)

        # Guard against a window that never applies: full causal attention
        # must give other logits at the decoded positions.
        causal_logits = predictions([key <= query] * 2)
        difference = np.abs(logits[:, -1] - causal_logits[:, -1]).max()
        self.assertGreater(float(difference), 1e-3)

    @pytest.mark.requires_tf
    def test_text_only_predict_evaluate_and_fit(self):
        # A text-only batch has image inputs with a batch size of 0. They go
        # through the compiled `predict`, `evaluate` and `fit` functions.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        prompts = ["airplane at airport", "airplane"]
        ds = tf.data.Dataset.from_tensor_slices(prompts).batch(2)
        output = causal_lm.predict(prompts)
        self.assertEqual(output.shape, (2, 40, self.vocabulary_size))
        self.assertAllClose(causal_lm.predict(ds), output)
        causal_lm.evaluate(ds)
        causal_lm.fit(ds)
        # With split preprocessing.
        preprocessor = causal_lm.preprocessor
        causal_lm.preprocessor = None
        split_ds = ds.map(preprocessor)
        causal_lm.predict(split_ds)
        causal_lm.evaluate(split_ds)
        causal_lm.fit(split_ds)
        causal_lm.preprocessor = preprocessor

    def test_fit_with_jit_compile(self):
        # XLA compiles the whole train step. A page-sized image gives the
        # largest number of tiles. A text-only batch has no images.
        # TODO: Run this test on torch again when CI moves past torch 2.14.1.
        # The test passes on torch 2.13.0 and 2.15.0.
        if keras.config.backend() == "torch":
            self.skipTest(
                "Dynamo raises a `RecursionError` while it traces this model "
                "on torch 2.14.1."
            )
        preprocessor = UnlimitedOCRCausalLMPreprocessor(
            self.preprocessor.tokenizer,
            image_converter=self.preprocessor.image_converter,
            sequence_length=128,
        )
        causal_lm = UnlimitedOCRCausalLM(
            backbone=self.backbone, preprocessor=preprocessor
        )
        causal_lm.compile(jit_compile=True)
        image = np.random.RandomState(0).randint(0, 256, (900, 700, 3))
        page = {
            "prompts": ["<image>airplane at airport"],
            "images": [image.astype("float32")],
        }
        causal_lm.fit(x=page, batch_size=1, epochs=1, verbose=0)
        causal_lm.fit(
            x=["airplane at airport"], batch_size=1, epochs=1, verbose=0
        )

    def test_decode_steps_gather_the_selected_experts(self):
        # The compiled decode step must see a static length of 1. Then the
        # experts layer gathers the selected experts. The prefill pass runs
        # all experts.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        experts_call = UnlimitedOCRExperts.call
        gathered = []

        def wrapper(layer, hidden_states, routing_weights, top_indices=None):
            gathered.append(top_indices is not None)
            return experts_call(
                layer, hidden_states, routing_weights, top_indices
            )

        with patch.object(UnlimitedOCRExperts, "call", wrapper):
            causal_lm.generate("airplane at airport")
        self.assertIn(True, gathered)
        self.assertIn(False, gathered)

    def test_decode_steps_get_the_prompt_length(self):
        # The prefill pass has no prompt length. Every decode step gets the
        # number of prompt tokens of each row for the R-SWA mask.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        call_with_cache = causal_lm.call_with_cache
        calls = []

        def wrapper(*args, **kwargs):
            calls.append(kwargs.get("prefill_length"))
            return call_with_cache(*args, **kwargs)

        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        inputs = self.preprocessor.generate_preprocess(
            {"prompts": ["<image>airplane"], "images": [image]}
        )
        causal_lm.preprocessor = None
        causal_lm.run_eagerly = True
        causal_lm.generate_function = None
        with patch.object(causal_lm, "call_with_cache", wraps=wrapper):
            causal_lm.generate(inputs, stop_token_ids=None)
        self.assertIsNone(calls[0])
        self.assertGreater(len(calls), 1)
        # The loop carries the prompt length, so the value is symbolic on some
        # backends. The R-SWA reference tests check the values.
        for prefill_length in calls[1:]:
            self.assertIsNotNone(prefill_length)
            self.assertEqual(len(prefill_length.shape), 1)

    def test_generate_runs_the_lm_head_once_per_decode_step(self):
        # The prefill pass does not project to logits. Each decode step
        # projects one hidden state per row.
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        embedding = causal_lm.backbone.token_embedding
        embedding_call = embedding.call
        call_with_cache = causal_lm.call_with_cache
        head_ranks = []
        decode_steps = []

        def embedding_wrapper(inputs, reverse=False):
            if reverse:
                head_ranks.append(len(inputs.shape))
            return embedding_call(inputs, reverse=reverse)

        def cache_wrapper(*args, **kwargs):
            if kwargs.get("prefill_length") is not None:
                decode_steps.append(True)
            return call_with_cache(*args, **kwargs)

        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        inputs = self.preprocessor.generate_preprocess(
            {"prompts": ["airplane", "<image>airplane"], "images": [image]}
        )
        causal_lm.preprocessor = None
        causal_lm.run_eagerly = True
        causal_lm.generate_function = None
        with (
            patch.object(embedding, "call", wraps=embedding_wrapper),
            patch.object(causal_lm, "call_with_cache", wraps=cache_wrapper),
        ):
            causal_lm.generate(inputs, stop_token_ids=None)
        self.assertGreater(len(decode_steps), 0)
        self.assertEqual(head_ranks, [2] * len(decode_steps))

    def test_early_stopping(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        embedding = causal_lm.backbone.token_embedding
        embedding_call = embedding.call

        def wrapper(inputs, reverse=False):
            """Modify output logits to always favor end_token_id"""
            outputs = embedding_call(inputs, reverse=reverse)
            if reverse:
                index = self.preprocessor.tokenizer.end_token_id
                favored = ops.one_hot(index, self.vocabulary_size)
                outputs = outputs + ops.cast(favored, outputs.dtype) * 1.0e9
            return outputs

        with patch.object(embedding, "call", wraps=wrapper):
            prompt = ["airplane at airport", "airplane"]
            output = causal_lm.generate(prompt)
            # We should immediately abort and output the prompt.
            self.assertEqual(prompt, output)

    def test_generate_compilation(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        # Assert we do not recompile with successive calls.
        causal_lm.generate("airplane at airport")
        first_fn = causal_lm.generate_function
        causal_lm.generate("airplane at airport")
        second_fn = causal_lm.generate_function
        self.assertEqual(first_fn, second_fn)
        # Assert we do recompile after compile is called.
        causal_lm.compile(sampler="greedy")
        self.assertIsNone(causal_lm.generate_function)

    @pytest.mark.large
    def test_generate_with_each_sampler(self):
        # The sampler loop carries the prefill tensors inside the cache.
        # Beam and contrastive samplers reorder every leaf of the cache by
        # batch row, so they need a check as well.
        image = np.random.randint(0, 256, (30, 30, 3)).astype("float32")
        image_prompt = {"prompts": ["<image>airplane at airport"]}
        image_prompt["images"] = [image]
        for sampler in (
            "greedy",
            "top_k",
            "top_p",
            "random",
            "beam",
            "contrastive",
        ):
            with self.subTest(sampler=sampler):
                causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
                causal_lm.compile(sampler=sampler)
                output = causal_lm.generate("airplane at airport")
                self.assertIn("airplane at airport", output)
                output = causal_lm.generate(image_prompt)
                self.assertIn("airplane at airport", output[0])

    def test_quantize(self):
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        causal_lm.backbone(self.input_data)
        causal_lm.quantize("int8")
        output = causal_lm.generate("airplane at airport")
        self.assertIn("airplane at airport", output)
        logits = causal_lm(self.input_data)
        self.assertEqual(logits.shape, (2, 40, self.vocabulary_size))

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=UnlimitedOCRCausalLM,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )

    @pytest.mark.large
    def test_from_preset_round_trip(self):
        preset_dir = self.get_temp_dir()
        causal_lm = UnlimitedOCRCausalLM(**self.init_kwargs)
        causal_lm.save_to_preset(preset_dir)
        restored = UnlimitedOCRCausalLM.from_preset(preset_dir)
        self.assertEqual(
            restored.generate("airplane at airport", max_length=20),
            causal_lm.generate("airplane at airport", max_length=20),
        )
        self.assertAllClose(
            restored(self.input_data), causal_lm(self.input_data)
        )
