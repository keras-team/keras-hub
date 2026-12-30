from keras import ops

from keras_hub.src.samplers.beam_sampler import BeamSampler
from keras_hub.src.tests.test_case import TestCase


class BeamSamplerTest(TestCase):
    def setUp(self):
        super().setUp()
        # Use a simple alphabet of lowercase characters to [0, 26).
        self.int_lookup = {i: chr(i + ord("a")) for i in range(26)}
        self.char_lookup = {v: k for k, v in self.int_lookup.items()}
        self.batch_size = 1
        self.length = 12
        self.vocab_size = len(self.int_lookup)

        def next(prompt, cache, index):
            batch_size = ops.shape(prompt)[0]
            # Dummy hidden states.
            hidden_states = ops.ones([batch_size, 5])
            # Return a distribution favoring the next char in cache.
            logits = ops.one_hot(cache[:, index], self.vocab_size) * 1e9
            return logits, hidden_states, cache

        self.next = next
        self.sampler = BeamSampler(num_beams=5, temperature=1.0)
        self.sampler_all_beams = BeamSampler(num_beams=5, return_all_beams=True)

    def join_as_string(self, x):
        x = ops.convert_to_numpy(x)
        return ["".join([self.int_lookup[i] for i in s]) for s in x]

    def test_stateless_call(self):
        def next(prompt, cache, index):
            batch_size = ops.shape(prompt)[0]
            # Dummy hidden states.
            hidden_states = ops.ones([batch_size, 5])
            # Return a distribution favoring the first token in the vocab.
            logits = (
                ops.one_hot(
                    ops.zeros(self.batch_size, dtype="int32"),
                    self.vocab_size,
                )
                * 1e9
            )
            return logits, hidden_states, cache

        prompt = ops.full((self.batch_size, self.length), self.char_lookup["z"])
        output = self.sampler(
            next=next,
            prompt=prompt,
            index=5,
        )
        self.assertEqual(self.join_as_string(output), ["zzzzzaaaaaaa"])

    def test_stateful_call(self):
        cache_chars = list("sequentially")
        cache = ops.array([[self.char_lookup[c] for c in cache_chars]])
        prompt = ops.full((self.batch_size, self.length), self.char_lookup["z"])
        output = self.sampler(
            next=self.next,
            prompt=prompt,
            cache=cache,
        )
        self.assertEqual(self.join_as_string(output), ["sequentially"])

    def test_return_all_beams(self):
        cache_chars = list("sequentially")
        cache = ops.array([[self.char_lookup[c] for c in cache_chars]])
        prompt = ops.full((self.batch_size, self.length), self.char_lookup["z"])
        sorted_prompts, sorted_log_probs = self.sampler_all_beams(
            next=self.next,
            prompt=prompt,
            cache=cache,
        )

        self.assertEqual(
            sorted_prompts.shape, (self.batch_size, 5, self.length)
        )
        self.assertEqual(sorted_log_probs.shape, (self.batch_size, 5))
        self.assertTrue(
            ops.all(sorted_log_probs[:, 1:] <= sorted_log_probs[:, :-1])
        )
        self.assertEqual(
            self.join_as_string(sorted_prompts[:, 0, :]), ["sequentially"]
        )

    def test_early_stopping(self):
        cache_chars = list("sequentially")
        cache = ops.array([[self.char_lookup[c] for c in cache_chars]])
        prompt = ops.full((self.batch_size, self.length), self.char_lookup["z"])
        output = self.sampler(
            next=self.next,
            prompt=prompt,
            cache=cache,
            stop_token_ids=[self.char_lookup["t"]],
        )
        self.assertEqual(self.join_as_string(output), ["sequentzzzzz"])

    def test_masked_tokens_keep_beams_distinct(self):
        # A bigram model over "abc". Position 2 is fixed by `mask`, as for the
        # rest of a longer prompt in a ragged batch.
        transitions = ops.log(
            ops.array(
                [
                    [0.0, 0.6, 0.4],  # After "a".
                    [0.9, 0.0, 0.1],  # After "b".
                    [0.05, 0.05, 0.9],  # After "c".
                ]
            )
        )

        def next(prompt, cache, index):
            batch_size = ops.shape(prompt)[0]
            hidden_states = ops.ones([batch_size, 5])
            previous = ops.take(prompt, index - 1, axis=1)
            logits = ops.take(transitions, previous, axis=0)
            return logits, hidden_states, cache

        prompt = ops.array([[0, 0, 2]])  # "a?c"
        mask = ops.array([[True, False, True]])
        sampler = BeamSampler(num_beams=2, return_all_beams=True)
        sorted_prompts, sorted_log_probs = sampler(
            next=next,
            prompt=prompt,
            mask=mask,
            index=1,
        )
        # "acc" has likelihood 0.4 * 0.9 and "abc" has 0.6 * 0.1.
        self.assertEqual(self.join_as_string(sorted_prompts[0]), ["acc", "abc"])
        self.assertAllClose(
            sorted_log_probs, [[ops.log(0.36), ops.log(0.06)]], atol=1e-5
        )
