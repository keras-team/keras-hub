import itertools
from functools import partial

import keras
from keras import ops
from keras import tree
from keras.src.distribution import distribution_lib

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.kv_press.serialization import get as get_press
from keras_hub.src.models.task import Task
from keras_hub.src.samplers.serialization import get as get_sampler
from keras_hub.src.utils.keras_utils import normalize_generate_inputs
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.CausalLM")
class CausalLM(Task):
    """Base class for generative language modeling tasks.

    `CausalLM` tasks wrap a `keras_hub.models.Backbone` and
    a `keras_hub.models.Preprocessor` to create a model that can be used for
    generation and generative fine-tuning.

    `CausalLM` tasks provide an additional, high-level `generate()` function
    which can be used to auto-regressively sample a model token by token with a
    string in, string out signature. The `compile()` method of all `CausalLM`
    classes contains an additional `sampler` argument, which can be used to pass
    a `keras_hub.samplers.Sampler` to control how the predicted distribution
    will be sampled.

    When calling `fit()`, the tokenized input will be predicted token-by-token
    with a causal mask applied, which gives both a pre-training and supervised
    fine-tuning setup for controlling inference-time generation.

    All `CausalLM` tasks include a `from_preset()` constructor which can be used
    to load a pre-trained config and weights.

    Example:
    ```python
    # Load a GPT2 backbone with pre-trained weights.
    causal_lm = keras_hub.models.CausalLM.from_preset(
        "gpt2_base_en",
    )
    causal_lm.compile(sampler="top_k")
    causal_lm.generate("Keras is a", max_length=64)

    # Load a Mistral instruction tuned checkpoint at bfloat16 precision.
    causal_lm = keras_hub.models.CausalLM.from_preset(
        "mistral_instruct_7b_en",
        dtype="bfloat16",
    )
    causal_lm.compile(sampler="greedy")
    causal_lm.generate("Keras is a", max_length=64)
    ```
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def compile(
        self,
        optimizer="auto",
        loss="auto",
        *,
        weighted_metrics="auto",
        sampler="top_k",
        press=None,
        **kwargs,
    ):
        """Configures the `CausalLM` task for training and generation.

        The `CausalLM` task extends the default compilation signature of
        `keras.Model.compile` with defaults for `optimizer`, `loss`, and
        `weighted_metrics`. To override these defaults, pass any value
        to these arguments during compilation.

        The `CausalLM` task adds a new `sampler` to `compile`, which can be used
        to control the sampling strategy used with the `generate` function.

        Note that because training inputs include padded tokens which are
        excluded from the loss, it is almost always a good idea to compile with
        `weighted_metrics` and not `metrics`.

        Args:
            optimizer: `"auto"`, an optimizer name, or a `keras.Optimizer`
                instance. Defaults to `"auto"`, which uses the default optimizer
                for the given model and task. See `keras.Model.compile` and
                `keras.optimizers` for more info on possible `optimizer` values.
            loss: `"auto"`, a loss name, or a `keras.losses.Loss` instance.
                Defaults to `"auto"`, where a
                `keras.losses.SparseCategoricalCrossentropy` loss will be
                applied for the token classification `CausalLM` task. See
                `keras.Model.compile` and `keras.losses` for more info on
                possible `loss` values.
            weighted_metrics: `"auto"`, or a list of metrics to be evaluated by
                the model during training and testing. Defaults to `"auto"`,
                where a `keras.metrics.SparseCategoricalAccuracy` will be
                applied to track the accuracy of the model at guessing masked
                token values. See `keras.Model.compile` and `keras.metrics` for
                more info on possible `weighted_metrics` values.
            sampler: A sampler name, or a `keras_hub.samplers.Sampler` instance.
                Configures the sampling method used during `generate()` calls.
                See `keras_hub.samplers` for a full list of built-in sampling
                strategies.
            press: A press name, or a `keras_hub.press.KVCachePress` instance.
                If set, the KV cache is compressed right after the prompt is
                prefilled, evicting less important tokens to reduce memory
                usage during `generate()`. Defaults to `None`, which disables
                compression. Not every `CausalLM` subclass supports cache
                compression yet; unsupported subclasses ignore this setting.
            **kwargs: See `keras.Model.compile` for a full list of arguments
                supported by the compile method.
        """
        if optimizer == "auto":
            optimizer = keras.optimizers.Adam(2e-5)
        if loss == "auto":
            loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        if weighted_metrics == "auto":
            weighted_metrics = [keras.metrics.SparseCategoricalAccuracy()]
        super().compile(
            optimizer=optimizer,
            loss=loss,
            weighted_metrics=weighted_metrics,
            **kwargs,
        )
        self.sampler = get_sampler(sampler)
        self.press = get_press(press)
        # Clear the compiled generate function.
        self.generate_function = None

    def generate_step(self):
        """Run generation on a single batch of input."""
        raise NotImplementedError

    def _compress_layer_cache(self, layer_cache, padding_mask=None):
        """Compress one layer's cache slice with `self.press`, if configured.

        Called from inside a model's per-layer `call_with_cache` loop, right
        after that layer's key/value cache is produced and before it joins
        the other layers' caches. Compressing here -- one layer at a time --
        rather than once on the fully assembled, all-layers cache, bounds
        the transient memory overlap between a layer's old and compressed
        cache to a single layer, matching the reference
        [KVPress](https://github.com/NVIDIA/kvpress) library's per-layer
        forward-hook design instead of paying that overlap for every layer
        at once.

        Args:
            layer_cache: a dense float Tensor of shape
                `(batch_size, 2, seq_len, num_heads, head_dim)`, one layer's
                freshly-seeded key/value cache for the prompt.
            padding_mask: an optional boolean tensor, forwarded to
                `self.press.compress()`.

        Returns:
            `layer_cache`, unchanged if `self.press` is `None`, otherwise
            compressed to a (possibly) smaller `seq_len`.
        """
        if self.press is None:
            return layer_cache
        # `KVCachePress.compress()` expects the `(batch, num_layers, 2,
        # seq_len, num_heads, head_dim)` shape it was designed against;
        # slot this one layer in as a size-1 `num_layers` axis and drop it
        # again on the way out. None of the built-in presses' `score()`
        # implementations have any cross-layer dependency, so a size-1 axis
        # here is equivalent to compressing that layer as part of a larger
        # stack.
        layer_cache = self.press.compress(
            layer_cache[:, None, ...], padding_mask=padding_mask
        )
        return layer_cache[:, 0, ...]

    def make_generate_function(self):
        """Create or return the compiled generation function."""
        if self.generate_function is not None:
            return self.generate_function

        if keras.config.backend() == "torch":
            import torch

            def wrapped_generate_function(
                inputs,
                stop_token_ids=None,
            ):
                with torch.no_grad():
                    return self.generate_step(inputs, stop_token_ids)

            self.generate_function = wrapped_generate_function
        elif keras.config.backend() == "tensorflow":
            if not self.run_eagerly:
                # `jit_compile` is a property of keras.Model after TF 2.12.
                # Use `getattr()` for backwards compatibility.
                jit_compile = getattr(self, "jit_compile", True)
                self.generate_function = tf.function(
                    self.generate_step, jit_compile=jit_compile
                )
            else:
                self.generate_function = self.generate_step
        elif keras.config.backend() == "jax":
            if not self.run_eagerly:
                import jax

                @partial(jax.jit, static_argnames=["stop_token_ids"])
                def compiled_generate_function(inputs, stop_token_ids, state):
                    (
                        sampler_variables,
                        trainable_variables,
                        non_trainable_variables,
                    ) = state
                    mapping = itertools.chain(
                        zip(self.sampler.variables, sampler_variables),
                        zip(self.trainable_variables, trainable_variables),
                        zip(
                            self.non_trainable_variables,
                            non_trainable_variables,
                        ),
                    )

                    with keras.StatelessScope(state_mapping=mapping) as scope:
                        outputs = self.generate_step(inputs, stop_token_ids)

                    # Get updated sampler variables from the stateless scope.
                    sampler_variables = []
                    for v in self.sampler.variables:
                        new_v = scope.get_current_value(v)
                        sampler_variables.append(
                            new_v if new_v is not None else v
                        )
                    return outputs, sampler_variables

                def wrapped_generate_function(
                    inputs,
                    stop_token_ids=None,
                ):
                    if isinstance(stop_token_ids, list):
                        stop_token_ids = tuple(stop_token_ids)

                    # Create an explicit tuple of all variable state.
                    state = (
                        [v.value for v in self.sampler.variables],
                        # Use the explicit variable.value to preserve the
                        # sharding spec of distribution.
                        [v.value for v in self.trainable_variables],
                        [v.value for v in self.non_trainable_variables],
                    )
                    inputs = tree.map_structure(ops.convert_to_tensor, inputs)
                    outputs, sampler_variables = compiled_generate_function(
                        inputs,
                        stop_token_ids,
                        state,
                    )
                    # Only assign the sampler variables (random seeds), as other
                    # model variables should never be updated in generation.
                    for ref_v, v in zip(
                        self.sampler.variables, sampler_variables
                    ):
                        ref_v.assign(v)
                    return outputs

                self.generate_function = wrapped_generate_function
            else:
                self.generate_function = self.generate_step
        elif keras.config.backend() == "numpy":
            self.generate_function = self.generate_step
        else:  # pluggable backend
            from keras_hub.src.utils.keras_utils import (
                make_pluggable_backend_generate_function,
            )

            self.generate_function = make_pluggable_backend_generate_function(
                self, self.generate_step, static_argnames=("stop_token_ids",)
            )

        return self.generate_function

    def _normalize_generate_inputs(
        self,
        inputs,
    ):
        """Normalize user input to the generate function.

        This function converts all inputs to tensors, adds a batch dimension if
        necessary, and returns a iterable "dataset like" object (either an
        actual `tf.data.Dataset` or a list with a single batch element).
        """
        if tf and isinstance(inputs, tf.data.Dataset):
            return inputs.as_numpy_iterator(), False

        if self.preprocessor is None:
            return [inputs], False

        def normalize(x):
            if isinstance(x, str):
                return [x], True
            if tf and isinstance(x, tf.Tensor) and x.shape.rank == 0:
                return x[tf.newaxis], True
            return x, False

        if isinstance(inputs, dict):
            for key in inputs:
                inputs[key], input_is_scalar = normalize(inputs[key])
        else:
            inputs, input_is_scalar = normalize(inputs)

        return [inputs], input_is_scalar

    def _normalize_generate_outputs(
        self,
        outputs,
        input_is_scalar,
    ):
        """Normalize user output from the generate function.

        This function converts all output to numpy (for integer output), or
        python strings (for string output). If a batch dimension was added to
        the input, it is removed from the output (so generate can be string in,
        string out).
        """

        def normalize(x):
            if isinstance(x[0], list):
                outputs = []
                for batch in x:
                    for e in batch:
                        outputs.append(e)
                return outputs[0] if input_is_scalar else outputs
            outputs = ops.concatenate(x, axis=0)
            outputs = ops.squeeze(outputs, 0) if input_is_scalar else outputs
            return ops.convert_to_numpy(outputs)

        if isinstance(outputs[0], dict):
            normalized = {}
            for key in outputs[0]:
                normalized[key] = normalize([x[key] for x in outputs])
            return normalized
        return normalize([x for x in outputs])

    def _check_max_length_without_preprocessor(self, max_length):
        """Raise an error if `max_length` is set without a `preprocessor`.

        `generate()` overrides that run their own `stop_token_ids` checks call
        this first, so every model raises this error before those checks.
        """
        if self.preprocessor is None and max_length is not None:
            raise ValueError(
                "`max_length` has no effect when `preprocessor=None`. "
                "Inputs should already be tokenized and padded to the "
                "desired maximum length. Either attach a preprocessor "
                "or remove the `max_length` argument."
            )

    def generate(
        self,
        inputs,
        max_length=None,
        stop_token_ids="auto",
        strip_prompt=False,
    ):
        """Generate text given prompt `inputs`.

        This method generates text based on given `inputs`. The sampling method
        used for generation can be set via the `compile()` method.

        If `inputs` are a `tf.data.Dataset`, outputs will be generated
        "batch-by-batch" and concatenated. Otherwise, all inputs will be handled
        as a single batch.

        If a `preprocessor` is attached to the model, `inputs` will be
        preprocessed inside the `generate()` function and should match the
        structure expected by the `preprocessor` layer (usually raw strings).
        If a `preprocessor` is not attached, inputs should match the structure
        expected by the `backbone`. See the example usage above for a
        demonstration of each.

        Args:
            inputs: python data, tensor data, or a `tf.data.Dataset`. If a
                `preprocessor` is attached to the model, `inputs` should match
                the structure expected by the `preprocessor` layer. If a
                `preprocessor` is not attached, `inputs` should match the
                structure expected the `backbone` model.
            max_length: Optional. int. The max length of the generated sequence.
                Will default to the max configured `sequence_length` of the
                `preprocessor`. If `preprocessor` is `None`, `inputs` should be
                padded to the desired maximum length and passing `max_length`
                will raise a `ValueError`.
            stop_token_ids: Optional. `None`, "auto", or tuple of token ids.
                Defaults to "auto" which uses the
                `preprocessor.tokenizer.end_token_id`. Not specifying a
                processor will produce an error. None stops generation after
                generating `max_length` tokens. You may also specify a list of
                token id's the model should stop on. Note that sequences of
                tokens will each be interpreted as a stop token, multi-token
                stop sequences are not supported.
            strip_prompt: Optional. By default, generate() returns the full
                prompt followed by its completion generated by the model. If
                this option is set to True, only the newly generated text is
                returned.
        """
        self._check_max_length_without_preprocessor(max_length)

        # Setup our three main passes.
        # 1. Optionally preprocessing strings to dense integer tensors.
        # 2. Generate new tokens via a compiled function on dense tensors.
        # 3. Optionally postprocess dense integer tensors back to string.
        generate_function = self.make_generate_function()

        if self.preprocessor is None and stop_token_ids == "auto":
            raise ValueError(
                "A `preprocessor` must be attached to the model if "
                '`stop_token_ids="auto"`. Currently `preprocessor=None`. To '
                "call `generate()` with preprocessing detached, either pass "
                "`stop_token_ids=None` to always generate until the end of "
                "the padded inputs or pass a tuple of token ids that should "
                "terminate generation as `stop_token_ids`."
            )
        elif stop_token_ids == "auto":
            stop_token_ids = [self.preprocessor.tokenizer.end_token_id]
            # Some models like Llama3 use two end tokens: <|eot_id|> in
            # "instruct" versions and <|end_of_text|> in others.
            if hasattr(self.preprocessor.tokenizer, "end_token2_id"):
                stop_token_ids.append(self.preprocessor.tokenizer.end_token2_id)

        def preprocess(x):
            return self.preprocessor.generate_preprocess(
                x, sequence_length=max_length
            )

        def distribute(x):
            """Distribute tensors according to the distribution library."""
            distribution = distribution_lib.distribution()
            if distribution is None:
                return x

            def _distribute_tensor(value):
                if value is None:
                    return None
                if not ops.is_tensor(value):
                    value = ops.convert_to_tensor(value)
                layout = distribution.get_data_layout(value.shape)
                return (
                    distribution_lib.distribute_tensor(value, layout)
                    if layout
                    else value
                )

            return tree.map_structure(_distribute_tensor, x)

        def generate(x):
            return generate_function(x, stop_token_ids=stop_token_ids)

        def strip_prompt_function(x, prompt):
            # This function removes the prompt from the generated
            # response, in a batch-friendly fashion.
            y = {}
            prompt_mask = prompt["padding_mask"]
            seq_len = ops.shape(prompt_mask)[1]

            # We need to shift every output sequence by the size of the prompt.
            shifts = ops.mod(
                -ops.sum(ops.cast(prompt_mask, "int"), axis=1), seq_len
            )
            ix = ops.arange(seq_len, dtype="int")
            ix = ops.expand_dims(ix, axis=0) - ops.expand_dims(shifts, axis=1)

            # This produces the desired shift (in fact a rollover).
            def roll_sequence(seq):
                return ops.take_along_axis(seq, ix, axis=1)

            # The shifting rolls the content over so the prompt is at the end of
            # the sequence and the generated text is at the beginning. We mask
            # it to retain the generated text only.
            y["padding_mask"] = ops.logical_xor(
                roll_sequence(prompt_mask), roll_sequence(x["padding_mask"])
            )
            # we assume the mask is enough and there is no need to zero-out the
            # values
            y["token_ids"] = roll_sequence(x["token_ids"])

            return y

        def postprocess(x):
            return self.preprocessor.generate_postprocess(x)

        # Normalize inputs, apply our three passes, and normalize outputs.
        inputs, input_is_scalar = normalize_generate_inputs(self, inputs)

        if self.preprocessor is not None:
            inputs = [preprocess(x) for x in inputs]

        inputs = [distribute(x) for x in inputs]

        if strip_prompt:
            outputs = [strip_prompt_function(generate(x), x) for x in inputs]
        else:
            outputs = [generate(x) for x in inputs]

        if self.preprocessor is not None:
            outputs = [postprocess(x) for x in outputs]

        return self._normalize_generate_outputs(outputs, input_is_scalar)

    def export_to_transformers(self, path):
        """Export the full CausalLM model to HuggingFace Transformers format.

        This exports the trainable model, tokenizer, and configurations in a
        format compatible with HuggingFace Transformers. For unsupported model
        architectures, a ValueError is raised.

        If the preprocessor is attached (default), both the trainable model and
        tokenizer are exported. To export only the trainable model, set
        `self.preprocessor = None` before calling this method, then export the
        preprocessor separately via `preprocessor.export_to_transformers(path)`.

        Args:
            path: str. Path to save the exported model.
        """
        from keras_hub.src.utils.transformers.export.hf_exporter import (
            export_to_safetensors,
        )

        export_to_safetensors(self, path)

    def _post_quantize(self, mode, **kwargs):
        super()._post_quantize(mode, **kwargs)
        # Reset the compiled generate function.
        self.generate_function = None

    def get_quantization_layer_structure(self, mode):
        if mode not in ["gptq", "awq"]:
            return None

        backbone = self.backbone
        # Check for standard backbone structure.
        if not hasattr(backbone, "transformer_layers"):
            return None

        # Check for embedding.
        embedding = getattr(backbone, "token_embedding", None)
        if embedding is None:
            embedding = getattr(backbone, "embedding", None)

        if embedding is None:
            return None

        return {
            "pre_block_layers": [embedding],
            "sequential_blocks": backbone.transformer_layers,
        }
