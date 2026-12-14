"""Convert FLUX.1 [schnell] from Hugging Face diffusers to a KerasHub preset.

This script builds a KerasHub `FluxTextToImage` from the diffusers repo with
the library converters (`from_preset("hf://...")` runs `convert_flux.py` for
the transformer, the CLIP-L and T5-XXL text encoders, the VAE and the two
tokenizers; the text encoders and the VAE are part of the `FluxBackbone`),
checks it against diffusers' `FluxPipeline` starting from a raw prompt, and
saves it as a KerasHub preset.

FLUX.1 [schnell] is gated on the Hub: accept its license on the model page
and log in with `huggingface-cli login` first.

Setup (from the root of a keras-hub checkout):
```shell
pip install -e .
pip install "diffusers>=0.32" transformers accelerate sentencepiece
```

Usage:
```shell
python tools/checkpoint_conversion/convert_flux_checkpoints.py \
    --preset flux1_schnell
```

The Keras backend defaults to torch and can be set with `KERAS_BACKEND`
(e.g. `KERAS_BACKEND=jax`). Both pipelines run in `--dtype`, one after the
other: ~68GB of host RAM at float32, ~34GB at bfloat16.
"""

import gc
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import torch
from absl import app
from absl import flags
from diffusers import FluxPipeline
from keras import ops

from keras_hub.src.models.flux.flux_text_to_image import FluxTextToImage

FLAGS = flags.FLAGS

PRESET_MAP = {
    "flux1_schnell": "black-forest-labs/FLUX.1-schnell",
}
# The T5 prompt length. FLUX.1 [schnell] was trained with 256 T5 tokens, as
# in the reference implementation and the model card.
T5_SEQUENCE_LENGTH = {
    "flux1_schnell": 256,
}
# The default number of sampling steps.
NUM_STEPS = {
    "flux1_schnell": 4,
}

flags.DEFINE_string(
    "preset",
    None,
    f"Must be one of {','.join(PRESET_MAP.keys())}",
)
flags.DEFINE_enum(
    "dtype",
    "float32",
    ["float32", "bfloat16"],
    "The dtype both pipelines run in, and the dtype of the saved preset.",
)

PROMPT = "A cat holding a sign that says hello world"
SEED = 42
IMAGE_SIZE = 512

# The maximum relative L2 error of the prompt embeddings. In bfloat16 every
# op rounds, so two correct implementations drift apart.
EMBEDDING_TOLERANCE = {"float32": 1e-4, "bfloat16": 5e-2}
# The maximum mean absolute difference of the generated uint8 images.
IMAGE_TOLERANCE = {"float32": 0.5, "bfloat16": 8.0}


def relative_error(actual, expected):
    actual = np.asarray(actual, "float64")
    expected = np.asarray(expected, "float64")
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def reference_outputs(hf_id, dtype, t5_sequence_length, num_steps):
    """Run `FluxPipeline` on `PROMPT` from shared initial noise."""
    pipe = FluxPipeline.from_pretrained(
        hf_id, torch_dtype=getattr(torch, dtype)
    )
    # The noise `FluxTextToImage.generate(..., seed=SEED)` starts from, in
    # the packed latent layout `FluxPipeline` takes.
    latent_size = IMAGE_SIZE // (pipe.vae_scale_factor * 2)
    channels = pipe.transformer.config.in_channels
    noise = keras.random.normal(
        (1, latent_size, latent_size, channels), dtype="float32", seed=SEED
    )
    noise = torch.from_numpy(ops.convert_to_numpy(noise)).reshape(
        1, latent_size * latent_size, channels
    )
    clip_l_token_ids = pipe.tokenizer(
        PROMPT, padding="max_length", truncation=True, max_length=77
    )["input_ids"]
    t5_token_ids = pipe.tokenizer_2(
        PROMPT,
        padding="max_length",
        truncation=True,
        max_length=t5_sequence_length,
    )["input_ids"]
    with torch.no_grad():
        text, pooled, _ = pipe.encode_prompt(
            PROMPT, prompt_2=None, max_sequence_length=t5_sequence_length
        )
        image = pipe(
            prompt=PROMPT,
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            num_inference_steps=num_steps,
            guidance_scale=0.0,
            max_sequence_length=t5_sequence_length,
            latents=noise.to(pipe.transformer.dtype),
            output_type="np",
        ).images[0]
    outputs = {
        "clip_l_token_ids": np.asarray(clip_l_token_ids),
        "t5_token_ids": np.asarray(t5_token_ids),
        "text": text[0].float().numpy(),
        "pooled": pooled[0].float().numpy(),
        # Quantized as `FluxTextToImage.generate()` does.
        "image": np.round(np.clip(image, 0, 1) * 255).astype("uint8"),
        "num_params": {
            name: sum(p.numel() for p in getattr(pipe, name).parameters())
            for name in ("transformer", "text_encoder", "text_encoder_2", "vae")
        },
    }
    del pipe
    gc.collect()
    return outputs


def check_parameter_count(keras_model, reference):
    """Compare each component the backbone holds with its diffusers model."""
    backbone = keras_model.backbone
    components = {
        "text_encoder": backbone.clip_l,
        "text_encoder_2": backbone.t5,
        "vae": backbone.vae,
    }
    component_params = {
        name: model.count_params() for name, model in components.items()
    }
    keras_params = {
        "transformer": backbone.count_params() - sum(component_params.values()),
        **component_params,
    }
    passed = True
    for name, expected in reference["num_params"].items():
        actual = keras_params[name]
        print(f"{name:>14}: diffusers {expected:>14,}  KerasHub {actual:>14,}")
        passed = passed and actual == expected
    print(f"{'total':>14}: KerasHub backbone {backbone.count_params():>14,}")
    return passed


def check_tokenizers(keras_model, reference):
    """The raw prompt must give the same CLIP-L and T5 token ids."""
    inputs = keras_model.preprocessor.generate_preprocess([PROMPT])
    passed = True
    for key in ("clip_l", "t5"):
        token_ids = ops.convert_to_numpy(inputs[key])[0]
        expected = reference[f"{key}_token_ids"]
        equal = np.array_equal(token_ids, expected)
        print(f"{key:>6}: {len(token_ids)} tokens, equal: {equal}")
        passed = passed and equal
    return passed


def check_prompt_embeddings(keras_model, reference, dtype):
    """Raw prompt -> preprocessor -> text encoders, padding included."""
    inputs = keras_model.preprocessor.generate_preprocess([PROMPT])
    text, pooled = keras_model.encode_text_step(inputs)
    passed = True
    for name, actual in (("pooled", pooled), ("text", text)):
        actual = ops.convert_to_numpy(ops.cast(actual, "float32"))[0]
        expected = reference[name]
        error = relative_error(actual, expected)
        max_abs = np.abs(actual - expected).max()
        print(f"{name:>6}: relative L2 {error:.2e}, max abs {max_abs:.2e}")
        passed = passed and error <= EMBEDDING_TOLERANCE[dtype]
    return passed


def check_generate(image, reference, dtype):
    """`generate()` against `FluxPipeline`, from the same noise."""
    diff = np.abs(image.astype("int32") - reference["image"].astype("int32"))
    print(f"Image shape: {image.shape}")
    print(f"Mean abs pixel diff: {diff.mean():.3f} (max {diff.max()})")
    return diff.mean() <= IMAGE_TOLERANCE[dtype]


def check_saved_preset(image, preset, dtype, num_steps):
    """Reload the saved preset and compare its generated image."""
    # Use a path, a bare name would resolve to the registered Kaggle preset.
    # Reload in `dtype`, otherwise it would load in the default policy.
    reloaded = FluxTextToImage.from_preset(os.path.abspath(preset), dtype=dtype)
    restored = reloaded.generate(PROMPT, num_steps=num_steps, seed=SEED)
    diff = np.abs(image.astype("int32") - restored.astype("int32")).max()
    print(f"Max abs pixel diff after reload: {diff}")
    # GPU kernels are not bitwise reproducible across compiled models.
    return diff <= 1


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset {preset}. Must be one of "
            f"{','.join(PRESET_MAP.keys())}"
        )
    hf_id = PRESET_MAP[preset]
    dtype = FLAGS.dtype
    t5_sequence_length = T5_SEQUENCE_LENGTH[preset]
    num_steps = NUM_STEPS[preset]
    print(f"Converting {hf_id} -> {preset} ({keras.config.backend()}, {dtype})")

    print("\n--- Running FluxPipeline ---")
    reference = reference_outputs(hf_id, dtype, t5_sequence_length, num_steps)

    print("\n--- Converting ---")
    keras_model = FluxTextToImage.from_preset(
        f"hf://{hf_id}", image_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=dtype
    )
    keras_model.preprocessor.t5_preprocessor.sequence_length = (
        t5_sequence_length
    )
    image = keras_model.generate(PROMPT, num_steps=num_steps, seed=SEED)

    checks = {
        "Parameter count": lambda: check_parameter_count(
            keras_model, reference
        ),
        "Tokenizers": lambda: check_tokenizers(keras_model, reference),
        "Prompt embeddings": lambda: check_prompt_embeddings(
            keras_model, reference, dtype
        ),
        "generate()": lambda: check_generate(image, reference, dtype),
    }
    results = {}
    for name, check in checks.items():
        print(f"\n--- {name} ---")
        results[name] = bool(check())

    print("\n--- Summary ---")
    for name, passed in results.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    if not all(results.values()):
        raise RuntimeError("Verification failed. The preset was not saved.")

    print("\n--- Saved preset ---")
    keras_model.save_to_preset(preset)
    # Free the converted model before reloading the preset, so that only one
    # copy of the weights is in memory at a time.
    keras_model = None
    gc.collect()
    if not check_saved_preset(image, preset, dtype, num_steps):
        raise RuntimeError("The saved preset does not reproduce the outputs.")
    print(f"Saved and verified preset: ./{preset}")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
