import gc
import os

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import keras
import numpy as np
import torch
from absl import app
from absl import flags
from keras import ops
from PIL import Image
from PIL import ImageDraw
from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor

import keras_hub

PRESET_MAP = {"glm_ocr": "zai-org/GLM-OCR"}
MAX_NEW_TOKENS = 32
LOGITS_ATOL = 1e-3
PIXELS_ATOL = 1e-6

FLAGS = flags.FLAGS
flags.DEFINE_string("preset", None, f"Must be one of {', '.join(PRESET_MAP)}.")
flags.DEFINE_string("dtype", "bfloat16", "Dtype of the saved preset.")


def chat_prompt(processor, text, image=False):
    content = [{"type": "text", "text": text}]
    if image:
        content.insert(0, {"type": "image"})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_inputs(processor):
    image = Image.new("RGB", (84, 84), "white")
    ImageDraw.Draw(image).text((15, 32), "Hello!", fill="black")
    page = Image.new("RGB", (141, 169), "white")
    ImageDraw.Draw(page).multiline_text(
        (12, 16), "Order 123\n\nApples  4\nPears   2\n\nTotal   6", fill="black"
    )
    text_prompt = chat_prompt(processor, "What is OCR?")
    ocr_prompt = chat_prompt(processor, "\nText Recognition:", image=True)
    return {
        "text": {
            "hf": {"text": [text_prompt]},
            "keras": {"prompts": [text_prompt]},
        },
        **{
            name: {
                "hf": {"text": [ocr_prompt], "images": [picture]},
                "keras": {
                    "prompts": [ocr_prompt],
                    "images": [np.asarray(picture)],
                },
            }
            for name, picture in (("image", image), ("page", page))
        },
    }


@torch.no_grad()
def run_hf(hf_preset, processor, inputs):
    print("Loading the Hugging Face model.")
    model = AutoModelForImageTextToText.from_pretrained(
        hf_preset, dtype=torch.float32
    ).eval()
    results = {}
    for name, case in inputs.items():
        data = processor(return_tensors="pt", **case["hf"])
        ids = data["input_ids"]
        logits = model(**data, use_cache=False).logits
        generated = model.generate(
            **data, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
        )
        results[name] = {
            **{key: value.numpy() for key, value in data.items()},
            "logits": logits.numpy(),
            "generated": processor.decode(
                generated[0, ids.shape[1] :], skip_special_tokens=True
            ),
        }
    params = sum(weight.numel() for weight in model.parameters())
    del model
    gc.collect()
    return params, results


@torch.no_grad()
def compare_forward(model, inputs, hf_results):
    for name, case in inputs.items():
        hf = hf_results[name]
        feed = model.preprocessor.generate_preprocess(
            case["keras"], sequence_length=hf["input_ids"].shape[1]
        )
        np.testing.assert_array_equal(
            ops.convert_to_numpy(feed["padding_mask"]),
            hf["attention_mask"],
            err_msg=f"{name} attention mask",
        )
        np.testing.assert_array_equal(
            ops.convert_to_numpy(feed["token_ids"]),
            hf["input_ids"],
            err_msg=f"{name} token ids",
        )
        print(f"{name} token ids match ({hf['input_ids'].shape[1]} tokens).")
        if "pixel_values" in hf:
            np.testing.assert_array_equal(
                ops.convert_to_numpy(feed["image_grid_thw"])[0],
                hf["image_grid_thw"],
                err_msg=f"{name} image grid",
            )
            pixels = ops.convert_to_numpy(feed["pixel_values"])[0]
            time, rows, cols, channels = pixels.shape[1:]
            hf_time = model.backbone.vision_encoder.temporal_patch_size
            # HF flattens patches in channel, time, row, column order.
            expected = hf["pixel_values"].reshape(
                -1, channels, hf_time, rows, cols
            )
            expected = expected.transpose(0, 2, 3, 4, 1)[:, :time]
            np.testing.assert_allclose(
                pixels,
                expected,
                atol=PIXELS_ATOL,
                rtol=0,
                equal_nan=False,
                err_msg=f"{name} pixel values",
            )
            pixel_diff = np.abs(pixels - expected).max()
            print(f"{name} pixels max abs diff {pixel_diff:.3e}")
        logits = ops.convert_to_numpy(model(feed))
        logits_diff = np.abs(logits - hf["logits"]).max()
        print(f"{name} logits max abs diff {logits_diff:.3e}")
        np.testing.assert_allclose(
            logits,
            hf["logits"],
            atol=LOGITS_ATOL,
            rtol=0,
            equal_nan=False,
            err_msg=f"{name} logits",
        )


def compare_generation(model, inputs, hf_results):
    model.compile(sampler="greedy")
    for name, case in inputs.items():
        hf = hf_results[name]
        (output,) = model.generate(
            case["keras"],
            max_length=hf["input_ids"].shape[1] + MAX_NEW_TOKENS,
            strip_prompt=True,
        )
        if output != hf["generated"]:
            raise ValueError(
                f"{name} greedy generation differs. "
                f"HF {hf['generated']!r}, KerasHub {output!r}."
            )
        print(f"{name} greedy generation matches: {output!r}")


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset {preset!r}. Choose from {', '.join(PRESET_MAP)}."
        )
    hf_preset = PRESET_MAP[preset]
    processor = AutoProcessor.from_pretrained(hf_preset)
    inputs = build_inputs(processor)
    hf_params, hf_results = run_hf(hf_preset, processor, inputs)

    source = hf_preset if os.path.isdir(hf_preset) else f"hf://{hf_preset}"
    model = keras_hub.models.GlmOcrCausalLM.from_preset(source, dtype="float32")
    params = model.backbone.count_params()
    print(f"Parameters: KerasHub {params:,}, HF {hf_params:,}")
    if params != hf_params:
        raise ValueError("Parameter count differs.")
    compare_forward(model, inputs, hf_results)
    compare_generation(model, inputs, hf_results)
    del model
    keras.utils.clear_session(free_memory=True)

    path = f"./{preset}"
    model = keras_hub.models.GlmOcrCausalLM.from_preset(
        source, dtype=FLAGS.dtype
    )
    model.save_to_preset(path)
    print(f"Saved {FLAGS.dtype} preset to {path}.")
    del model
    keras.utils.clear_session(free_memory=True)

    print(f"Reloading {path} in float32.")
    model = keras_hub.models.GlmOcrCausalLM.from_preset(path, dtype="float32")
    compare_generation(model, inputs, hf_results)


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
