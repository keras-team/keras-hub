"""Convert Qwen3-Omni HuggingFace checkpoints to KerasHub presets.

The HF thinker runs first on every case in float32, and its outputs are
kept. It is then freed, and the KerasHub model is loaded once with
`from_preset("hf://...")`, the path users take. The script compares the
parameter count, the token ids, the logits and greedy generation, then
converts again in `--dtype` (bfloat16 by default) to save the preset, and
finally reloads the saved preset in float32 and checks it still generates
the HF text.

Small inputs are gated at `LOGITS_ATOL`. Long inputs are reported with
their measured numbers as warnings: HF itself moves its own last-position
logits by ~0.65 under 1e-6 pixel noise on large inputs, so a fixed 1e-3
gate is not reachable there, and the greedy token match is the meaningful
check.

Usage:
    python tools/checkpoint_conversion/convert_qwen3_omni_checkpoints.py \
        --preset qwen3_omni_30b_a3b_en
"""

import gc
import os
import random
import tempfile
from io import BytesIO

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import keras
import numpy as np
import requests
import torch
from absl import app
from absl import flags
from keras import ops
from PIL import Image
from transformers import AutoModelForMultimodalLM
from transformers import AutoProcessor
from transformers.video_utils import VideoMetadata

import keras_hub

random.seed(123)
np.random.seed(123)
torch.manual_seed(123)
torch.set_default_device(torch.device("cpu"))
# True float32 matmuls, so a GPU run stays comparable with the HF reference.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PRESET_MAP = {
    "qwen3_omni_30b_a3b_en": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "qwen3_omni_30b_a3b_captioner_en": "Qwen/Qwen3-Omni-30B-A3B-Captioner",
    "qwen3_omni_30b_a3b_thinking_en": "Qwen/Qwen3-Omni-30B-A3B-Thinking",
}

IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
VIDEO_URL = (
    "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/cookbook/"
    "video1.mp4"
)
# Frames are sampled at this rate from the source clip, and the sampled
# frames are the video both sides see, at this frame rate.
VIDEO_FPS = 1.0
MAX_NEW_TOKENS = 32
AUDIO_SAMPLING_RATE = 16000
# Logits must match HF within this absolute tolerance at the last position
# of every case, and at every text position of the small cases.
LOGITS_ATOL = 1e-3

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "preset", None, f"Must be one of {','.join(PRESET_MAP.keys())}"
)
flags.DEFINE_string("dtype", "bfloat16", "Dtype of the saved preset.")


def load_image():
    response = requests.get(IMAGE_URL, timeout=30)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGB")


def sine_wave(duration_s, freq_hz=440.0):
    n = int(AUDIO_SAMPLING_RATE * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    return np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)


def load_video():
    """Download the clip and sample frames at `VIDEO_FPS`.

    The decode is selective: the frames of the long source clip never
    materialize all at once. The sampled frames are the video both sides
    see, so frame sampling is not part of the comparison.
    """
    import av

    response = requests.get(VIDEO_URL, timeout=60)
    response.raise_for_status()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "clip.mp4")
        with open(path, "wb") as f:
            f.write(response.content)
        with av.open(path) as container:
            stream = container.streams.video[0]
            source_fps = float(stream.average_rate)
            total_frames = stream.frames
            num_sample = max(
                2, min(int(total_frames / source_fps * VIDEO_FPS), 4)
            )
            wanted = set(
                np.linspace(0, total_frames - 1, num_sample).round().astype(int)
            )
            frames = {}
            for count, frame in enumerate(container.decode(video=0)):
                if count in wanted:
                    frames[count] = frame.to_ndarray(format="rgb24")
                    if len(frames) == len(wanted):
                        break
                if count >= max(wanted):
                    break
    missing = wanted - frames.keys()
    if missing:
        raise ValueError(f"Could not decode video frames at {sorted(missing)}.")
    return [frames[i] for i in sorted(frames)]


def chat_prompt(processor, text, media):
    """Build the prompt with the checkpoint's own chat template."""
    messages = [
        {
            "role": "user",
            "content": [{"type": media}, {"type": "text", "text": text}],
        }
    ]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_inputs(processor, image, video_frames):
    """Raw inputs per case, for the HF processor and for KerasHub.

    Every modality gets a small case, which is gated at `LOGITS_ATOL`, and
    a long case, which is only reported: HF itself diverges beyond the
    tolerance on long inputs. The audio batch case mixes two clips of
    different lengths in one batch.

    The video frames are few, so the small video case reuses them at half
    the count and the long one at the full count.
    """
    text_short = "What is Keras?"
    text_long = (
        "Explain the difference between deep learning and machine "
        "learning, cover a bit of the history of both fields, and then "
        "give me a detailed example of where each one is used in practice."
    )
    image_prompt = chat_prompt(processor, "Describe this image.", "image")
    video_prompt = chat_prompt(processor, "Describe this video.", "video")
    audio_prompt = chat_prompt(processor, "What sound do you hear?", "audio")

    small_image = image.resize((64, 64))
    # The small video case is downscaled: HF itself diverges beyond the
    # tolerance on full-resolution inputs, so only small inputs can be
    # gated.
    small_frames = [
        np.array(Image.fromarray(f).resize((128, 128)))
        for f in video_frames[:2]
    ]
    video_small = np.stack(small_frames)
    video_full = np.stack(video_frames)
    metadata = VideoMetadata(
        total_num_frames=len(video_full),
        fps=VIDEO_FPS,
        duration=len(video_full) / VIDEO_FPS,
        frames_indices=list(range(len(video_full))),
    )
    metadata_small = VideoMetadata(
        total_num_frames=len(video_small),
        fps=VIDEO_FPS,
        duration=len(video_small) / VIDEO_FPS,
        frames_indices=list(range(len(video_small))),
    )
    # 0.3 s is shorter than the 0.5 s padding floor older versions of the
    # audio converter carried; 10 s is longer than one 8 s attention
    # window (`n_window_infer=800` frames).
    audio_short = sine_wave(0.3)
    audio_medium = sine_wave(1.0)
    audio_long = sine_wave(10.0)
    return {
        "text": {
            "gated": True,
            "hf": {"text": [text_short]},
            "keras": {"prompts": [text_short]},
        },
        "text_long": {
            "gated": False,
            "hf": {"text": [text_long]},
            "keras": {"prompts": [text_long]},
        },
        "image_small": {
            "gated": True,
            "hf": {"text": [image_prompt], "images": [small_image]},
            "keras": {
                "prompts": [image_prompt],
                "images": [[np.array(small_image)]],
            },
        },
        "image": {
            "gated": False,
            "hf": {"text": [image_prompt], "images": [image]},
            "keras": {
                "prompts": [image_prompt],
                "images": [[np.array(image)]],
            },
        },
        "audio_short": {
            "gated": True,
            "hf": {"text": [audio_prompt], "audio": [audio_short]},
            "keras": {"prompts": [audio_prompt], "audio": [[audio_short]]},
        },
        "audio_long": {
            "gated": False,
            "hf": {"text": [audio_prompt], "audio": [audio_long]},
            "keras": {"prompts": [audio_prompt], "audio": [[audio_long]]},
        },
        "audio_batch": {
            # HF batching zero pads the waveform before the STFT, which moves
            # row 0's last valid mel frame by 0.163. Keras matches the HF
            # single clip mel to 1.9e-05.
            "gated": False,
            "hf": {
                "text": [audio_prompt, audio_prompt],
                "audio": [audio_short, audio_medium],
            },
            "keras": {
                "prompts": [audio_prompt, audio_prompt],
                "audio": [[audio_short], [audio_medium]],
            },
        },
        "video_small": {
            "gated": True,
            "hf": {
                "text": [video_prompt],
                "videos": [list(video_small)],
                "video_metadata": [metadata_small],
            },
            "keras": {
                "prompts": [video_prompt],
                "videos": [[video_small]],
                "video_fps": [[VIDEO_FPS]],
            },
        },
        "video": {
            "gated": False,
            "hf": {
                "text": [video_prompt],
                "videos": [list(video_full)],
                "video_metadata": [metadata],
            },
            "keras": {
                "prompts": [video_prompt],
                "videos": [[video_full]],
                "video_fps": [[VIDEO_FPS]],
            },
        },
    }


def run_hf(hf_preset, processor, inputs):
    """Run the HF thinker on every case in float32, then free it."""
    print("-> Loading the HF model.")
    hf_full = AutoModelForMultimodalLM.from_pretrained(
        hf_preset, device_map="cpu", dtype=torch.float32
    )
    hf_thinker = hf_full.thinker
    params = sum(p.numel() for p in hf_thinker.parameters())
    # Drop the Talker weights immediately; only the Thinker is ported.
    del hf_full
    gc.collect()
    hf_thinker.eval()
    results = {"params": params}
    for name, case in inputs.items():
        print(f"   running HF: {name}")
        hf_inputs = processor(return_tensors="pt", padding=True, **case["hf"])
        length = hf_inputs["input_ids"].shape[1]
        with torch.no_grad():
            logits = hf_thinker(**hf_inputs).logits
            generated = hf_thinker.generate(
                **hf_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        results[name] = {
            "input_ids": hf_inputs["input_ids"].numpy(),
            "attention_mask": hf_inputs["attention_mask"].numpy(),
            "logits": logits.float().numpy(),
            "generated_ids": generated[:, length:].numpy(),
            "generated": processor.batch_decode(
                generated[:, length:], skip_special_tokens=True
            ),
        }
        del logits, generated, hf_inputs
        gc.collect()
    del hf_thinker
    gc.collect()
    return results


def count_params(model):
    """Count unique parameters, so tied weights count once."""
    unique = {id(w): w for w in model.weights}.values()
    return sum(int(np.prod(w.shape)) for w in unique)


def freeze_keras_model(keras_lm):
    """Disable gradient tracking on every Keras variable.

    Without this, Keras's torch backend leaves `requires_grad=True` on all
    ~30 B parameters, and every forward pass through the MoE decoder
    builds a full autograd graph.
    """
    keras_lm.trainable = False
    for var in keras_lm.variables:
        t = getattr(var, "value", var)
        if hasattr(t, "requires_grad_"):
            t.requires_grad_(False)


@torch.no_grad()
def compare_logits(keras_lm, inputs, hf_results, failures, warnings):
    """Compare token ids and logits over the valid positions.

    Token ids must match everywhere. The last position must match within
    `LOGITS_ATOL` in the gated cases, and so must all text positions.
    Vision pad positions are only reported, following the qwen3_vl
    validation precedent: HF's own attention implementations differ there
    by more than any meaningful cross-framework tolerance, and the logits
    at those positions are never consumed for generation. Long cases are
    never gated: their numbers are warnings, because HF itself diverges
    beyond the tolerance on inputs of this size.
    """
    print("\n-> Comparing token ids and logits.")
    backbone = keras_lm.backbone
    tokenizer = keras_lm.preprocessor.tokenizer
    vision_ids = [tokenizer.image_token_id, tokenizer.video_token_id]
    for name, case in inputs.items():
        hf = hf_results[name]
        batch_size = hf["input_ids"].shape[0]
        # The audio and vision index builders pad feature rows into free
        # padding positions, so exact-fit lengths fail: leave slack. The
        # comparison extracts valid positions only, so slack is inert.
        preprocessed = keras_lm.preprocessor.generate_preprocess(
            case["keras"], sequence_length=hf["input_ids"].shape[1] + 64
        )
        mask = ops.convert_to_numpy(preprocessed["padding_mask"]).astype(bool)
        ids = ops.convert_to_numpy(preprocessed["token_ids"])
        # HF pads left, KerasHub pads right: compare the valid positions
        # of each side in token order, extracted by its own mask.
        hf_mask = hf["attention_mask"].astype(bool)
        parity = True
        for row in range(batch_size):
            keras_ids = ids[row][mask[row]]
            hf_ids = hf["input_ids"][row][hf_mask[row]]
            if not np.array_equal(keras_ids, hf_ids):
                print(f"   {name} row {row}: token ids DIFFER")
                parity = False
        if not parity:
            failures.append(f"{name} token ids")
            continue
        feed = {k: v for k, v in preprocessed.items() if k in backbone.input}
        logits = ops.convert_to_numpy(keras_lm(feed)).astype("float32")
        max_text = max_vision = max_last = 0.0
        for row in range(batch_size):
            valid = int(mask[row].sum())
            diff = np.abs(logits[row, :valid] - hf["logits"][row][hf_mask[row]])
            is_vision = np.isin(hf["input_ids"][row][hf_mask[row]], vision_ids)
            if (~is_vision).any():
                max_text = max(max_text, diff[~is_vision].max())
            if is_vision.any():
                max_vision = max(max_vision, diff[is_vision].max())
            max_last = max(max_last, diff[-1].max())
        gated = max(max_last, max_text)
        within = gated <= LOGITS_ATOL
        print(
            f"   {name:11s} logits: last position {max_last:.2e}, "
            f"text positions {max_text:.2e}, vision positions "
            f"{max_vision:.2e} (reported)"
        )
        if case["gated"]:
            print(
                f"   {name:11s} -> {'match' if within else 'DIFFERS'} "
                f"(gated at {LOGITS_ATOL:.0e})"
            )
            if not within:
                failures.append(f"{name} logits {gated:.2e}")
        elif not within:
            print(f"   {name:11s} -> beyond {LOGITS_ATOL:.0e} (reported only)")
            warnings.append(
                f"{name} logits {gated:.2e} beyond {LOGITS_ATOL:.0e}"
            )
        del logits, feed
        gc.collect()


def _slice_generated_ids(
    token_ids, prompt_length, max_new_tokens, stop_token_ids
):
    """Generated ids after the prompt, stopping before the first end token."""
    start = int(prompt_length)
    ids = [int(i) for i in token_ids[start : start + max_new_tokens]]
    stop_token_ids = {int(i) for i in stop_token_ids or ()}
    generated = []
    for token_id in ids:
        if token_id in stop_token_ids:
            break
        generated.append(token_id)
    return generated


def compare_generation(keras_lm, inputs, hf_results, failures, names=None):
    print("\n-> Comparing greedy generation.")
    keras_lm.compile(sampler="greedy")
    preprocessor = keras_lm.preprocessor
    tokenizer = preprocessor.tokenizer
    stop_token_ids = [tokenizer.end_token_id]
    if hasattr(tokenizer, "end_token2_id"):
        stop_token_ids.append(tokenizer.end_token2_id)
    stop_token_ids = tuple(stop_token_ids)

    for name, case in inputs.items():
        if names is not None and name not in names:
            continue
        hf = hf_results[name]
        max_length = max(len(row) for row in hf["input_ids"]) + MAX_NEW_TOKENS
        x = preprocessor.generate_preprocess(
            case["keras"], sequence_length=max_length
        )
        keras_lm.preprocessor = None
        try:
            output = keras_lm.generate(x, stop_token_ids=stop_token_ids)
        finally:
            keras_lm.preprocessor = preprocessor
        token_ids = output["token_ids"]
        prompt_lengths = ops.convert_to_numpy(x["padding_mask"]).sum(axis=1)
        for row in range(token_ids.shape[0]):
            keras_ids = _slice_generated_ids(
                token_ids[row],
                prompt_lengths[row],
                MAX_NEW_TOKENS,
                stop_token_ids,
            )
            hf_ids = _slice_generated_ids(
                hf["generated_ids"][row], 0, MAX_NEW_TOKENS, stop_token_ids
            )
            hf_text = tokenizer.detokenize(hf_ids)
            keras_text = tokenizer.detokenize(keras_ids)
            match = keras_ids == hf_ids
            print(f"   {name} row {row}")
            print(f"     HF       : {hf_text!r}")
            print(f"     KerasHub : {keras_text!r}")
            print(f"     -> {'match' if match else 'DIFFERS'}")
            if not match:
                failures.append(f"{name} generation row {row}")


def main(_):
    preset = FLAGS.preset
    if preset not in PRESET_MAP:
        raise ValueError(
            f"Invalid preset '{preset}'. Must be one of "
            f"{', '.join(PRESET_MAP.keys())}"
        )
    hf_preset = PRESET_MAP[preset]
    processor = AutoProcessor.from_pretrained(hf_preset)
    inputs = build_inputs(processor, load_image(), load_video())
    hf_results = run_hf(hf_preset, processor, inputs)

    print("\n-> Loading the KerasHub model from the HF checkpoint.")
    keras_lm = keras_hub.models.Qwen3OmniCausalLM.from_preset(
        f"hf://{hf_preset}", dtype="float32"
    )
    freeze_keras_model(keras_lm)
    failures = []
    warnings = []
    keras_params = count_params(keras_lm.backbone)
    print(f"\n-> KerasHub params {keras_params:,}, HF {hf_results['params']:,}")
    if keras_params != hf_results["params"]:
        failures.append("parameter count")
    compare_logits(keras_lm, inputs, hf_results, failures, warnings)
    compare_generation(keras_lm, inputs, hf_results, failures)
    del keras_lm
    keras.utils.clear_session(free_memory=True)
    gc.collect()
    if failures:
        raise SystemExit(f"\nFAILED: {', '.join(failures)}")

    # Free the checked float32 model, then convert again in `--dtype` to
    # save, so the default run writes a bfloat16 preset.
    print(f"\n-> Saving the {FLAGS.dtype} preset to ./{preset}.")
    keras_lm = keras_hub.models.Qwen3OmniCausalLM.from_preset(
        f"hf://{hf_preset}", dtype=FLAGS.dtype
    )
    freeze_keras_model(keras_lm)
    keras_lm.save_to_preset(f"./{preset}")
    print("-> Preset saved.")

    # Reload the saved preset in float32 and check it still generates the
    # HF text, so a preset that does not round trip fails the script.
    del keras_lm
    keras.utils.clear_session(free_memory=True)
    gc.collect()
    print(f"\n-> Reloading ./{preset} in float32.")
    keras_lm = keras_hub.models.Qwen3OmniCausalLM.from_preset(
        f"./{preset}", dtype="float32"
    )
    freeze_keras_model(keras_lm)
    compare_generation(
        keras_lm,
        inputs,
        hf_results,
        failures,
        names={"image_small", "audio_short"},
    )
    if failures:
        raise SystemExit(f"\nFAILED: saved preset {', '.join(failures)}")

    print("\n" + "=" * 50)
    print("VALIDATION SUMMARY")
    print("=" * 50)
    if warnings:
        print("  warnings:")
        for warning in warnings:
            print(f"  ⚠ {warning}")
    print("\n=== Done! ===")


if __name__ == "__main__":
    flags.mark_flag_as_required("preset")
    app.run(main)
