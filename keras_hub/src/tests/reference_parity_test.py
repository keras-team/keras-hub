import os
import random
import tempfile
from unittest import mock

import keras
import numpy as np
from absl.testing import parameterized

from keras_hub.src.models.gpt2.gpt2_backbone import GPT2Backbone
from keras_hub.src.models.gpt2.gpt2_causal_lm import GPT2CausalLM
from keras_hub.src.models.qwen.qwen_backbone import QwenBackbone
from keras_hub.src.tests import reference_parity
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_gpt2

GPT2_CONFIG = {
    "vocab_size": 211,
    "n_positions": 64,
    "n_embd": 48,
    "n_layer": 3,
    "n_head": 4,
    # One id for both, as in GPT-2; the default is outside this vocabulary.
    "bos_token_id": 1,
    "eos_token_id": 1,
}


class ReferenceParityTest(TestCase):
    def test_unit_draw_fixed_value(self):
        # Every parity test depends on these values; change them on purpose.
        draw = reference_parity.unit_draw(0, "wte.weight", (2, 3))
        expected = [
            [-1.1977031545881198, 0.8892476811345476, -0.7633708311511904],
            [0.6460901334155383, -0.3194623459182225, 0.1709566494281259],
        ]
        self.assertAllEqual(draw, expected)

    def test_unit_draw_is_keyed(self):
        draw = reference_parity.unit_draw(0, "wte.weight", (100_000,))
        self.assertAllEqual(
            draw, reference_parity.unit_draw(0, "wte.weight", (100_000,))
        )
        other_seed = reference_parity.unit_draw(1, "wte.weight", (100_000,))
        other_key = reference_parity.unit_draw(0, "wpe.weight", (100_000,))
        self.assertFalse(np.array_equal(draw, other_seed))
        self.assertFalse(np.array_equal(draw, other_key))
        # The standard error of both moments is about 0.003.
        self.assertAllClose(draw.mean(), 0.0, atol=0.02)
        self.assertAllClose(draw.std(), 1.0, atol=0.02)

    def test_redraw_rules(self):
        from safetensors.numpy import save_file

        inv_freq = np.array([0.25, 0.5, 1.0, 2.0], dtype="float32")
        tensors = {
            "square.weight": np.zeros((9, 9), dtype="float32"),
            "wide.weight": np.zeros((2, 8), dtype="float32"),
            "dense.bias": np.array([3.0, 4.0, 5.0, 6.0], dtype="float32"),
            "norm.weight": np.ones((4,), dtype="float32"),
            "norm.bias": np.zeros((4,), dtype="float32"),
            "bn.running_mean": np.zeros((4,), dtype="float32"),
            "running_var": np.ones((32,), dtype="float32"),
            "inv_freq": inv_freq,
            "position_ids": np.arange(4, dtype="int64"),
        }
        roles = {
            "square.weight": ("parameter", "weight"),
            "wide.weight": ("parameter", "weight"),
            "dense.bias": ("parameter", "bias"),
            "norm.weight": ("parameter", "weight"),
            "norm.bias": ("parameter", "bias"),
            "bn.running_mean": ("buffer", "running_mean"),
            "running_var": ("buffer", "running_var"),
            "inv_freq": ("buffer", "inv_freq"),
            "position_ids": None,
        }

        def draw(key):
            shape = tensors[key].shape
            return reference_parity.unit_draw(0, key, shape)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.safetensors")
            save_file(tensors, path, metadata={"format": "pt"})
            reference_parity.redraw(path, roles)
            redrawn, metadata = reference_parity.read_safetensors(path)
            self.assertEqual(metadata, {"format": "pt"})
            self.assertAllClose(
                redrawn["square.weight"], 0.4 * draw("square.weight")
            )
            self.assertAllClose(
                redrawn["wide.weight"], 0.6 * draw("wide.weight")
            )
            self.assertAllClose(
                redrawn["dense.bias"], 0.25 * draw("dense.bias")
            )
            self.assertAllClose(
                redrawn["norm.weight"], 1.0 + 0.25 * draw("norm.weight")
            )
            self.assertAllClose(redrawn["norm.bias"], 0.25 * draw("norm.bias"))
            self.assertAllClose(
                redrawn["bn.running_mean"], 0.25 * draw("bn.running_mean")
            )
            expected_var = 0.5 + np.clip(
                draw("running_var") / np.sqrt(12.0) + 0.5, 0.0, 1.0
            )
            self.assertAllClose(redrawn["running_var"], expected_var)
            self.assertIn(0.5, redrawn["running_var"])
            self.assertIn(1.5, redrawn["running_var"])
            self.assertAllEqual(redrawn["inv_freq"], inv_freq)
            self.assertAllEqual(redrawn["position_ids"], np.arange(4))

    def test_marker_roles_rejects_mixed_tensor(self):
        import torch

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))

            def save_pretrained(self, directory):
                from safetensors.numpy import save_file

                save_file(
                    {"weight": np.array([[1.0, 2.0], [1.0, 1.0]], "float32")},
                    os.path.join(directory, "model.safetensors"),
                )

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Cannot tell"):
                reference_parity.marker_roles(TinyModel(), directory)

    def test_marker_roles_uses_state_dict(self):
        import torch
        from safetensors.torch import save_file

        class Child(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("running_mean", torch.zeros(2))

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))
                self.child = Child()
                # Same leaf name as child.running_mean, but non-persistent.
                self.register_buffer(
                    "running_mean", torch.full((2,), -7.0), persistent=False
                )
                self.register_buffer(
                    "position_ids", torch.arange(2, dtype=torch.int64)
                )

            def save_pretrained(self, directory):
                save_file(
                    self.state_dict(),
                    os.path.join(directory, "model.safetensors"),
                )

        model = TinyModel()
        with tempfile.TemporaryDirectory() as directory:
            roles = reference_parity.marker_roles(model, directory)
        self.assertEqual(
            roles,
            {
                "weight": ("parameter", "weight"),
                "child.running_mean": ("buffer", "running_mean"),
                "position_ids": None,
            },
        )
        self.assertAllEqual(
            model.running_mean.numpy(), np.full((2,), -7.0, "float32")
        )

    def test_text_inputs(self):
        token_ids, padding_mask = reference_parity.text_inputs(211)
        self.assertEqual(token_ids.shape, (4, 17))
        self.assertTrue(np.all(token_ids >= 5) and np.all(token_ids < 211))
        self.assertAllEqual(token_ids, reference_parity.text_inputs(211)[0])
        valid = [list(np.flatnonzero(row)) for row in padding_mask]
        self.assertEqual(valid[0], list(range(17)))
        self.assertEqual(valid[1], list(range(11)))
        self.assertEqual(valid[2], list(range(6, 17)))
        self.assertEqual(valid[3], [0, 1, 2] + list(range(6, 14)))

    def test_keras_inputs(self):
        token_ids, padding_mask = reference_parity.text_inputs(211)
        backbone = mock.Mock()
        backbone.input = {"token_ids": None, "padding_mask": None}
        inputs = reference_parity.keras_inputs(
            backbone, token_ids, padding_mask
        )
        self.assertEqual(sorted(inputs), ["padding_mask", "token_ids"])
        backbone.input["segment_ids"] = None
        inputs = reference_parity.keras_inputs(
            backbone, token_ids, padding_mask
        )
        self.assertAllEqual(inputs["segment_ids"][0], [0] * 8 + [1] * 9)

    def test_per_position_error(self):
        reference = np.array([[[2.0, 2.0, 2.0, 2.0], [0.01, 0.01, 0.01, 0.01]]])
        delta = np.array([[[0.0, 0.3, 0.0, 0.0], [0.0, 0.0, 0.0, 0.002]]])
        status, error = reference_parity.per_position_error(
            reference + delta, reference
        )
        self.assertEqual(status, "ok")
        # max(0.3 / 2, 0.002 / 0.01): each difference relative to the root
        # mean square of the reference at its position.
        self.assertAllClose(error, 0.2)

    def test_per_position_error_statuses(self):
        error = reference_parity.per_position_error
        reference = np.zeros((2, 3, 4))
        nan = reference.copy()
        nan[0, 1, 2] = np.nan
        inf = reference.copy()
        inf[1, 2, 3] = np.inf
        self.assertEqual(error(np.zeros((2, 3, 5)), reference), ("shape", None))
        self.assertEqual(error(nan, reference), ("nonfinite_keras", None))
        self.assertEqual(error(inf, reference), ("nonfinite_keras", None))
        self.assertEqual(error(reference, nan), ("nonfinite_reference", None))
        # Masked positions are left out, even when they are not finite.
        mask = np.ones((2, 3))
        mask[0, 1] = 0
        self.assertEqual(error(nan, reference, mask), ("ok", 0.0))
        # Where the reference is zero, any other output fails.
        self.assertGreater(error(reference + 1e-9, reference)[1], 1.0)

    def test_check_parity(self):
        check = reference_parity.check_parity
        self.assertIsNone(check({"hidden": ("ok", 1e-5)}))
        self.assertIn(
            "hidden 2.00e-04",
            check({"hidden": ("ok", 2e-4), "logits": ("ok", 0)}),
        )
        # Threshold compares the unrounded value, even if rounded when printed.
        self.assertEqual(
            check({"hidden": ("ok", 1.001e-4)}),
            "per-position error above 1e-04: hidden 1.00e-04",
        )
        self.assertEqual(
            check({"hidden": ("ok", 1.04e-4)}),
            "per-position error above 1e-04: hidden 1.04e-04",
        )
        self.assertIn(
            "logits: NaN or inf in the Keras output",
            check({"hidden": ("ok", 0.0), "logits": ("nonfinite_keras", None)}),
        )

    def test_judge_checks(self):
        def judge(**errors):
            comparisons = {
                check: {"hidden": ("ok", error)}
                for check, error in errors.items()
            }
            return reference_parity.judge_checks(comparisons)

        # A failing check is a failure, with a hint.
        failures = judge(revealing=2e-4)
        self.assertLen(failures, 1)
        self.assertStartsWith(
            failures[0],
            "revealing: per-position error above 1e-04: hidden 2.00e-04\n  "
            "Weights drawn at full scale: look for a swapped, transposed",
        )
        # A check that did not run, as after a failed load, is not judged.
        self.assertEqual(judge(), [])

    def test_compare_outputs_missing_and_masking(self):
        ones = np.ones((1, 2, 1))
        pooled = np.ones((1, 2))
        mask = np.array([[1, 0]])
        comparison = reference_parity.compare_outputs(
            {"hidden": ones, "logits": ones},
            {"hidden": ones, "pooled": pooled},
            mask,
        )
        self.assertEqual(comparison["pooled"], ("missing_keras", None))
        self.assertEqual(comparison["logits"], ("missing_reference", None))
        self.assertIsNotNone(reference_parity.check_parity(comparison))
        # Empty comparisons fail on missing `hidden`.
        empty = reference_parity.compare_outputs({}, {}, mask)
        self.assertEqual(empty, {"hidden": ("missing_reference", None)})
        self.assertEqual(reference_parity.largest_error({}), float("inf"))
        # Masked positions are ignored for hidden/logits, not for pooled.
        comparison = reference_parity.compare_outputs(
            {
                "hidden": np.array([[[1.0], [99.0]]]),
                "logits": np.array([[[2.0], [99.0]]]),
                "pooled": np.array([[1.0, 2.0]]),
            },
            {"hidden": ones, "logits": ones, "pooled": pooled},
            mask,
        )
        self.assertEqual(
            comparison,
            {
                "hidden": ("ok", 0.0),
                "pooled": ("ok", 1.0),
                "logits": ("ok", 1.0),
            },
        )

    @parameterized.named_parameters(
        ("matches_mask", 2),
        ("differs_from_mask", 3),
    )
    def test_classifier_logits_have_no_sequence_axis(self, num_classes):
        ones = np.ones((1, 2, 1))
        reference_logits = np.ones((1, num_classes))
        keras_logits = reference_logits.copy()
        keras_logits[0, 1] = 2.0
        mask = np.array([[1, 0]])
        comparison = reference_parity.compare_outputs(
            {"hidden": ones, "logits": keras_logits},
            {"hidden": ones, "logits": reference_logits},
            mask,
        )
        self.assertEqual(
            comparison, {"hidden": ("ok", 0.0), "logits": ("ok", 1.0)}
        )

    @parameterized.named_parameters(
        (
            "nonfinite",
            {"hidden": np.array([[[np.nan, 2.0], [3.0, 4.0]]])},
            "invalid comparison",
        ),
        ("shape", {"hidden": np.zeros((1, 2, 3))}, "invalid comparison"),
        ("missing", {}, "invalid comparison"),
        (
            "no_movement",
            {"hidden": np.array([[[1.0, 2.0], [3.0, 4.0]]])},
            "moved hidden by only",
        ),
    )
    def test_check_negative_control_invalid_and_no_movement(
        self, rolled, expected_text
    ):
        original = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32"
        )
        embeddings = keras.Variable(original.copy(), name="embeddings")
        backbone = mock.Mock()
        backbone.token_embedding.embeddings = embeddings
        reference = {"hidden": np.array([[[1.0, 2.0], [3.0, 4.0]]])}
        mask = np.ones((1, 2), dtype="int32")
        seen = []

        def fake_outputs(*args, **kwargs):
            seen.append(np.array(keras.ops.convert_to_numpy(embeddings.value)))
            return rolled

        with mock.patch.object(
            reference_parity, "keras_outputs", side_effect=fake_outputs
        ):
            _, problems = reference_parity.check_negative_control(
                backbone, None, {}, reference, mask
            )
        self.assertLen(seen, 1)
        self.assertAllEqual(seen[0], np.roll(original, 1, axis=0))
        self.assertLen(problems, 1)
        self.assertIn("negative control:", problems[0])
        self.assertIn(expected_text, problems[0])
        self.assertAllEqual(
            keras.ops.convert_to_numpy(embeddings.value), original
        )

    @parameterized.named_parameters(
        ("logits_unmoved", "logits", True, False, "logits"),
        ("pooled_unmoved", "pooled", True, False, "pooled"),
        ("hidden_unmoved", "logits", False, True, "hidden"),
        ("both_moved", "logits", True, True, None),
    )
    def test_check_negative_control_checks_each_output(
        self, second_name, move_hidden, move_second, unmoved_name
    ):
        original = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], "float32")
        embeddings = keras.Variable(original.copy(), name="embeddings")
        backbone = mock.Mock()
        backbone.token_embedding.embeddings = embeddings
        hidden = np.array([[[1.0, 1.0], [2.0, 2.0]]], "float32")
        second = np.array([[1.0, 1.0]], "float32")
        reference = {"hidden": hidden, second_name: second}
        rolled = {
            "hidden": hidden * (2.0 if move_hidden else 1.0),
            second_name: second * (1.5 if move_second else 1.0),
        }
        mask = np.ones((1, 2), dtype="int32")
        with mock.patch.object(
            reference_parity, "keras_outputs", return_value=rolled
        ):
            error, problems = reference_parity.check_negative_control(
                backbone, None, {}, reference, mask
            )
        if unmoved_name is None:
            self.assertEqual(problems, [])
            self.assertAllClose(error, 0.5)
        else:
            self.assertEqual(error, 0.0)
            self.assertLen(problems, 1)
            self.assertIn(f"moved {unmoved_name} by only 0.00e+00", problems[0])

    def test_negative_control_without_token_embedding(self):
        backbone = mock.Mock(token_embedding=None)
        error, problems = reference_parity.check_negative_control(
            backbone, None, {}, {}, None
        )
        self.assertEqual(error, 0.0)
        self.assertEqual(
            problems, ["negative control: backbone has no token embedding."]
        )

    def test_reference_outputs_skips_head_when_not_requested(self):
        import torch

        model = mock.Mock()
        model.base_model.return_value = mock.Mock(
            last_hidden_state=torch.ones((1, 2, 3)),
            pooler_output=None,
        )
        inputs = {
            "token_ids": np.ones((1, 2), dtype="int32"),
            "padding_mask": np.ones((1, 2), dtype="int32"),
        }
        outputs = reference_parity.reference_outputs(
            model, inputs, include_logits=False
        )
        model.assert_not_called()
        self.assertEqual(list(outputs), ["hidden"])
        self.assertAllEqual(outputs["hidden"], np.ones((1, 2, 3)))

    def run_with_errors(self, errors, problems=()):
        comparisons = {
            check: {"hidden": ("ok", error)} for check, error in errors.items()
        }
        outcome = (
            list(problems),
            comparisons,
            ["converter: convert_gpt2"],
        )
        with mock.patch.object(
            reference_parity, "run_checks", return_value=outcome
        ):
            self.run_reference_parity_test(
                model_type="gpt2",
                reference_class="GPT2LMHeadModel",
                config=GPT2_CONFIG,
                backbone_cls=GPT2Backbone,
            )

    def test_failures_fail_the_test(self):
        passing = {"revealing": 1e-5}
        failing = {"revealing": 1.3e-2}
        self.run_with_errors(passing)
        with self.assertRaisesRegex(
            AssertionError, "revealing: per-position error above 1e-04"
        ) as caught:
            self.run_with_errors(failing)
        message = str(caught.exception)
        self.assertStartsWith(
            message,
            "Reference parity of model_type `gpt2` "
            "(GPT2LMHeadModel against GPT2Backbone):",
        )
        self.assertIn("\nMeasured:\n  converter: convert_gpt2", message)
        # Problems fail the test, even when every parity check passes.
        with self.assertRaisesRegex(AssertionError, "negative control"):
            self.run_with_errors(passing, ["negative control: blind"])

    def test_describe_load_failure(self):
        def convert_weights():
            raise KeyError("h.0.attn.c_attn.weight")

        class BrokenTask:
            @staticmethod
            def from_preset(directory, preprocessor):
                convert_weights()

        def load():
            reference_parity.load_model("dir", BrokenTask)

        try:
            load()
        except KeyError as e:
            description = reference_parity.describe_load_failure(
                "BrokenTask.from_preset", e
            )
        # The frame that raised is named, with its file and line.
        self.assertIn("raised KeyError: 'h.0.attn.c_attn.weight'", description)
        self.assertIn(f'File "{__file__}", line', description)
        self.assertIn(
            'in convert_weights\n    raise KeyError("h.0', description
        )
        # Keeps the last three frames outside reference_parity.py.
        self.assertIn("in load\n", description)
        self.assertIn("in from_preset", description)
        self.assertIn("in convert_weights", description)
        self.assertNotIn("in test_describe_load_failure", description)
        self.assertNotIn(f'File "{reference_parity.__file__}"', description)

    @parameterized.named_parameters(
        ("explicit_cause", "cause", "Caused by: KeyError: 'root'"),
        (
            "implicit_context",
            "context",
            "During handling of: KeyError: 'root'",
        ),
        ("suppressed_context", "suppressed", None),
    )
    def test_describe_load_failure_exception_chain(self, mode, expected):
        try:
            try:
                raise KeyError("root")
            except KeyError as root:
                if mode == "cause":
                    raise RuntimeError("wrapper") from root
                if mode == "context":
                    raise RuntimeError("wrapper")
                raise RuntimeError("wrapper") from None
        except RuntimeError as e:
            description = reference_parity.describe_load_failure(
                "Backbone.from_preset", e
            )
        self.assertIn("raised RuntimeError: wrapper", description)
        if expected is None:
            self.assertNotIn("root", description)
        else:
            self.assertIn(expected, description)

    def test_misplaced_position_embeddings(self):
        import torch

        real_convert = convert_gpt2.convert_weights

        def roll_positions(backbone, loader, transformers_config):
            real_convert(backbone, loader, transformers_config)
            positions = backbone.position_embedding.position_embeddings
            original = np.array(keras.ops.convert_to_numpy(positions.value))
            positions.assign(np.roll(original, 1, axis=0))

        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        with mock.patch.object(convert_gpt2, "convert_weights", roll_positions):
            with self.assertRaisesRegex(
                AssertionError,
                r"revealing: per-position error above 1e-04: hidden",
            ):
                self.run_reference_parity_test(
                    model_type="gpt2",
                    reference_class="GPT2LMHeadModel",
                    config=GPT2_CONFIG,
                    backbone_cls=GPT2Backbone,
                    task_cls=GPT2CausalLM,
                )
        self.assertEqual(random.getstate(), py_state)
        self.assertEqual(np.random.get_state()[0], np_state[0])
        self.assertAllEqual(np.random.get_state()[1], np_state[1])
        self.assertEqual(np.random.get_state()[2:], np_state[2:])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))

    def test_errors_of_the_load(self):
        arguments = {
            "model_type": "gpt2",
            "reference_class": "GPT2LMHeadModel",
            "config": GPT2_CONFIG,
            "backbone_cls": GPT2Backbone,
            "task_cls": GPT2CausalLM,
        }

        def convert_weights(backbone, loader, transformers_config):
            raise KeyError("h.0.attn.c_attn.weight")

        # What the converter raises is a failed load, shown with its frame.
        with mock.patch.object(
            convert_gpt2, "convert_weights", convert_weights
        ):
            with self.assertRaisesRegex(
                AssertionError,
                r"load: `GPT2CausalLM.from_preset` raised KeyError: "
                r"'h.0.attn.c_attn.weight'\n(.*\n)*.*in convert_weights",
            ):
                self.run_reference_parity_test(**arguments)

    @parameterized.named_parameters(
        (
            "model_type_mismatch",
            "bert",
            GPT2Backbone,
            None,
            "`GPT2Model` saves model_type `gpt2`, not `bert`.",
        ),
        (
            "wrong_backbone_class",
            "gpt2",
            QwenBackbone,
            None,
            "returned GPT2Backbone, expected QwenBackbone.",
        ),
        (
            "missing_logits",
            "gpt2",
            GPT2Backbone,
            GPT2CausalLM,
            "`GPT2Model` has no logits to compare with `GPT2CausalLM`; "
            "save a class with a head.",
        ),
    )
    def test_run_reference_parity_test_argument_errors(
        self, model_type, backbone_cls, task_cls, expected
    ):
        with self.assertRaises(AssertionError) as caught:
            self.run_reference_parity_test(
                model_type=model_type,
                reference_class="GPT2Model",
                config=GPT2_CONFIG,
                backbone_cls=backbone_cls,
                task_cls=task_cls,
            )
        message = str(caught.exception)
        self.assertStartsWith(message, "Reference parity of model_type `")
        self.assertIn(expected, message)
        self.assertNotIn("missing from reference", message)
        self.assertNotIn("swapped", message)
        self.assertNotIn("Measured:", message)
