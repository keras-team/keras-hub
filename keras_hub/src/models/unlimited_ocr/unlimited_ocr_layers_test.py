import keras
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRCLIPEmbedding,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRExperts,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRImageFeatureExtractor,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRImageTextEmbeddingMerger,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRSamPositionEmbedding,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    UnlimitedOCRSparseMoeBlock,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    _bicubic_antialias_matrix,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    _bicubic_antialias_matrix_dynamic,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_layers import (
    _resize_bicubic,
)
from keras_hub.src.models.unlimited_ocr.unlimited_ocr_vision_encoder import (
    UnlimitedOCRVisionEncoder,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


def _tolerance(atol, rtol, gpu_atol, gpu_rtol):
    """Return the tolerances. GPU matmuls use TF32 and need larger ones."""
    if running_on_gpu():
        return {"atol": gpu_atol, "rtol": gpu_rtol}
    return {"atol": atol, "rtol": rtol}


class UnlimitedOCRSparseMoeBlockTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "hidden_dim": 16,
            "moe_intermediate_dim": 8,
            "num_shared_experts": 2,
            "num_experts": 4,
            "top_k": 2,
        }

    def test_layer_basics(self):
        self.run_layer_test(
            cls=UnlimitedOCRSparseMoeBlock,
            init_kwargs=self.init_kwargs,
            input_data=np.random.uniform(size=(2, 5, 16)).astype("float32"),
            expected_output_shape=(2, 5, 16),
            # The router (1), the experts (2) and the shared experts (3).
            expected_num_trainable_weights=6,
        )

    def test_moe_block_output(self):
        block = UnlimitedOCRSparseMoeBlock(
            **self.init_kwargs, routed_scaling_factor=1.5
        )
        rng = np.random.RandomState(0)
        x = rng.normal(size=(2, 5, 16)).astype("float32")
        block(x)
        for weight in block.weights:
            weight.assign(rng.normal(size=weight.shape).astype("float32"))
        # Values from `UnlimitedOcrTextMoe` in `transformers` 5.22.2. It ran
        # on the same input and weights. The first four features are kept.
        expected = [
            [
                [11.2993, -13.7247, 24.6924, 98.1177],
                [37.8279, 27.4235, -2.6267, 1.0697],
                [-12.6825, -16.4118, -136.3914, 116.7998],
                [-8.8172, -57.0034, -51.8629, -4.8857],
                [-6.0046, 9.3282, -4.2227, 4.0653],
            ],
            [
                [39.4222, -62.1956, 2.2394, -5.1314],
                [-19.8916, 41.2361, 35.1987, 41.0857],
                [-33.0869, -66.0942, -57.0858, 33.1090],
                [-9.2994, 5.7807, 4.2842, -8.1439],
                [-2.1699, 19.2043, -7.7140, -89.7425],
            ],
        ]
        output = ops.convert_to_numpy(block(x))
        self.assertAllClose(
            output[:, :, :4], expected, **_tolerance(1e-3, 1e-4, 0.1, 2e-3)
        )

    def test_group_limited_greedy_routing(self):
        init_kwargs = {
            **self.init_kwargs,
            "num_experts": 8,
            "top_k": 2,
            "topk_method": "group_limited_greedy",
            "num_expert_groups": 4,
            "num_topk_groups": 1,
        }
        block = UnlimitedOCRSparseMoeBlock(**init_kwargs)
        rng = np.random.RandomState(2)
        x = rng.normal(size=(2, 6, 16)).astype("float32")
        block(x)
        for weight in block.weights:
            weight.assign(rng.normal(size=weight.shape).astype("float32"))
        # Values from `UnlimitedOcrTextMoe` in `transformers` 5.22.2. It ran
        # with `topk_method="group_limited_greedy"` on the same input and
        # weights. The first four features are kept.
        expected = [
            [
                [-41.9902, 73.4918, -29.1066, 17.4473],
                [-2.4783, 65.1893, 13.9536, 15.6958],
                [92.4003, -203.0190, 71.1574, -105.3761],
                [-1.1046, 22.5325, 40.0432, 6.3617],
                [98.6388, -140.6958, 134.8698, -150.8628],
                [-2.7233, -10.3957, 53.0728, 23.5275],
            ],
            [
                [-88.7326, -28.9219, 104.5848, 5.9854],
                [-22.5478, 39.4027, -6.3636, 68.7357],
                [-63.6477, -22.1312, -31.9116, -59.5232],
                [84.2800, -173.6494, 31.3739, -143.1374],
                [30.2601, 65.0683, 171.4944, -19.0507],
                [-16.4466, -27.1621, -16.8237, 5.2051],
            ],
        ]
        output = ops.convert_to_numpy(block(x))
        self.assertAllClose(
            output[:, :, :4], expected, **_tolerance(1e-3, 1e-4, 0.1, 2e-3)
        )

    def test_invalid_group_arguments(self):
        with self.assertRaises(ValueError):
            UnlimitedOCRSparseMoeBlock(**self.init_kwargs, topk_method="x")
        with self.assertRaises(ValueError):
            UnlimitedOCRSparseMoeBlock(
                **self.init_kwargs,
                topk_method="group_limited_greedy",
                num_expert_groups=3,
            )
        with self.assertRaises(ValueError):
            UnlimitedOCRSparseMoeBlock(
                **self.init_kwargs,
                topk_method="group_limited_greedy",
                num_expert_groups=2,
                num_topk_groups=3,
            )

    def test_one_token_input_matches_the_longer_input(self):
        # A decode step has one token. The block gathers the selected
        # experts for it. The output must equal the output of the same
        # token in a longer sequence, where the block runs every expert.
        block = UnlimitedOCRSparseMoeBlock(**self.init_kwargs)
        rng = np.random.RandomState(1)
        x = rng.normal(size=(2, 5, 16)).astype("float32")
        block(x)
        for weight in block.weights:
            weight.assign(rng.normal(size=weight.shape).astype("float32"))
        full = ops.convert_to_numpy(block(x))
        for position in range(5):
            step = ops.convert_to_numpy(block(x[:, position : position + 1]))
            self.assertAllClose(
                step[:, 0],
                full[:, position],
                **_tolerance(1e-4, 1e-4, 0.1, 2e-3),
            )


class UnlimitedOCRExpertsTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "num_experts": 4,
            "hidden_dim": 16,
            "intermediate_dim": 8,
        }
        rng = np.random.RandomState(0)
        self.tokens = rng.normal(size=(6, 16)).astype("float32")
        gate_up_kernel = 0.2 * rng.normal(size=(4, 16, 16))
        down_kernel = 0.2 * rng.normal(size=(4, 8, 16))
        self.gate_up_kernel = gate_up_kernel.astype("float32")
        self.down_kernel = down_kernel.astype("float32")
        top_k_weights = rng.uniform(size=(6, 2)).astype("float32")
        # Experts 1 and 3 get no token.
        top_k_index = np.array([[0, 2], [2, 0]] * 3)
        self.top_k_index = top_k_index
        self.routing_weights = np.zeros((6, 4), dtype="float32")
        np.put_along_axis(
            self.routing_weights, top_k_index, top_k_weights, axis=1
        )

    def test_layer_basics(self):
        self.run_layer_test(
            cls=UnlimitedOCRExperts,
            init_kwargs=self.init_kwargs,
            input_data={
                "hidden_states": self.tokens,
                "routing_weights": self.routing_weights,
            },
            expected_output_shape=(6, 16),
            # The gate and up kernels (1) and the down kernels (1).
            expected_num_trainable_weights=2,
        )

    def test_experts_output(self):
        layer = UnlimitedOCRExperts(**self.init_kwargs)
        layer(self.tokens, self.routing_weights)
        layer.gate_up_kernel.assign(self.gate_up_kernel)
        layer.down_kernel.assign(self.down_kernel)
        # Values from `UnlimitedOcrTextExperts` in `transformers` 5.22.2. It
        # ran on the same input, kernels and routing. Every third token and
        # the first four features are kept.
        expected = [
            [-0.2481, 0.2337, 0.2128, -0.0836],
            [0.0909, 0.0835, -0.1409, -0.1406],
            [-0.0224, 0.2145, -0.1357, -0.1556],
        ]
        output = ops.convert_to_numpy(layer(self.tokens, self.routing_weights))
        self.assertAllClose(output[::2, :4], expected, atol=1e-3, rtol=1e-4)

    def test_top_indices_match_the_loop_over_all_experts(self):
        layer = UnlimitedOCRExperts(**self.init_kwargs)
        layer(self.tokens, self.routing_weights)
        layer.gate_up_kernel.assign(self.gate_up_kernel)
        layer.down_kernel.assign(self.down_kernel)
        dense = layer(self.tokens, self.routing_weights)
        gathered = layer(self.tokens, self.routing_weights, self.top_k_index)
        self.assertAllClose(
            gathered, dense, **_tolerance(1e-5, 1e-5, 2e-3, 2e-3)
        )

    def test_silu_runs_in_float32_for_bfloat16(self):
        # PyTorch `F.silu` computes in float32 and casts back to bfloat16.
        layer = UnlimitedOCRExperts(
            num_experts=1,
            hidden_dim=16,
            intermediate_dim=8,
            dtype="bfloat16",
        )
        x = np.random.RandomState(1).normal(size=(64, 16)).astype("float32")
        routing_weights = np.ones((64, 1), "float32")
        layer(x, routing_weights)
        layer.gate_up_kernel.assign(self.gate_up_kernel[:1])
        layer.down_kernel.assign(self.down_kernel[:1])
        hidden_states = ops.cast(x, "bfloat16")
        gate_up = ops.matmul(hidden_states, layer.gate_up_kernel[0])
        gate, up = ops.split(gate_up, 2, axis=-1)
        activated = ops.cast(ops.silu(ops.cast(gate, "float32")), "bfloat16")
        expected_dense = ops.matmul(up * activated, layer.down_kernel[0])
        dense = layer(x, routing_weights)
        self.assertAllClose(
            ops.cast(dense, "float32"),
            ops.cast(expected_dense, "float32"),
            atol=1e-6,
            rtol=1e-6,
        )

        top_indices = np.zeros((64, 1), "int32")
        selected_gate_up = ops.take(
            layer.gate_up_kernel, top_indices[:, 0], axis=0
        )
        selected_down = ops.take(layer.down_kernel, top_indices[:, 0], axis=0)
        gate_up = ops.einsum("th,thf->tf", hidden_states, selected_gate_up)
        gate, up = ops.split(gate_up, 2, axis=-1)
        activated = ops.cast(ops.silu(ops.cast(gate, "float32")), "bfloat16")
        expected_gathered = ops.einsum(
            "ti,tih->th", up * activated, selected_down
        )
        gathered = layer(x, routing_weights, top_indices)
        self.assertAllClose(
            ops.cast(gathered, "float32"),
            ops.cast(expected_gathered, "float32"),
            atol=1e-6,
            rtol=1e-6,
        )


class UnlimitedOCRResizeTest(TestCase):
    def test_bicubic_matrix_is_identity_for_equal_sizes(self):
        self.assertAllClose(_bicubic_antialias_matrix(7, 7), np.eye(7))

    def test_bicubic_matrix_rows_sum_to_one(self):
        for size_in, size_out in ((16, 10), (16, 5), (4, 9), (64, 40)):
            matrix = _bicubic_antialias_matrix(size_in, size_out)
            self.assertEqual(matrix.shape, (size_out, size_in))
            self.assertAllClose(matrix.sum(axis=1), np.ones(size_out))

    def test_dynamic_bicubic_matrix_matches_static_matrix(self):
        for size_in, size_out in ((16, 10), (16, 5), (4, 9), (7, 7)):
            dynamic = _bicubic_antialias_matrix_dynamic(
                size_in, ops.convert_to_tensor(size_out, dtype="int32")
            )
            self.assertAllClose(
                dynamic,
                _bicubic_antialias_matrix(size_in, size_out),
                atol=1e-5,
                rtol=1e-5,
            )

    @pytest.mark.tf_only
    def test_bicubic_resize_with_tensor_size_matches_static_size(self):
        x = ops.convert_to_tensor(
            np.random.normal(size=(1, 16, 16, 3)).astype("float32")
        )
        size = (ops.convert_to_tensor(10), ops.convert_to_tensor(24))
        self.assertAllClose(
            _resize_bicubic(x, size),
            _resize_bicubic(x, (10, 24)),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_bicubic_resize_matches_keras_antialias_resize(self):
        # Keras resizes with the same kernel as PyTorch `antialias=True`.
        x = np.random.normal(size=(1, 16, 16, 3)).astype("float32")
        for size in ((10, 10), (5, 7), (16, 16), (24, 20)):
            expected = ops.image.resize(
                x,
                size,
                interpolation="bicubic",
                antialias=True,
                data_format="channels_last",
            )
            actual = _resize_bicubic(ops.convert_to_tensor(x), size)
            self.assertAllClose(
                actual, expected, **_tolerance(1e-4, 1e-4, 5e-3, 5e-3)
            )


class UnlimitedOCRSamPositionEmbeddingTest(TestCase):
    def test_layer_basics(self):
        self.run_layer_test(
            cls=UnlimitedOCRSamPositionEmbedding,
            init_kwargs={"grid_size": 4, "hidden_dim": 3},
            input_data=np.random.uniform(size=(2, 4, 4, 3)).astype("float32"),
            expected_output_shape=(2, 4, 4, 3),
            # The position table.
            expected_num_trainable_weights=1,
        )

    def test_sam_position_embedding(self):
        layer = UnlimitedOCRSamPositionEmbedding(grid_size=4, hidden_dim=3)
        x = np.random.uniform(size=(2, 4, 4, 3)).astype("float32")
        layer.build(x.shape)
        table = np.random.uniform(size=(1, 4, 4, 3)).astype("float32")
        layer.pos_embed.assign(table)
        # The same grid adds the table without a resize.
        self.assertAllClose(layer(x), x + table, atol=1e-6)
        # Another grid resizes the table to the new grid.
        small = np.zeros((2, 3, 3, 3), "float32")
        output = ops.convert_to_numpy(layer(small))
        self.assertEqual(output.shape, (2, 3, 3, 3))
        # The resized table is the bicubic resize of the original table.
        expected = ops.convert_to_numpy(
            _resize_bicubic(ops.convert_to_tensor(table), (3, 3))
        )
        self.assertAllClose(
            output, np.broadcast_to(expected, (2, 3, 3, 3)), atol=1e-5
        )
        self.assertGreater(np.abs(output).max(), 0.1)


class UnlimitedOCRCLIPEmbeddingTest(TestCase):
    def test_layer_basics(self):
        self.run_layer_test(
            cls=UnlimitedOCRCLIPEmbedding,
            init_kwargs={"hidden_dim": 4, "grid_size": 3},
            input_data=np.random.uniform(size=(2, 3, 3, 4)).astype("float32"),
            expected_output_shape=(2, 10, 4),
            # The class embedding and the position table.
            expected_num_trainable_weights=2,
        )

    def test_clip_embedding(self):
        layer = UnlimitedOCRCLIPEmbedding(hidden_dim=4, grid_size=3)
        x = np.random.uniform(size=(2, 3, 3, 4)).astype("float32")
        layer.build(x.shape)
        class_embedding = np.random.uniform(size=(4,)).astype("float32")
        positions = np.random.uniform(size=(10, 4)).astype("float32")
        layer.class_embedding.assign(class_embedding)
        layer.position_embedding.assign(positions)
        output = ops.convert_to_numpy(layer(x))
        tokens = np.concatenate(
            [np.broadcast_to(class_embedding, (2, 1, 4)), x.reshape(2, 9, 4)],
            axis=1,
        )
        self.assertAllClose(output, tokens + positions[None], atol=1e-6)
        # A smaller grid resizes only the patch positions.
        small = ops.convert_to_numpy(layer(x[:, :2, :2]))
        self.assertEqual(small.shape, (2, 5, 4))
        self.assertAllClose(
            small[:, 0],
            np.broadcast_to(class_embedding + positions[0], (2, 4)),
            atol=1e-6,
        )
        grid = positions[1:].reshape(1, 3, 3, 4)
        resized = ops.convert_to_numpy(
            _resize_bicubic(ops.convert_to_tensor(grid), (2, 2))
        ).reshape(1, 4, 4)
        patches = x[:, :2, :2].reshape(2, 4, 4)
        self.assertAllClose(small[:, 1:], patches + resized, atol=1e-5)


class UnlimitedOCRMergerTest(TestCase):
    def setUp(self):
        self.hidden_dim = 2
        self.image_token_id = 7
        # Sample 0 has an image with 2 tile columns and 1 row, and an image
        # with no tile. Sample 1 has an image with 1 tile column and 2 rows,
        # and one padding image. A tile has 2x2 tokens. A global view has 1
        # token. Sample 0 has 13 + 3 image tokens. Sample 1 has 15.
        rng = np.random.RandomState(1)
        self.global_features = rng.normal(size=(4, 1, 2)).astype("float32")
        self.local_features = rng.normal(size=(4, 4, 2)).astype("float32")
        self.token_embeddings = rng.normal(size=(2, 18, 2)).astype("float32")
        self.image_newline = rng.normal(size=(2,)).astype("float32")
        self.view_separator = rng.normal(size=(2,)).astype("float32")
        token_ids = np.full((2, 18), 3, dtype="int32")
        token_ids[0, 1:17] = self.image_token_id
        token_ids[1, 2:17] = self.image_token_id
        self.input_data = {
            "token_ids": token_ids,
            "token_embeddings": self.token_embeddings,
            "global_features": self.global_features,
            "local_features": self.local_features,
            "patches_grid": np.array(
                [[[2, 1], [0, 0]], [[1, 2], [-1, -1]]], dtype="int32"
            ),
        }

    def test_layer_basics(self):
        self.run_layer_test(
            cls=UnlimitedOCRImageTextEmbeddingMerger,
            init_kwargs={
                "hidden_dim": self.hidden_dim,
                "image_token_id": self.image_token_id,
            },
            input_data=self.input_data,
            expected_output_shape=(2, 18, 2),
            # The newline and the view separator.
            expected_num_trainable_weights=2,
            # The feature banks have a batch size other than the text.
            run_training_check=False,
        )

    def test_merger_output(self):
        layer = UnlimitedOCRImageTextEmbeddingMerger(
            hidden_dim=self.hidden_dim, image_token_id=self.image_token_id
        )
        layer(**self.input_data)
        layer.image_newline.assign(self.image_newline)
        layer.view_separator.assign(self.view_separator)
        # Values from `get_image_features` of `UnlimitedOcrModel` in
        # `transformers` 5.22.2. It ran on the same features. The features of
        # each image replace the placeholders of the sample in order.
        expected = [
            [
                [-0.1918, -0.8876],
                [0.3190, -0.2494],
                [1.4621, -2.0601],
                [-0.1724, -0.8779],
                [0.0422, 0.5828],
                [0.8462, -0.8595],
                [-0.3224, -0.3841],
                [1.1338, -1.0999],
                [-1.1006, 1.1447],
                [0.9016, 0.5025],
                [0.8462, -0.8595],
                [1.6243, -0.6118],
                [0.8462, -0.8595],
                [0.3505, -1.3123],
                [-0.5282, -1.0730],
                [0.8462, -0.8595],
                [0.3505, -1.3123],
                [0.3156, -2.0222],
            ],
            [
                [-0.3062, 0.8280],
                [0.2301, 0.7620],
                [0.9009, -0.6837],
                [-0.1229, -0.9358],
                [0.8462, -0.8595],
                [-0.2679, 0.5304],
                [-0.6917, -0.3968],
                [0.8462, -0.8595],
                [-0.6872, -0.8452],
                [-0.6712, -0.0127],
                [0.8462, -0.8595],
                [-1.1173, 0.2344],
                [1.6598, 0.7420],
                [0.8462, -0.8595],
                [0.8654, -2.3015],
                [0.8462, -0.8595],
                [0.3505, -1.3123],
                [-1.3731, 0.3152],
            ],
        ]
        output = ops.convert_to_numpy(layer(**self.input_data))
        self.assertAllClose(output, expected, atol=1e-4)

    def test_merger_rejects_more_placeholders_than_features(self):
        # Each sample has one image of 3 tokens (1 global token, 1 newline
        # and 1 separator). Sample 0 has 4 placeholders.
        d = self.hidden_dim
        token_ids = np.full((2, 6), 3, dtype="int32")
        token_ids[0, 1:5] = self.image_token_id
        token_ids[1, 1:4] = self.image_token_id
        layer = UnlimitedOCRImageTextEmbeddingMerger(
            hidden_dim=d, image_token_id=self.image_token_id
        )
        arguments = (
            token_ids,
            np.zeros((2, 6, d), "float32"),
            np.ones((2, 1, d), "float32"),
            np.zeros((0, 4, d), "float32"),
            np.zeros((2, 1, 2), "int32"),
        )
        with self.assertRaisesRegex(ValueError, "placeholder"):
            layer(*arguments)
        token_ids[0, 4] = 3
        layer(*arguments)

    def test_merger_rejects_placeholders_for_a_padding_image(self):
        # Each real image has no tile and gives 3 tokens (1 global token,
        # 1 newline and 1 separator). Sample 1 has one real image and one
        # padding image, so it gives 3 tokens.
        d = self.hidden_dim
        token_ids = np.full((2, 8), 3, dtype="int32")
        token_ids[0, 1:7] = self.image_token_id
        token_ids[1, 1:5] = self.image_token_id
        layer = UnlimitedOCRImageTextEmbeddingMerger(
            hidden_dim=d, image_token_id=self.image_token_id
        )
        arguments = (
            token_ids,
            np.zeros((2, 8, d), "float32"),
            np.ones((4, 1, d), "float32"),
            np.zeros((0, 4, d), "float32"),
            np.array([[[0, 0], [0, 0]], [[0, 0], [-1, -1]]], "int32"),
        )
        with self.assertRaisesRegex(ValueError, "Sample 1"):
            layer(*arguments)
        token_ids[1, 4] = 3
        layer(*arguments)

    def test_merger_rejects_fewer_placeholders_than_features(self):
        # Each real image has no tile and gives 3 tokens. Row 0 has two real
        # images (6 tokens). Row 1 has one real image and one padding image
        # (3 tokens). Row 2 has no image (0 tokens).
        d = self.hidden_dim
        counts = [6, 3, 0]
        layer = UnlimitedOCRImageTextEmbeddingMerger(
            hidden_dim=d, image_token_id=self.image_token_id
        )

        def run(counts):
            token_ids = np.full((3, 8), 3, dtype="int32")
            for row, count in enumerate(counts):
                token_ids[row, 1 : 1 + count] = self.image_token_id
            return layer(
                token_ids,
                np.zeros((3, 8, d), "float32"),
                np.ones((6, 1, d), "float32"),
                np.zeros((0, 4, d), "float32"),
                np.array(
                    [
                        [[0, 0], [0, 0]],
                        [[0, 0], [-1, -1]],
                        [[-1, -1], [-1, -1]],
                    ],
                    "int32",
                ),
            )

        run(counts)
        with self.assertRaisesRegex(ValueError, "Sample 0.*5.*6"):
            run([5, 3, 0])
        with self.assertRaisesRegex(ValueError, "Sample 1.*2.*3"):
            run([6, 2, 0])
        with self.assertRaisesRegex(ValueError, "Sample 2"):
            run([6, 3, 1])

    def test_merger_without_images(self):
        d = self.hidden_dim
        token_ids = np.full((2, 5), 3, dtype="int32")
        embeddings = np.random.normal(size=(2, 5, d)).astype("float32")
        layer = UnlimitedOCRImageTextEmbeddingMerger(
            hidden_dim=d, image_token_id=self.image_token_id
        )
        output = layer(
            token_ids,
            embeddings,
            np.zeros((0, 4, d), "float32"),
            np.zeros((0, 4, d), "float32"),
            np.zeros((2, 0, 2), "int32"),
        )
        self.assertAllClose(output, embeddings)

    def test_merger_with_an_empty_batch(self):
        d = self.hidden_dim
        layer = UnlimitedOCRImageTextEmbeddingMerger(
            hidden_dim=d, image_token_id=self.image_token_id
        )
        output = layer(
            np.zeros((0, 5), "int32"),
            np.zeros((0, 5, d), "float32"),
            np.zeros((0, 4, d), "float32"),
            np.zeros((0, 4, d), "float32"),
            np.zeros((0, 0, 2), "int32"),
        )
        self.assertEqual(tuple(output.shape), (0, 5, d))


class UnlimitedOCRImageFeatureExtractorTest(TestCase):
    def setUp(self):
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
        projector = keras.layers.Dense(12, name="multimodal_projector")
        self.init_kwargs = {
            "vision_encoder": vision_encoder,
            "multimodal_projector": projector,
        }
        self.extractor = UnlimitedOCRImageFeatureExtractor(**self.init_kwargs)

    def test_layer_basics(self):
        self.run_layer_test(
            cls=UnlimitedOCRImageFeatureExtractor,
            init_kwargs=self.init_kwargs,
            input_data={
                "pixel_values": np.zeros((2, 1, 64, 64, 3), "float32"),
                "pixel_values_local": np.zeros((1, 3, 40, 40, 3), "float32"),
            },
            # A 64 pixel view gives 2x2 tokens. A 40 pixel tile gives 2x2.
            expected_output_shape=((2, 4, 12), (3, 4, 12)),
            # The vision encoder (75) and the projector (2).
            expected_num_trainable_weights=77,
            # The inputs and the outputs have different batch sizes.
            run_training_check=False,
        )

    def test_empty_batches(self):
        global_features, local_features = self.extractor(
            np.zeros((2, 0, 128, 128, 3), "float32"),
            np.zeros((2, 0, 80, 80, 3), "float32"),
        )
        self.assertEqual(tuple(global_features.shape), (0, 16, 12))
        self.assertEqual(tuple(local_features.shape), (0, 9, 12))
