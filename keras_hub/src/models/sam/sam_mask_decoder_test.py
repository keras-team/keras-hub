import keras
from keras import ops
from keras import random

from keras_hub.src.models.sam.sam_mask_decoder import SAMMaskDecoder
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu


class SAMMaskDecoderTest(TestCase):
    def setUp(self):
        self.batch_size = 2
        self.image_size = 128
        self.init_kwargs = {
            "num_layers": 2,
            "hidden_size": 16,
            "intermediate_dim": 32,
            "num_heads": 8,
            "embedding_dim": 16,
            "num_multimask_outputs": 3,
            "iou_head_depth": 3,
            "iou_head_hidden_dim": 8,
        }
        self.inputs = {
            "image_embeddings": random.uniform(
                minval=0, maxval=1, shape=(1, 8, 8, 16)
            ),
            "prompt_sparse_embeddings": random.uniform(
                minval=0, maxval=1, shape=(1, 12, 16)
            ),
            "prompt_dense_embeddings": random.uniform(
                minval=0, maxval=1, shape=(1, 8, 8, 16)
            ),
            "prompt_dense_positional_embeddings": random.uniform(
                minval=0, maxval=1, shape=(1, 8, 8, 16)
            ),
        }

    def test_layer_basics(self):
        is_tf_gpu = keras.config.backend() == "tensorflow" and running_on_gpu()
        self.run_layer_test(
            cls=SAMMaskDecoder,
            init_kwargs=self.init_kwargs,
            input_data=self.inputs,
            expected_output_shape={
                "masks": (1, 4, 32, 32),
                "iou_pred": (1, 4),
            },
            expected_num_trainable_weights=120,
            run_precision_checks=False,
            run_training_check=not is_tf_gpu,
        )
        if is_tf_gpu:
            # TODO: Remove once `requirements-tensorflow-cuda.txt` upgrades past
            # TF 2.20, whose XLA Triton emitter fails to legalize `tt.reshape`
            # under `jit_compile=True` with Keras 3.16 (keras-team/keras#23782).
            class TestModel(keras.Model):
                def __init__(self, layer):
                    super().__init__()
                    self.layer = layer

                def call(self, x):
                    return self.layer(**x)

            layer = SAMMaskDecoder(**self.init_kwargs)
            output_data = layer(**self.inputs)
            input_data = {
                k: ops.convert_to_numpy(v) for k, v in self.inputs.items()
            }
            output_data = {
                k: ops.convert_to_numpy(v) for k, v in output_data.items()
            }
            model = TestModel(layer)
            model.compile(optimizer="sgd", loss="mse", jit_compile=False)
            model.fit(input_data, output_data, verbose=0)
