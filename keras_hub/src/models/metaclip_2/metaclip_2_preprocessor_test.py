import os

import numpy as np
from keras import ops

from keras_hub.src.models.metaclip_2.metaclip_2_causal_lm_preprocessor import (
    MetaCLIP2CausalLMPreprocessor,
)
from keras_hub.src.models.metaclip_2.metaclip_2_image_converter import (
    MetaCLIP2ImageConverter,
)
from keras_hub.src.models.metaclip_2.metaclip_2_tokenizer import (
    MetaCLIP2Tokenizer,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_empty_integer_prompts,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_enabled_tuple_and_installed_tensors,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    assert_tf_workflow_routing,
)
from keras_hub.src.tests.preprocessing_test_utils import (
    capture_tokenizer_prompts,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class MetaCLIP2CausalLMPreprocessorTest(TestCase):
    def setUp(self):
        # Use the XLM-RoBERTa test vocab since MetaCLIP 2 uses XLM-V
        # which is based on XLM-RoBERTa architecture
        self.tokenizer = MetaCLIP2Tokenizer(
            proto=os.path.join(
                self.get_test_data_dir(), "xlm_roberta_test_vocab.spm"
            )
        )
        self.image_converter = MetaCLIP2ImageConverter(
            image_size=(32, 32),
        )
        self.init_kwargs = {
            "tokenizer": self.tokenizer,
            "image_converter": self.image_converter,
            "sequence_length": 16,
        }
        self.input_data = {
            "prompts": ["the quick brown fox"],
            "images": np.ones((1, 64, 64, 3), dtype="float32"),
        }

    def test_preprocessor_basics(self):
        output = self.run_preprocessor_test(
            cls=MetaCLIP2CausalLMPreprocessor,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
        self.assertEqual(output["token_ids"].shape, (1, 16))
        self.assertEqual(output["images"].shape, (1, 32, 32, 3))

    def test_sequence_length_override(self):
        preprocessor = MetaCLIP2CausalLMPreprocessor(**self.init_kwargs)
        output = preprocessor(self.input_data, sequence_length=8)
        self.assertEqual(output["token_ids"].shape, (1, 8))

    def test_to_lower(self):
        preprocessor = MetaCLIP2CausalLMPreprocessor(
            **self.init_kwargs, to_lower=True
        )
        raw = {
            "prompts": ["THE QUICK BROWN FOX", "CAFÉ"],
            "images": np.ones((2, 64, 64, 3), dtype="float32"),
        }
        lower_raw = {
            "prompts": ["the quick brown fox", "cafÉ"],
            "images": raw["images"],
        }
        output = preprocessor(raw)
        lower_output = preprocessor(lower_raw)
        self.assertEqual(output["token_ids"].shape, (2, 16))
        self.assertAllEqual(output["token_ids"], lower_output["token_ids"])

        seen, (_, y_out, sw_out) = capture_tokenizer_prompts(
            self, preprocessor, [raw], y=[1, 0], sample_weight=[1.0, 2.0]
        )
        self.assertEqual(seen, [["the quick brown fox", "cafÉ"]])
        self.assertAllEqual(y_out, [1, 0])
        self.assertAllEqual(sw_out, [1.0, 2.0])

        no_lower = MetaCLIP2CausalLMPreprocessor(
            **self.init_kwargs, to_lower=False
        )
        seen, res = capture_tokenizer_prompts(
            self, no_lower, [{"prompts": ["CAFÉ"], "images": None}]
        )
        self.assertIsNone(res["images"])
        self.assertEqual(seen, [["CAFÉ"]])
        if tf is not None:
            with self.assertRaises(ValueError):
                no_lower({"prompts": ("a", "b"), "images": None})
            assert_empty_integer_prompts(
                self,
                preprocessor,
                [0, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            )
            self.assertAllEqual(
                preprocessor(
                    {
                        "prompts": (
                            tf.constant("the quick"),
                            tf.constant("brown fox"),
                        ),
                        "images": None,
                    }
                )["token_ids"],
                preprocessor(
                    {"prompts": ["the quick", "brown fox"], "images": None}
                )["token_ids"],
            )

        self.assertAllEqual(
            preprocessor(
                {
                    "prompts": [
                        np.array("THE QUICK"),
                        np.array("BROWN FOX"),
                    ],
                    "images": None,
                }
            )["token_ids"],
            preprocessor(
                {"prompts": ["the quick", "brown fox"], "images": None}
            )["token_ids"],
        )
        assert_enabled_tuple_and_installed_tensors(
            self,
            MetaCLIP2CausalLMPreprocessor,
            self.init_kwargs,
            ["THE QUICK", "BROWN FOX"],
            np.arange(2 * 32 * 32 * 3, dtype="float32").reshape(2, 32, 32, 3),
        )
        assert_tf_workflow_routing(
            self,
            MetaCLIP2CausalLMPreprocessor,
            self.init_kwargs,
            self.input_data,
        )

    def test_start_end_tokens(self):
        preprocessor = MetaCLIP2CausalLMPreprocessor(**self.init_kwargs)
        output = preprocessor(self.input_data)
        # Check that start token (0) is at the beginning
        token_ids = ops.convert_to_numpy(output["token_ids"])
        self.assertEqual(token_ids[0, 0], 0)
        # Check that end token (2) is present after the text tokens
        self.assertIn(2, token_ids[0])
