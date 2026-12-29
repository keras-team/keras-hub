import json
import ntpath
import os
from unittest import mock

import keras
import pytest
from absl.testing import parameterized
from keras.src.utils import file_utils

from keras_hub.src.models.albert.albert_text_classifier import (
    AlbertTextClassifier,
)
from keras_hub.src.models.bert.bert_backbone import BertBackbone
from keras_hub.src.models.bert.bert_tokenizer import BertTokenizer
from keras_hub.src.models.gemma.gemma_backbone import GemmaBackbone
from keras_hub.src.models.preprocessor import Preprocessor
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.tokenizer import Tokenizer
from keras_hub.src.utils import tensor_utils
from keras_hub.src.utils.keras_utils import sharded_weights_available
from keras_hub.src.utils.preset_utils import CONFIG_FILE
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import tf_copy_gfile_to_cache
from keras_hub.src.utils.preset_utils import upload_preset
from keras_hub.src.utils.tensor_utils import tf

try:
    from kagglehub.exceptions import KaggleApiHTTPError
except ImportError:
    KaggleApiHTTPError = None

try:
    from huggingface_hub.utils import EntryNotFoundError
except ImportError:
    EntryNotFoundError = None


class PresetUtilsTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "vocabulary_size": 1024,
            "num_layers": 12,
            "num_query_heads": 8,
            "num_key_value_heads": 4,
            "hidden_dim": 32,
            "intermediate_dim": 64,
            "head_dim": 4,
            "sliding_window_size": 5,
            "attention_logit_soft_cap": 50,
            "final_logit_soft_cap": 30,
            "layer_norm_epsilon": 1e-6,
            "query_head_dim_normalize": False,
            "use_post_ffw_norm": True,
            "use_post_attention_norm": True,
            "use_sliding_window_attention": True,
        }

    @pytest.mark.large
    def test_sharded_weights(self):
        if not sharded_weights_available():
            self.skipTest("Sharded weights are not available.")

        # Create a GemmaBackbone instance with the specified init kwargs
        backbone = GemmaBackbone(**self.init_kwargs)  # ~422KB

        # Save the sharded weights.
        preset_dir = self.get_temp_dir()
        backbone.save_to_preset(preset_dir, max_shard_size=0.0002)
        self.assertTrue(
            os.path.exists(os.path.join(preset_dir, "model.weights.json"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(preset_dir, "model_00000.weights.h5"))
        )

        # Load the sharded weights.
        revived_backbone = GemmaBackbone.from_preset(preset_dir)
        for v1, v2 in zip(
            backbone.trainable_variables, revived_backbone.trainable_variables
        ):
            self.assertAllClose(v1, v2)

    @pytest.mark.large
    def test_sharded_weights_config(self):
        if not sharded_weights_available():
            self.skipTest("Sharded weights are not available.")

        # Create a GemmaBackbone instance with the specified init kwargs
        backbone = GemmaBackbone(**self.init_kwargs)  # ~422KB

        # Save the sharded weights.
        preset_dir = self.get_temp_dir()
        backbone.save_to_preset(preset_dir, max_shard_size=0.0002)
        config_file = os.path.join(preset_dir, "model.weights.json")
        self.assertTrue(os.path.exists(config_file))
        config = json.load(open(config_file, "r"))
        weight_map = config["weight_map"]
        # check the format of `weight_map`
        self.assertIsInstance(weight_map, dict)
        for key, value in weight_map.items():
            self.assertIsInstance(key, str)
            if isinstance(value, list):
                self.assertTrue(all(isinstance(item, str) for item in value))
            else:
                self.assertIsInstance(value, str)

    @pytest.mark.large
    def test_disabled_sharding(self):
        # Create a GemmaBackbone instance with the specified init kwargs
        backbone = GemmaBackbone(**self.init_kwargs)

        # Save the weights with `max_shard_size=None`
        preset_dir = self.get_temp_dir()
        backbone.save_to_preset(preset_dir, max_shard_size=None)
        self.assertTrue(
            os.path.exists(os.path.join(preset_dir, "model.weights.h5"))
        )
        self.assertFalse(
            os.path.exists(os.path.join(preset_dir, "model.weights.json"))
        )
        self.assertFalse(
            os.path.exists(os.path.join(preset_dir, "model_00000.weights.h5"))
        )

        # Load the weights.
        revived_backbone = GemmaBackbone.from_preset(preset_dir)
        for v1, v2 in zip(
            backbone.trainable_variables, revived_backbone.trainable_variables
        ):
            self.assertAllClose(v1, v2)

    @pytest.mark.large
    def test_preset_errors(self):
        with self.assertRaisesRegex(ValueError, "must be a string"):
            AlbertTextClassifier.from_preset(AlbertTextClassifier)

        with self.assertRaisesRegex(ValueError, "Unknown preset identifier"):
            AlbertTextClassifier.from_preset("snaggle://bort/bort/bort")

        backbone = BertBackbone.from_preset("bert_tiny_en_uncased")
        preset_dir = self.get_temp_dir()
        config = keras.utils.serialize_keras_object(backbone)
        config["registered_name"] = "keras_hub>BortBackbone"
        with open(os.path.join(preset_dir, CONFIG_FILE), "w") as config_file:
            config_file.write(json.dumps(config, indent=4))
        with self.assertRaisesRegex(ValueError, "class keras_hub>BortBackbone"):
            BertBackbone.from_preset(preset_dir)

    @pytest.mark.large
    @pytest.mark.requires_tf
    def test_tf_file_io(self):
        # Load a model from Kaggle to use as a test model.
        preset = "bert_tiny_en_uncased"
        backbone = BertBackbone.from_preset(preset)
        # Save the model on a local directory.
        temp_dir = self.get_temp_dir()
        local_preset_dir = os.path.join(temp_dir, "bert_preset")
        backbone.save_to_preset(local_preset_dir)
        # Load with "file://" which tf supports.
        backbone = BertBackbone.from_preset("file://" + local_preset_dir)

    @pytest.mark.large
    def test_upload_empty_preset(self):
        temp_dir = self.get_temp_dir()
        empty_preset = os.path.join(temp_dir, "empty")
        os.mkdir(empty_preset)
        uri = "kaggle://test/test/test"

        with self.assertRaises(FileNotFoundError):
            upload_preset(uri, empty_preset)

    @parameterized.parameters((CONFIG_FILE), ("model.weights.h5"))
    @pytest.mark.large
    def test_upload_with_missing_file(self, missing_file):
        # Load a model from Kaggle to use as a test model.
        preset = "bert_tiny_en_uncased"
        backbone = BertBackbone.from_preset(preset)
        tokenizer = BertTokenizer.from_preset(preset)

        # Save the model on a local directory.
        temp_dir = self.get_temp_dir()
        local_preset_dir = os.path.join(temp_dir, "bert_preset")
        backbone.save_to_preset(local_preset_dir)
        tokenizer.save_to_preset(local_preset_dir)

        # Delete the file that is supposed to be missing.
        missing_path = os.path.join(local_preset_dir, missing_file)
        os.remove(missing_path)

        # Verify error handling.
        with self.assertRaisesRegex(FileNotFoundError, "is missing"):
            upload_preset("kaggle://user/model/keras/variant", local_preset_dir)

    @pytest.mark.large
    def test_upload_with_invalid_json(self):
        # Load a model from Kaggle to use as a test model.
        preset = "bert_tiny_en_uncased"
        backbone = BertBackbone.from_preset(preset)
        tokenizer = BertTokenizer.from_preset(preset)

        # Save the model on a local directory.
        temp_dir = self.get_temp_dir()
        local_preset_dir = os.path.join(temp_dir, "bert_preset")
        backbone.save_to_preset(local_preset_dir)
        tokenizer.save_to_preset(local_preset_dir)

        # Re-write json file content to an invalid format.
        json_path = os.path.join(local_preset_dir, CONFIG_FILE)
        with open(json_path, "w") as file:
            file.write("Invalid!")

        # Verify error handling.
        with self.assertRaisesRegex(ValueError, "is an invalid json"):
            upload_preset("kaggle://test/test/test", local_preset_dir)

    def test_get_file_raises_file_not_found(self):
        local_dir = self.get_temp_dir()
        fake_path = "does_not_exist.json"

        with self.assertRaises(FileNotFoundError):
            get_file(local_dir, fake_path)

    @pytest.mark.skipif(
        KaggleApiHTTPError is None, reason="kagglehub is not installed"
    )
    def test_kaggle_error_translation(self):
        preset = "kaggle://keras/bert/keras/bert_base_en"
        # A 404 is a plain missing file.
        error = KaggleApiHTTPError("404 Client Error.")
        with mock.patch("kagglehub.model_download", side_effect=error):
            with self.assertRaisesRegex(FileNotFoundError, "doesn't exist"):
                get_file(preset, "missing.json")
        # A 403 is still FileNotFoundError (check_file_exists relies on
        # it), but the message points at gated-model consent.
        error = KaggleApiHTTPError("403 Client Error: Forbidden")
        with mock.patch("kagglehub.model_download", side_effect=error):
            with self.assertRaisesRegex(FileNotFoundError, "accept its terms"):
                get_file(preset, "missing.json")
        # Any other Kaggle API error should surface as-is, not as a
        # missing file.
        error = KaggleApiHTTPError("1994")
        with mock.patch("kagglehub.model_download", side_effect=error):
            with self.assertRaisesRegex(ValueError, "1994"):
                get_file(preset, "vocabulary.json")
        # Unrelated ValueErrors propagate as-is, never as a missing file.
        error = ValueError("some other error")
        with mock.patch("kagglehub.model_download", side_effect=error):
            with self.assertRaisesRegex(ValueError, "some other error"):
                get_file(preset, "vocabulary.json")

    @pytest.mark.skipif(
        EntryNotFoundError is None, reason="huggingface_hub is not installed"
    )
    def test_hf_missing_entry_translation(self):
        error = EntryNotFoundError("404 Client Error")
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=error):
            with self.assertRaises(FileNotFoundError):
                get_file("hf://username/bert_base_en", "missing.json")

    @parameterized.product(
        cls=[Tokenizer, Preprocessor],
        config_file=[
            "../outside.json",
            "/abs/outside.json",
            "my.tokenizer.json",
            "tokenizer.JSON",
        ],
    )
    def test_invalid_config_file(self, cls, config_file):
        pattern = r"\[A-Za-z0-9\]\[A-Za-z0-9_-\]\*\\\.json"
        with self.assertRaisesRegex(ValueError, pattern):
            cls(config_file=config_file)

        temp_dir = self.get_temp_dir()
        preset_dir = os.path.join(temp_dir, "preset")
        layer = cls()
        layer.config_file = config_file
        with self.assertRaisesRegex(ValueError, pattern):
            layer.save_to_preset(preset_dir)
        self.assertEqual(os.listdir(temp_dir), ["preset"])
        self.assertEqual(os.listdir(preset_dir), [])

    def test_custom_config_file(self):
        tokenizer = Tokenizer(config_file="clip_l_tokenizer.json")
        self.assertEqual(tokenizer.config_file, "clip_l_tokenizer.json")

    @pytest.mark.skipif(tf is None, reason="TensorFlow is not installed")
    def test_tf_copy_gfile_to_cache_uses_posix_url(self):
        with (
            mock.patch.object(tf.io.gfile, "copy") as mock_copy,
            mock.patch.dict("os.environ", {"KERAS_HOME": "C:\\keras"}),
            mock.patch("os.access", return_value=True),
            mock.patch("os.makedirs"),
            mock.patch("os.path", ntpath),
            mock.patch("ntpath.exists", return_value=False),
        ):
            tf_copy_gfile_to_cache(
                "gs://bucket/model", "assets/tokenizer/vocabulary.txt"
            )

        mock_copy.assert_called_once()
        copy_url = mock_copy.call_args[0][0]
        self.assertEqual(
            copy_url, "gs://bucket/model/assets/tokenizer/vocabulary.txt"
        )

    def test_tf_copy_gfile_to_cache_without_tf_uses_file_utils(self):
        keras_home = self.get_temp_dir()
        with (
            mock.patch.object(tensor_utils, "tf", None),
            mock.patch.object(file_utils, "copy") as mock_copy,
            mock.patch.dict("os.environ", {"KERAS_HOME": keras_home}),
        ):
            local_path = tf_copy_gfile_to_cache(
                "gs://bucket/model", "config.json"
            )
        mock_copy.assert_called_once_with(
            "gs://bucket/model/config.json", local_path
        )

    @parameterized.parameters(FileNotFoundError, PermissionError)
    def test_tf_copy_gfile_to_cache_without_tf_maps_missing_errors(
        self, error_cls
    ):
        keras_home = self.get_temp_dir()
        with (
            mock.patch.object(tensor_utils, "tf", None),
            mock.patch.object(
                file_utils, "copy", side_effect=error_cls("denied or missing")
            ),
            mock.patch.dict("os.environ", {"KERAS_HOME": keras_home}),
            self.assertRaisesRegex(
                FileNotFoundError, "doesn't exist in preset directory"
            ),
        ):
            tf_copy_gfile_to_cache("gs://bucket/model", "missing.json")

    @parameterized.parameters(False, True)
    def test_tf_copy_gfile_to_cache_does_not_mask_error(self, create_partial):
        keras_home = self.get_temp_dir()
        created = []

        def _failing_copy(src, dst):
            del src
            if create_partial:
                with open(dst, "wb") as f:
                    f.write(b"")
                created.append(dst)
            raise RuntimeError("boom")

        with (
            mock.patch.object(tensor_utils, "tf", None),
            mock.patch.object(file_utils, "copy", side_effect=_failing_copy),
            mock.patch.dict("os.environ", {"KERAS_HOME": keras_home}),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            tf_copy_gfile_to_cache("gs://bucket/model", "broken.json")
        for path in created:
            self.assertFalse(os.path.exists(path))
