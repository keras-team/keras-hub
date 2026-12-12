import contextlib

from keras_hub.src.utils.preset_utils import SAFETENSOR_CONFIG_FILE
from keras_hub.src.utils.preset_utils import SAFETENSOR_FILE
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

try:
    import safetensors
except ImportError:
    safetensors = None


class SafetensorLoader(contextlib.ExitStack):
    def __init__(
        self,
        preset,
        prefix=None,
        fname=None,
        config_file=SAFETENSOR_CONFIG_FILE,
    ):
        super().__init__()

        if safetensors is None:
            raise ImportError(
                "Converting from the huggingface/transformers model format"
                "requires the safetensors package."
                "Please install with `pip install safetensors`."
            )

        self.preset = preset
        # `config_file` is the index of a sharded checkpoint, relative to
        # `preset`. It defaults to the index at the root of the preset. Pass
        # `None` for a single-file checkpoint that has no index to look for.
        if config_file is not None and check_file_exists(preset, config_file):
            self.safetensor_config = load_json(preset, config_file)
        else:
            self.safetensor_config = None
        self.safetensor_files = {}
        # Per-file caches: `safe_open(...).keys()` builds a new list on every
        # call, and the alias map read from the metadata never changes.
        self.safetensor_keys = {}
        self.safetensor_aliases = {}
        self.prefix = prefix

        if fname is not None and self.safetensor_config is not None:
            raise ValueError(
                f"Cannot specify `fname` if {config_file} exists. "
                f"Received: fname={fname}"
            )
        self.fname = fname  # Specify the name of the safetensor file.

    def get_prefixed_key(self, hf_weight_key, dict_like):
        """
        Determine and return a prefixed key for a given hf weight key.

        This method checks if there's a common prefix for the weight keys and
        caches it for future use.

        Args:
            hf_weight_key (str): The hf weight key to check for a prefix.
            dict_like (object): An object to get keys of safetensor file using
                keys() method.

        Returns:
            str: The full key including the prefix (if any).
        """
        # Check for exact matches first to handle mixed
        # root/nested weight maps.
        if hf_weight_key in dict_like.keys():
            return hf_weight_key

        if self.prefix is not None:
            full_key = self.prefix + hf_weight_key
            if full_key in dict_like.keys():
                return full_key

        for full_key in dict_like.keys():
            if full_key.endswith(hf_weight_key) and full_key != hf_weight_key:
                self.prefix = full_key[: -len(hf_weight_key)]
                return full_key

        self.prefix = ""
        return hf_weight_key

    def _get_safetensor_file(self, fname):
        if fname not in self.safetensor_files:
            path = get_file(self.preset, fname)
            file = self.enter_context(
                safetensors.safe_open(path, framework="np")
            )
            self.safetensor_files[fname] = file
            self.safetensor_keys[fname] = dict.fromkeys(file.keys())
        return self.safetensor_files[fname], self.safetensor_keys[fname]

    def has_tensor(self, hf_weight_key):
        """Check whether a weight exists in the safetensors checkpoint.

        Checks stored tensor keys and single-file metadata aliases while
        leaving `self.prefix` unchanged. Returns `False` when the default
        unindexed `model.safetensors` file is absent, and propagates
        `FileNotFoundError` when an explicit `fname` or an index-mapped shard
        file is missing.

        Args:
            hf_weight_key (str): The hf weight key to look up.

        Returns:
            bool: `True` if the tensor is present, `False` otherwise.
        """
        saved_prefix = self.prefix
        try:
            if self.safetensor_config is None:
                fname = (
                    self.fname if self.fname is not None else SAFETENSOR_FILE
                )
            else:
                weight_map = self.safetensor_config["weight_map"]
                full_key = self.get_prefixed_key(hf_weight_key, weight_map)
                if full_key not in weight_map:
                    return False
                fname = weight_map[full_key]

            try:
                _, stored_keys = self._get_safetensor_file(fname)
            except FileNotFoundError:
                if self.safetensor_config is None and self.fname is None:
                    return False
                raise

            full_key = self.get_prefixed_key(hf_weight_key, stored_keys)
            if full_key in stored_keys:
                return True
            self.prefix = saved_prefix
            return self.get_tied_key(hf_weight_key, fname) in stored_keys
        finally:
            self.prefix = saved_prefix

    def get_tensor(self, hf_weight_key):
        if self.safetensor_config is None:
            fname = self.fname if self.fname is not None else SAFETENSOR_FILE
        else:
            full_key = self.get_prefixed_key(
                hf_weight_key, self.safetensor_config["weight_map"]
            )
            fname = self.safetensor_config["weight_map"][full_key]

        file, stored_keys = self._get_safetensor_file(fname)
        full_key = self.get_prefixed_key(hf_weight_key, stored_keys)
        if full_key not in stored_keys:
            full_key = self.get_tied_key(hf_weight_key, fname)
        return file.get_tensor(full_key)

    def get_tied_key(self, hf_weight_key, fname):
        """Resolve a weight that is stored under a different (tied) name.

        Tied weights (e.g. a shared input/output embedding) are only stored
        once in a safetensors file. The other names are recorded in the file
        metadata as aliases pointing at the stored tensor, so look the key up
        there and follow the alias.

        Only single-file checkpoints are handled. For a sharded checkpoint
        the `weight_map` lookup in `get_tensor` runs first and raises
        `KeyError` for a name that exists only as an alias; neither
        `save_pretrained` nor `save_model` writes that layout today.

        Args:
            hf_weight_key (str): The hf weight key to resolve.
            fname (str): The safetensors file whose metadata holds the
                aliases.

        Returns:
            str: The key of the stored tensor the alias points at, or
                `hf_weight_key` unchanged if no alias exists.
        """
        if fname not in self.safetensor_aliases:
            stored_keys = self.safetensor_keys[fname]
            metadata = self.safetensor_files[fname].metadata() or {}
            self.safetensor_aliases[fname] = {
                alias: target
                for alias, target in metadata.items()
                if alias != "format"
                and alias not in stored_keys
                and target in stored_keys
            }
        aliases = self.safetensor_aliases[fname]
        if not aliases:
            return hf_weight_key
        alias = self.get_prefixed_key(hf_weight_key, aliases)
        return aliases.get(alias, hf_weight_key)

    def port_weight(self, keras_variable, hf_weight_key, hook_fn=None):
        hf_tensor = self.get_tensor(hf_weight_key)
        if hook_fn:
            hf_tensor = hook_fn(hf_tensor, list(keras_variable.shape))
        keras_variable.assign(hf_tensor)
