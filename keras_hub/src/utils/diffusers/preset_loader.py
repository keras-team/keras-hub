"""Convert diffusers pipelines to KerasHub."""

from keras_hub.src.utils.diffusers import convert_flux
from keras_hub.src.utils.diffusers import convert_flux2
from keras_hub.src.utils.preset_utils import PREPROCESSOR_CONFIG_FILE
from keras_hub.src.utils.preset_utils import PresetLoader
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import load_json
from keras_hub.src.utils.transformers import safetensor_utils
from keras_hub.src.utils.transformers.safetensor_utils import SafetensorLoader


class DiffusersSafetensorLoader(SafetensorLoader):
    """A `SafetensorLoader` over one component folder of a diffusers repo.

    Diffusers models (`transformer/`, `vae/`) are saved as
    `diffusion_pytorch_model.safetensors`, or sharded with a
    `diffusion_pytorch_model.safetensors.index.json`; transformers models
    (`text_encoder/`) as `model.safetensors` or with a
    `model.safetensors.index.json`.

    Only `subfolder` is probed. A diffusers repo keeps no weights at its
    root, so the root is never read: that saves a request per component on
    `hf://` repos, and a root `model.safetensors.index.json` cannot take
    precedence over the weights of the folder.

    Args:
        preset: The diffusers repo, e.g. `"hf://org/model"` or a local path.
        subfolder: The component folder, e.g. `"transformer"`.
    """

    def __init__(self, preset, subfolder):
        # Fail before `check_file_exists`, which downloads `hf://` files.
        if safetensor_utils.safetensors is None:
            raise ImportError(
                "Loading a diffusers pipeline requires the safetensors "
                "package. Please install with `pip install safetensors`."
            )
        for name in ("diffusion_pytorch_model", "model"):
            config_file = f"{subfolder}/{name}.safetensors.index.json"
            if check_file_exists(preset, config_file):
                super().__init__(preset, config_file=config_file)
                # The index names its shards relative to its own folder.
                weight_map = self.safetensor_config["weight_map"]
                self.safetensor_config["weight_map"] = {
                    key: f"{subfolder}/{shard}"
                    for key, shard in weight_map.items()
                }
                return
            fname = f"{subfolder}/{name}.safetensors"
            if check_file_exists(preset, fname):
                # A single file: there is no index to look for, and the one
                # at the root of `preset` must not be used.
                super().__init__(preset, fname=fname, config_file=None)
                return
        raise FileNotFoundError(
            f"`{subfolder}/` in preset `{preset}` has no safetensors weights."
        )


class DiffusersPresetLoader(PresetLoader):
    """Loads KerasHub models from diffusers pipeline repos.

    A diffusers repo has no root `config.json`. Its `model_index.json` lists
    the components of the pipeline as `"name": [library, class name]`, and
    each component has its own folder (`transformer/`, `vae/`,
    `text_encoder/`, `tokenizer/`, ...) with its config and weights.

    The backbone is the `transformer` component, and the `_class_name` of
    its config selects a converter module. As in `TransformersPresetLoader`,
    everything model-specific is delegated to that converter:

    - `backbone_cls`, `convert_backbone_config(transformer_config)` and
      `convert_weights(backbone, loader)` load the backbone.
    - `load_components(loader, load_weights, **kwargs)`, if defined, returns
      the backbone kwargs that do not come from the transformer, such as the
      other pipeline components the backbone holds. It receives this loader
      to build them with `load_component_config()` and
      `load_component_weights()`, and the `from_preset()` kwargs, which take
      precedence over what it returns.
    - `convert_tokenizer(cls, preset, **kwargs)`, if defined, loads the
      tokenizer, from which the preprocessor is built.
    - `convert_preprocessor(cls, loader, **kwargs)`, if defined, loads the
      preprocessor instead, for pipelines with several tokenizers (e.g. the
      CLIP and T5 tokenizers of FLUX.1). `tokenizer_components`, if
      defined, lists the components the preprocessor needs (`("tokenizer",)`
      by default).

    Without `convert_tokenizer` and `convert_preprocessor`, only the backbone
    can be loaded.
    """

    def __init__(self, preset, config):
        super().__init__(preset, config)
        self.pipeline_class = config.get("_class_name")
        # `model_index.json` lists the components, so pipelines without a
        # transformer (e.g. the UNet-based Stable Diffusion ones) are
        # rejected without probing their folders.
        if self._component_class("transformer") is None:
            components = sorted(
                name for name in config if self._component_class(name)
            )
            raise ValueError(
                "KerasHub has no converter for the diffusers pipeline "
                f"`{self.pipeline_class}` in preset `{preset}`. Only "
                "pipelines with a `transformer` component, such as FLUX, can "
                f"be loaded. Received components: {components}"
            )
        self.transformer_config = load_json(preset, "transformer/config.json")
        class_name = self.transformer_config.get("_class_name")
        if class_name == "FluxTransformer2DModel":
            self.converter = convert_flux
        elif class_name == "Flux2Transformer2DModel":
            self.converter = convert_flux2
        else:
            raise ValueError(
                "KerasHub has no converter for diffusers transformers of "
                f"class `'{class_name}'`."
            )

    def _component_class(self, name):
        """The class `model_index.json` lists for component `name`, or `None`.

        A pipeline without the component omits it or, for an optional
        component, lists it as `null` or `[null, null]`.
        """
        entry = self.config.get(name)
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            return entry[1]
        return None

    def has_component(self, name):
        """Whether `model_index.json` lists the component `name`."""
        return self._component_class(name) is not None

    def component_class(self, name):
        """The class `model_index.json` lists for `name`, or `None`."""
        return self._component_class(name)

    def _check_component(self, name, expected_class):
        class_name = self._component_class(name)
        if class_name is None:
            raise ValueError(
                f"KerasHub needs a `{expected_class}` as the `{name}` of the "
                f"diffusers pipeline `{self.pipeline_class}`, but its "
                f"`model_index.json` has no `{name}` component. Received: "
                f"{name}={self.config.get(name)!r}"
            )
        if class_name != expected_class:
            raise ValueError(
                f"KerasHub can only load a `{expected_class}` as the `{name}` "
                f"of a diffusers pipeline. Received: `{class_name}`"
            )

    def _check_converter_has(self, hook, cls):
        hooks = (hook,) if isinstance(hook, str) else hook
        if not any(hasattr(self.converter, name) for name in hooks):
            raise ValueError(
                "KerasHub can only load the backbone "
                f"(`{self.converter.backbone_cls.__name__}`) of the diffusers "
                f"pipeline `{self.pipeline_class}`; loading a `{cls.__name__}` "
                "from it is not supported yet."
            )

    def load_component_config(
        self, name, expected_class, config_file="config.json"
    ):
        """Load the config of a pipeline component.

        Args:
            name: The key of the component in `model_index.json`, which is
                also the name of its folder, e.g. `"vae"`.
            expected_class: The class `model_index.json` must list for the
                component, e.g. `"AutoencoderKLFlux2"`.
            config_file: The name of the config file in the folder, e.g.
                `"scheduler_config.json"` for a scheduler. Defaults to
                `"config.json"`.
        """
        self._check_component(name, expected_class)
        return load_json(self.preset, f"{name}/{config_file}")

    def load_component_weights(self, name, model, convert_weights):
        """Load the weights of a pipeline component into a Keras model.

        Args:
            name: The folder of the component, e.g. `"vae"`.
            model: The Keras model built for the component.
            convert_weights: Called as `convert_weights(model, loader)`, with
                a `DiffusersSafetensorLoader` over the folder.
        """
        with DiffusersSafetensorLoader(self.preset, name) as loader:
            convert_weights(model, loader)

    def check_backbone_class(self):
        return self.converter.backbone_cls

    def load_backbone(self, cls, load_weights, **kwargs):
        keras_config = self.converter.convert_backbone_config(
            self.transformer_config
        )
        if hasattr(self.converter, "load_components"):
            keras_config.update(
                self.converter.load_components(self, load_weights, **kwargs)
            )
        backbone = cls(**{**keras_config, **kwargs})
        if load_weights:
            self.load_component_weights(
                "transformer", backbone, self.converter.convert_weights
            )
        return backbone

    def load_task(self, cls, load_weights, load_task_weights, **kwargs):
        # A task needs at least the tokenizer, so fail before the backbone
        # is loaded (and its weights downloaded) if it cannot be built.
        self._check_converter_has(
            ("convert_tokenizer", "convert_preprocessor"), cls
        )
        if "preprocessor" not in kwargs and cls.preprocessor_cls is not None:
            for name in getattr(
                self.converter, "tokenizer_components", ("tokenizer",)
            ):
                if self.has_component(name):
                    continue
                raise ValueError(
                    f"Loading a `{cls.__name__}` needs the `{name}` of the "
                    f"diffusers pipeline `{self.pipeline_class}`, but its "
                    f"`model_index.json` has no `{name}` component. Pass a "
                    "`preprocessor` to `from_preset()`, or load the backbone "
                    f"only. Received: {name}={self.config.get(name)!r}"
                )
        return super().load_task(cls, load_weights, load_task_weights, **kwargs)

    def load_preprocessor(
        self, cls, config_file=PREPROCESSOR_CONFIG_FILE, **kwargs
    ):
        if hasattr(self.converter, "convert_preprocessor"):
            return self.converter.convert_preprocessor(cls, self, **kwargs)
        return super().load_preprocessor(cls, config_file=config_file, **kwargs)

    def load_tokenizer(self, cls, config_file=None, **kwargs):
        self._check_converter_has("convert_tokenizer", cls)
        return self.converter.convert_tokenizer(cls, self.preset, **kwargs)
