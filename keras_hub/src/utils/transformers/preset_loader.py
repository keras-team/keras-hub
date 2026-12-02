"""Convert huggingface models to KerasHub."""

import inspect

from keras_hub.src.models.image_classifier import ImageClassifier
from keras_hub.src.models.masked_lm import MaskedLM
from keras_hub.src.models.token_classifier import TokenClassifier
from keras_hub.src.utils.preset_utils import PresetLoader
from keras_hub.src.utils.transformers import convert_albert
from keras_hub.src.utils.transformers import convert_bart
from keras_hub.src.utils.transformers import convert_bert
from keras_hub.src.utils.transformers import convert_blip2
from keras_hub.src.utils.transformers import convert_deit
from keras_hub.src.utils.transformers import convert_diffusion_gemma
from keras_hub.src.utils.transformers import convert_dinov2
from keras_hub.src.utils.transformers import convert_dinov3
from keras_hub.src.utils.transformers import convert_distilbert
from keras_hub.src.utils.transformers import convert_embedding_gemma2
from keras_hub.src.utils.transformers import convert_esm
from keras_hub.src.utils.transformers import convert_gemma
from keras_hub.src.utils.transformers import convert_gemma3
from keras_hub.src.utils.transformers import convert_gemma3n
from keras_hub.src.utils.transformers import convert_gemma4
from keras_hub.src.utils.transformers import convert_gemma4_assistant
from keras_hub.src.utils.transformers import convert_gemma4_unified
from keras_hub.src.utils.transformers import convert_gpt2
from keras_hub.src.utils.transformers import convert_gpt_neo_x
from keras_hub.src.utils.transformers import convert_gpt_oss
from keras_hub.src.utils.transformers import convert_llama3
from keras_hub.src.utils.transformers import convert_metaclip_2
from keras_hub.src.utils.transformers import convert_mistral
from keras_hub.src.utils.transformers import convert_mistral3
from keras_hub.src.utils.transformers import convert_mixtral
from keras_hub.src.utils.transformers import convert_mobile_bert
from keras_hub.src.utils.transformers import convert_modern_bert
from keras_hub.src.utils.transformers import convert_mpnet
from keras_hub.src.utils.transformers import convert_muse_glimmer
from keras_hub.src.utils.transformers import convert_muse_glimmer_assistant
from keras_hub.src.utils.transformers import convert_openai_privacy_filter
from keras_hub.src.utils.transformers import convert_pali_gemma
from keras_hub.src.utils.transformers import convert_qwen
from keras_hub.src.utils.transformers import convert_qwen2_5_vl
from keras_hub.src.utils.transformers import convert_qwen2_vl
from keras_hub.src.utils.transformers import convert_qwen3
from keras_hub.src.utils.transformers import convert_qwen3_5
from keras_hub.src.utils.transformers import convert_qwen3_5_moe
from keras_hub.src.utils.transformers import convert_qwen3_asr
from keras_hub.src.utils.transformers import convert_qwen3_moe
from keras_hub.src.utils.transformers import convert_qwen3_vl
from keras_hub.src.utils.transformers import convert_qwen_moe
from keras_hub.src.utils.transformers import convert_roberta
from keras_hub.src.utils.transformers import convert_sam3
from keras_hub.src.utils.transformers import convert_smollm3
from keras_hub.src.utils.transformers import convert_smolvlm2
from keras_hub.src.utils.transformers import convert_swin_transformer
from keras_hub.src.utils.transformers import convert_t5gemma
from keras_hub.src.utils.transformers import convert_t5gemma2
from keras_hub.src.utils.transformers import convert_vit
from keras_hub.src.utils.transformers import convert_xlm_roberta
from keras_hub.src.utils.transformers.safetensor_utils import SafetensorLoader


class TransformersPresetLoader(PresetLoader):
    def __init__(self, preset, config):
        super().__init__(preset, config)
        model_type = self.config["model_type"]
        if model_type == "albert":
            self.converter = convert_albert
        elif model_type == "bart":
            self.converter = convert_bart
        elif model_type == "bert":
            self.converter = convert_bert
        elif model_type == "blip-2":
            self.converter = convert_blip2
        elif model_type == "deit":
            self.converter = convert_deit
        elif model_type == "distilbert":
            self.converter = convert_distilbert
        elif model_type == "modernbert":
            self.converter = convert_modern_bert
        elif model_type == "mpnet":
            self.converter = convert_mpnet
        elif model_type in ("dinov2", "dinov2_with_registers"):
            self.converter = convert_dinov2
        elif model_type == "dinov3_vit":
            self.converter = convert_dinov3
        elif model_type == "esm":
            self.converter = convert_esm
        elif model_type == "diffusion_gemma":
            self.converter = convert_diffusion_gemma
        elif model_type in ("gemma", "gemma2"):
            self.converter = convert_gemma
        elif model_type in ("gemma3", "gemma3_text"):
            self.converter = convert_gemma3
        elif model_type == "gemma3n":
            self.converter = convert_gemma3n
        elif model_type in ("gemma4", "gemma4_text"):
            self.converter = convert_gemma4
        elif model_type == "embedding_gemma2":
            self.converter = convert_embedding_gemma2
        elif model_type in ("gemma4_assistant", "gemma4_unified_assistant"):
            self.converter = convert_gemma4_assistant
        elif model_type.startswith("gemma4_unified"):
            self.converter = convert_gemma4_unified
        elif model_type == "gpt2":
            self.converter = convert_gpt2
        elif model_type == "gpt_oss":
            self.converter = convert_gpt_oss
        elif model_type == "gpt_neox":
            self.converter = convert_gpt_neo_x
        elif model_type == "openai_privacy_filter":
            self.converter = convert_openai_privacy_filter
        elif model_type == "llama":
            # TODO: handle other llama versions.
            self.converter = convert_llama3
        elif model_type == "metaclip_2":
            self.converter = convert_metaclip_2
        elif model_type == "mistral":
            self.converter = convert_mistral
        elif model_type == "mistral3":
            self.converter = convert_mistral3
        elif model_type == "muse_glimmer":
            self.converter = convert_muse_glimmer
        elif model_type == "muse_glimmer_assistant":
            self.converter = convert_muse_glimmer_assistant
        elif model_type == "paligemma":
            self.converter = convert_pali_gemma
        elif model_type == "vit":
            self.converter = convert_vit
        elif model_type == "qwen2":
            self.converter = convert_qwen
        elif model_type == "qwen2_vl":
            self.converter = convert_qwen2_vl
        elif model_type == "qwen2_5_vl":
            self.converter = convert_qwen2_5_vl
        elif model_type == "mixtral":
            self.converter = convert_mixtral
        elif model_type == "mobilebert":
            self.converter = convert_mobile_bert
        elif model_type == "qwen2_moe":
            self.converter = convert_qwen_moe
        elif model_type == "qwen3_moe":
            self.converter = convert_qwen3_moe
        elif model_type == "qwen3":
            self.converter = convert_qwen3
        elif model_type == "qwen3_asr":
            self.converter = convert_qwen3_asr
        elif model_type == "qwen3_5_moe":
            self.converter = convert_qwen3_5_moe
        elif model_type == "qwen3_5":
            self.converter = convert_qwen3_5
        elif model_type == "qwen3_vl":
            self.converter = convert_qwen3_vl
        elif model_type == "roberta":
            self.converter = convert_roberta
        elif model_type == "sam3_video":
            self.converter = convert_sam3
        elif model_type == "xlm-roberta":
            self.converter = convert_xlm_roberta
        elif model_type == "smollm3":
            self.converter = convert_smollm3
        elif model_type == "smolvlm":
            self.converter = convert_smolvlm2
        elif model_type == "swin":
            self.converter = convert_swin_transformer
        elif model_type == "t5gemma":
            self.converter = convert_t5gemma
        elif model_type == "t5gemma2":
            self.converter = convert_t5gemma2
        else:
            raise ValueError(
                "KerasHub has no converter for huggingface/transformers models "
                f"with model type `'{model_type}'`."
            )

    def check_backbone_class(self):
        if hasattr(self.converter, "check_backbone_class"):
            return self.converter.check_backbone_class(self.config)
        return self.converter.backbone_cls

    def load_backbone(self, cls, load_weights, **kwargs):
        convert_backbone_config_param_len = len(
            inspect.signature(self.converter.convert_backbone_config).parameters
        )
        if convert_backbone_config_param_len != 1:
            backbone_kwargs, kwargs = self.get_backbone_kwargs(**kwargs)
            keras_config = self.converter.convert_backbone_config(
                self.config, cls, **backbone_kwargs
            )
        else:
            keras_config = self.converter.convert_backbone_config(self.config)
        backbone = cls(**{**keras_config, **kwargs})
        if load_weights:
            with SafetensorLoader(self.preset) as loader:
                self.converter.convert_weights(backbone, loader, self.config)
        return backbone

    def _call_config_hook(self, hook, cls):
        """Call a converter config hook, forwarding `cls` when accepted.

        Passes `cls` positionally when `hook` accepts 3+ positional arguments
        or `*args`, by keyword when `cls` is keyword-only, and omits `cls`
        otherwise.
        """
        sig = inspect.signature(hook)
        params = sig.parameters.values()
        pos_count = sum(
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            for p in params
        )
        if pos_count >= 3:
            return hook(self.preset, self.config, cls)
        if (
            "cls" in sig.parameters
            and sig.parameters["cls"].kind == inspect.Parameter.KEYWORD_ONLY
        ):
            return hook(self.preset, self.config, cls=cls)
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            return hook(self.preset, self.config, cls)
        return hook(self.preset, self.config)

    def load_task(self, cls, load_weights, load_task_weights, **kwargs):
        architectures = self.config.get("architectures")
        architecture = architectures[0] if architectures else None
        is_classifier = issubclass(cls, ImageClassifier)
        is_assistant = architecture in (
            "Gemma4AssistantForCausalLM",
            "Gemma4UnifiedAssistantForCausalLM",
        )
        # `convert_head` is only defined for task-specific heads (e.g.
        # ModernBERT's MaskedLM prediction head). Gate on the task class
        # itself, not just on whether the converter happens to define
        # `convert_head` , otherwise any task sharing this converter
        #  would incorrectly fall through
        # into a `convert_head` written for a different task class.
        has_matching_convert_head = hasattr(
            self.converter, "convert_head"
        ) and issubclass(cls, (MaskedLM, TokenClassifier))

        if hasattr(self.converter, "convert_task_config"):
            task_config = self.converter.convert_task_config(self.config)
            kwargs = {**task_config, **kwargs}

        if hasattr(self.converter, "load_task_config"):
            extra = self._call_config_hook(self.converter.load_task_config, cls)
            if extra:
                kwargs = {**extra, **kwargs}

        if not load_task_weights or (
            not is_classifier
            and not is_assistant
            and architecture != "ViTModel"
            and not has_matching_convert_head
        ):
            return super().load_task(
                cls, load_weights, load_task_weights, **kwargs
            )
        # Support loading the classification head for classifier models.
        if "ForImageClassification" in (architecture or ""):
            kwargs["num_classes"] = len(self.config["id2label"])
        task = super().load_task(cls, load_weights, load_task_weights, **kwargs)
        if load_weights and load_task_weights:
            with SafetensorLoader(self.preset, prefix="") as loader:
                self.converter.convert_head(task, loader, self.config)
        return task

    def load_tokenizer(self, cls, config_name="tokenizer.json", **kwargs):
        return self.converter.convert_tokenizer(cls, self.preset, **kwargs)

    def load_image_converter(self, cls, **kwargs):
        if hasattr(self.converter, "load_image_converter_config"):
            config = self.converter.load_image_converter_config(
                self.preset, self.config
            )
            if config is not None:
                # For unified models, use the unified image converter.
                model_type = self.config.get("model_type", "")
                if model_type.startswith("gemma4_unified"):
                    from keras_hub.src.models.gemma4_unified.gemma4_unified_image_converter import (  # noqa: E501
                        Gemma4UnifiedImageConverter,
                    )

                    # Override the caller's cls: unified models use a
                    # different converter that merges teacher patches,
                    # which the standard Gemma4ImageConverter does not do.
                    cls = Gemma4UnifiedImageConverter
                return cls(**{**config, **kwargs})
        # TODO: set image size for pali gemma checkpoints.
        return None

    def load_audio_converter(self, cls, **kwargs):
        if hasattr(self.converter, "load_audio_converter_config"):
            config = self.converter.load_audio_converter_config(
                self.preset, self.config
            )
            if config is not None:
                model_type = self.config.get("model_type", "")
                if model_type.startswith("gemma4_unified"):
                    from keras_hub.src.models.gemma4_unified.gemma4_unified_audio_converter import (  # noqa: E501
                        Gemma4UnifiedAudioConverter,
                    )

                    cls = Gemma4UnifiedAudioConverter
                return cls(**{**config, **kwargs})
        return None

    def load_video_converter(self, cls, **kwargs):
        if hasattr(self.converter, "load_video_converter_config"):
            config = self.converter.load_video_converter_config(
                self.preset, self.config
            )
            if config is not None:
                model_type = self.config.get("model_type", "")
                if model_type.startswith("gemma4_unified"):
                    from keras_hub.src.models.gemma4_unified import (
                        gemma4_unified_video_converter as v_conv,
                    )

                    cls = v_conv.Gemma4UnifiedVideoConverter

                return cls(**{**config, **kwargs})
        return None

    def load_preprocessor(self, cls, config_file=None, **kwargs):
        if hasattr(self.converter, "load_preprocessor_config"):
            extra = self._call_config_hook(
                self.converter.load_preprocessor_config, cls
            )
            if extra:
                kwargs = {**extra, **kwargs}
        if config_file is not None:
            return super().load_preprocessor(cls, config_file, **kwargs)
        return super().load_preprocessor(cls, **kwargs)
