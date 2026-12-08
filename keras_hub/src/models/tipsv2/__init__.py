from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone  # noqa: E501
from keras_hub.src.models.tipsv2.tipsv2_presets import backbone_presets  # noqa: E501
from keras_hub.src.utils.preset_utils import register_presets

register_presets(backbone_presets, TIPSv2Backbone)
