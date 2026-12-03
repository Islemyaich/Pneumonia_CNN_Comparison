"""Model registry for the available pneumonia classifiers."""
from .deep_cnn import build_deep_cnn
from .efficientnet_fe import build_efficientnet_fe
from .efficientnet_ft import build_efficientnet_ft
from .simple_cnn import build_simple_cnn

BUILDERS = {
    "simple_cnn": build_simple_cnn,
    "deep_cnn": build_deep_cnn,
    "efficientnet_fe": build_efficientnet_fe,
    "efficientnet_ft": build_efficientnet_ft,
}
MODEL_TYPES = {
    "simple_cnn": "scratch",
    "deep_cnn": "scratch",
    "efficientnet_fe": "efficientnet",
    "efficientnet_ft": "efficientnet",
}
DISPLAY_NAMES = {
    "simple_cnn": "Simple CNN",
    "deep_cnn": "Deep CNN",
    "efficientnet_fe": "EfficientNetB0 Feature Extraction",
    "efficientnet_ft": "EfficientNetB0 Fine-Tuning",
}
