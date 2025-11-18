
from ._registry import register_model

from hq_cls.models.cnn_transformer import CNNTransformerClassifier

@register_model
def cnn_transformer(pretrained=False, **kwargs):
    model = CNNTransformerClassifier(
        kwargs.get('num_classes', 1000),
        kwargs.get('img_size', 512),
    )
    return model
