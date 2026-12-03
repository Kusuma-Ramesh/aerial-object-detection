"""Model zoo: a Custom CNN built from scratch + three ImageNet transfer-learning backbones.

Every model takes a float image in [0, 1] (224x224x3) and outputs  P(drone)  via a sigmoid.
Backbone-specific pre-processing (ResNet caffe-style, MobileNet [-1,1], EfficientNet 0-255) is
embedded in the model so training and inference share exactly the same pipeline.
"""
from __future__ import annotations

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src import config

L2 = regularizers.l2(1e-4)


@keras.utils.register_keras_serializable(package="aerial")
class ResNetPreprocess(layers.Layer):
    """[0,1] RGB  ->  BGR, ImageNet-mean-subtracted (what ResNet50's ImageNet weights expect)."""

    def call(self, inputs):
        x = keras.ops.flip(inputs * 255.0, axis=-1)
        return x - np.array([103.939, 116.779, 123.68], dtype="float32")


# ---------------------------------------------------------------------- custom CNN
def _conv_block(x, filters: int, drop: float):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_regularizer=L2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    return layers.Dropout(drop)(x)


def build_custom_cnn(input_shape=config.INPUT_SHAPE) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for filters, drop in ((32, 0.10), (64, 0.15), (128, 0.20), (256, 0.25)):
        x = _conv_block(x, filters, drop)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_drone")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


# --------------------------------------------------------------- transfer learning
def build_transfer_model(name: str, input_shape=config.INPUT_SHAPE, dropout: float = 0.3) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image")
    if name == "resnet50":
        x = ResNetPreprocess(name="resnet_preprocess")(inputs)
        base = keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=input_shape)
    elif name == "mobilenetv2":
        x = layers.Rescaling(2.0, offset=-1.0, name="mobilenet_preprocess")(inputs)
        base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=input_shape)
    elif name == "efficientnetb0":
        x = layers.Rescaling(255.0, name="efficientnet_preprocess")(inputs)
        base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=input_shape)
    else:
        raise ValueError(f"Unknown backbone '{name}'. Choose from {config.MODEL_NAMES}")

    base.trainable = False                       # phase 1: train only the new head
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=L2)(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_drone")(x)
    return keras.Model(inputs, outputs, name=name)


def get_backbone(model: keras.Model) -> keras.Model:
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("This model has no nested backbone (it is not a transfer-learning model).")


def unfreeze_backbone(model: keras.Model, n_layers: int = 30) -> None:
    """Phase 2 (fine-tuning): unfreeze the last `n_layers` of the backbone, keep BatchNorm frozen."""
    base = get_backbone(model)
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)


def build_model(name: str, input_shape=config.INPUT_SHAPE) -> keras.Model:
    return build_custom_cnn(input_shape) if name == "custom_cnn" else build_transfer_model(name, input_shape)


def compile_model(model: keras.Model, lr: float = 1e-3) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall"),
                 keras.metrics.AUC(name="auc")],
    )
    return model
