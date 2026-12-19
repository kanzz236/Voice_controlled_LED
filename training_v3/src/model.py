
import tensorflow as tf
from tensorflow.keras import layers, models


def ds_cnn_block(x, filters, block_name):
    """Depthwise Separable CNN block."""
    x = layers.DepthwiseConv2D(
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        name=f"{block_name}_depthwise",
    )(x)

    x = layers.BatchNormalization(
        name=f"{block_name}_dw_bn"
    )(x)
    x = layers.ReLU(
        name=f"{block_name}_dw_relu"
    )(x)

    x = layers.Conv2D(
        filters=filters,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        name=f"{block_name}_pointwise",
    )(x)

    x = layers.BatchNormalization(
        name=f"{block_name}_pw_bn"
    )(x)
    x = layers.ReLU(
        name=f"{block_name}_pw_relu"
    )(x)

    return x


def build_model(input_shape=(63, 13, 1), num_classes=4):
    inputs = layers.Input(shape=input_shape, name="mfcc_input")

    # Convolution ban dau
    x = layers.Conv2D(
        filters=16,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inputs)

    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    # DS-CNN nho, phu hop de thu nghiem tren MCU
    x = ds_cnn_block(x, filters=16, block_name="ds_block1")
    x = ds_cnn_block(x, filters=24, block_name="ds_block2")

    # Giam so chieu, han che so tham so
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    # Regularization nhe cho dataset nho
    x = layers.Dropout(0.2, name="dropout")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="class_output",
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="TinyML_DS_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()

    print("\nSo tham so:", model.count_params())
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
