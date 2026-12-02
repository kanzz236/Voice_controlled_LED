import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

L2 = regularizers.l2(1e-4)


def ds_cnn_block(x, filters, block_name, strides=(1, 1)):
    """Depthwise Separable CNN block.

    strides duoc dat o lop depthwise de giam kich thuoc (thoi gian, MFCC)
    va mo rong tam nhin (receptive field) ma gan nhu khong ton them tham so.
    ReLU6 (max_value=6) than thien hon voi luong tu hoa int8 tren MCU.
    """
    x = layers.DepthwiseConv2D(
        kernel_size=(3, 3),
        strides=strides,
        padding="same",
        use_bias=False,
        depthwise_regularizer=L2,
        name=f"{block_name}_depthwise",
    )(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{block_name}_dw_bn")(x)
    x = layers.ReLU(max_value=6.0, name=f"{block_name}_dw_relu")(x)

    x = layers.Conv2D(
        filters=filters,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=L2,
        name=f"{block_name}_pointwise",
    )(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{block_name}_pw_bn")(x)
    x = layers.ReLU(max_value=6.0, name=f"{block_name}_pw_relu")(x)

    return x


def build_model(input_shape=(63, 13, 1), num_classes=4):
    inputs = layers.Input(shape=input_shape, name="mfcc_input")

    # Stem: stride 2 theo ca thoi gian va MFCC -> (32, 7, 24)
    x = layers.Conv2D(
        filters=24,
        kernel_size=(3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        kernel_regularizer=L2,
        name="stem_conv",
    )(inputs)
    x = layers.BatchNormalization(momentum=0.9, name="stem_bn")(x)
    x = layers.ReLU(max_value=6.0, name="stem_relu")(x)

    # 4 block DS-CNN, tam nhin thoi gian ~35 frame (~0.55 s)
    x = ds_cnn_block(x, 32, "ds_block1", strides=(1, 1))  # (32, 7, 32)
    x = ds_cnn_block(x, 48, "ds_block2", strides=(2, 2))  # (16, 4, 48)
    x = ds_cnn_block(x, 64, "ds_block3", strides=(2, 1))  # (8, 4, 64)
    x = ds_cnn_block(x, 64, "ds_block4", strides=(1, 1))  # (8, 4, 64)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="dropout")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=L2,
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
