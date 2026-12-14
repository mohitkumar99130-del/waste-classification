"""Development-only reproducible export; not required by inference.

Use TensorFlow CPU 2.19.1 with the repository's original H5. This exports
the frozen MobileNetV2 backbone plus pooling and never loads training images.
"""
import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, default=Path("waste_model.h5"))
    parser.add_argument("--output", type=Path, default=Path("scene-encoder.tflite"))
    args = parser.parse_args()
    old = tf.keras.models.load_model(args.backbone, compile=False)
    encoder = tf.keras.Sequential((old.layers[0], tf.keras.layers.GlobalAveragePooling2D()))

    @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
    def forward(image):
        return encoder(image, training=False)

    frozen = convert_variables_to_constants_v2(forward.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    args.output.write_bytes(converter.convert())


if __name__ == "__main__":
    main()
