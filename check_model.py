# check_model.py
import tensorflow as tf, json
model = tf.keras.models.load_model("waste_model.h5")
with open("class_indices.json") as f:
    idx_to_label = json.load(f)
print("Model input shape:", model.input_shape)
print("Classes:", idx_to_label)