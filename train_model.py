# train_model.py
import os, random, json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# -------- CONFIG --------
DATASET_DIR = r"D:\downloads\hackathon project\waste project\dataset"
MODEL_OUT = r"D:\downloads\hackathon project\waste project\waste_model.h5"
CLASS_JSON = r"D:\downloads\hackathon project\waste project\class_indices.json"
IMG_SIZE = (224, 224)
BATCH = 32
VAL_SPLIT = 0.18
SEED = 123
EPOCHS = 12

# -------- gather image paths and labels (robust to nested folders) --------
print("Scanning dataset...")
img_paths = []
labels = []
for root, dirs, files in os.walk(DATASET_DIR):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            full = os.path.join(root, f)
            # determine label: prefer parent folder that is not 'real_world' / 'default'
            parent = os.path.basename(os.path.dirname(full))
            if parent.lower() in ("real_world", "default", "aug", "images"):
                parent = os.path.basename(os.path.dirname(os.path.dirname(full)))
            label = parent
            img_paths.append(full)
            labels.append(label)

if len(img_paths) == 0:
    raise SystemExit("No images found under dataset dir. Check path.")

# encode labels
unique_labels = sorted(list(set(labels)))
label_to_idx = {l: i for i, l in enumerate(unique_labels)}
y = [label_to_idx[l] for l in labels]

# shuffle & split
data = list(zip(img_paths, y))
random.seed(SEED); random.shuffle(data)
img_paths, y = zip(*data)
total = len(img_paths)
val_count = int(total * VAL_SPLIT)
train_paths = img_paths[val_count:]
train_labels = y[val_count:]
val_paths = img_paths[:val_count]
val_labels = y[:val_count]

print(f"Found {total} images, {len(train_paths)} train, {len(val_paths)} val, classes={len(unique_labels)}")

# save class mapping (index -> label)
idx_to_label = {i: label for label, i in label_to_idx.items()}
with open(CLASS_JSON, "w") as f:
    json.dump(idx_to_label, f)
print("Saved class mapping to", CLASS_JSON)

# -------- tf.data pipeline functions --------
AUTOTUNE = tf.data.AUTOTUNE

def decode_and_preprocess(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    img = preprocess_input(img)  # MobileNetV2 preprocess (scales properly)
    return img, tf.one_hot(label, len(unique_labels))

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    return img, label

train_ds = tf.data.Dataset.from_tensor_slices((list(train_paths), list(train_labels)))
train_ds = train_ds.map(decode_and_preprocess, num_parallel_calls=AUTOTUNE)
train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)
train_ds = train_ds.shuffle(2048).batch(BATCH).prefetch(AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((list(val_paths), list(val_labels)))
val_ds = val_ds.map(decode_and_preprocess, num_parallel_calls=AUTOTUNE)
val_ds = val_ds.batch(BATCH).prefetch(AUTOTUNE)

# -------- build model (MobileNetV2) --------
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base.trainable = False
model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.25),
    layers.Dense(len(unique_labels), activation="softmax")
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# callbacks
ckpt = ModelCheckpoint(MODEL_OUT, monitor="val_loss", save_best_only=True, verbose=1)
es = EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1)

# -------- train --------
print("Starting training...")
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[ckpt, es])

# Save final model (ModelCheckpoint already saved best)
model.save(MODEL_OUT)
print("Saved model to", MODEL_OUT)
