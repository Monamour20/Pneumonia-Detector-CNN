# ...existing code...
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models, callbacks
import os
import numpy as np
import json
from collections import Counter

# Define paths and parameters
ROOT = "data/chest_xray"
IMG_SIZE = (180, 180)
BATCH = 32
EPOCHS = 20

print("Loading data...")
train_ds = image_dataset_from_directory(
    os.path.join(ROOT, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="binary",
    shuffle=True
)
val_ds = image_dataset_from_directory(
    os.path.join(ROOT, "val"),
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="binary",
    shuffle=False
)

# Print and save class mapping to avoid label confusion in the app
print("class_names:", train_ds.class_names)
with open("label_map.json", "w") as f:
    json.dump(train_ds.class_names, f)

# ...existing code...
# Compute class distribution and class weights to handle imbalance
y_counts = Counter()
for batch_images, batch_labels in train_ds:
    # batch_labels can have shape (batch, 1) -> flatten to 1D ints
    y = batch_labels.numpy().astype(int).ravel()
    y_counts.update(y.tolist())
print("train class distribution:", dict(y_counts))
# ...existing code...

total = sum(y_counts.values())
class_weight = {}
for k, v in y_counts.items():
    # inverse frequency
    class_weight[k] = (total) / (len(y_counts) * v)
print("class_weight:", class_weight)

# Data augmentation
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.05),
])

# Build a stronger model (transfer learning - MobileNetV2) or keep CNN if preferred
base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                                         include_top=False, weights='imagenet')
base.trainable = False

inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)
model = models.Model(inputs, outputs)

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

model.summary()

# Callbacks
ckpt = callbacks.ModelCheckpoint("pneumonia_cnn.h5", save_best_only=True, monitor="val_loss")
es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

# Train model with class weights
print("Training model...")
history = model.fit(train_ds,
                    validation_data=val_ds,
                    epochs=EPOCHS,
                    callbacks=[ckpt, es],
                    class_weight=class_weight)

# Evaluate and show confusion info on validation set
print("Evaluating on validation set...")
val_loss, val_acc, val_auc = model.evaluate(val_ds)
print(f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_auc={val_auc:.4f}")

# Save final model (checkpoint already saved best)
model.save("pneumonia_cnn.h5")
print("✅ Model trained and saved as pneumonia_cnn.h5")
# ...existing code...