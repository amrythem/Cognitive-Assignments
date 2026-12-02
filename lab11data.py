"""
Train a CNN for facial expression recognition on FER-2013 (48x48 grayscale).
Run from the same folder. Expected folder layout:
    data/fer2013/train/<emotion>/*.jpg
    data/fer2013/test/<emotion>/*.jpg
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA = "data/fer2013"
OUT = "."
os.makedirs(OUT, exist_ok=True)
IMG, BATCH, EPOCHS = 48, 64, 40

train_gen = ImageDataGenerator(rescale=1 / 255., rotation_range=15, width_shift_range=0.1,
                               height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True,
                               validation_split=0.1)
test_gen = ImageDataGenerator(rescale=1 / 255.)

kw = dict(target_size=(IMG, IMG), color_mode="grayscale", batch_size=BATCH, class_mode="categorical")
train = train_gen.flow_from_directory(f"{DATA}/train", subset="training", **kw)
val = train_gen.flow_from_directory(f"{DATA}/train", subset="validation", **kw)
test = test_gen.flow_from_directory(f"{DATA}/test", shuffle=False, **kw)

class_names = [k for k, _ in sorted(train.class_indices.items(), key=lambda kv: kv[1])]
with open(f"{OUT}/class_names.json", "w") as f:
    json.dump(class_names, f)
print("Classes:", class_names)


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(0.25)(x)


inp = layers.Input((IMG, IMG, 1))
x = conv_block(inp, 32)
x = conv_block(x, 64)
x = conv_block(x, 128)
x = layers.Flatten()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.5)(x)
out = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

cbs = [
    tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    tf.keras.callbacks.ModelCheckpoint(f"{OUT}/emotion_model.keras", save_best_only=True),
]
hist = model.fit(train, validation_data=val, epochs=EPOCHS, callbacks=cbs)

# ---- training curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist.history["accuracy"], label="train"); ax[0].plot(hist.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy"); ax[0].legend()
ax[1].plot(hist.history["loss"], label="train"); ax[1].plot(hist.history["val_loss"], label="val")
ax[1].set_title("Loss"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/training_curves.png", dpi=150); plt.close()

# ---- test evaluation
loss, acc = model.evaluate(test)
print(f"Test accuracy: {acc:.4f}")
pred = np.argmax(model.predict(test), axis=1)
print(classification_report(test.classes, pred, target_names=class_names))
cm = confusion_matrix(test.classes, pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150)
