# ================================================
# Brain Tumor Detection - train.py
# VGG16 Transfer Learning - Target Accuracy: 90%+
# ================================================
import os
import numpy as np
import cv2
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Dense, Dropout,
                                     GlobalAveragePooling2D, BatchNormalization)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --------------------------------
# Settings
# --------------------------------
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 30
CLASSES    = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
TRAIN_DIR  = "dataset/Training"
TEST_DIR   = "dataset/Testing"

# --------------------------------
# Load Images
# --------------------------------
def load_images(data_dir):
    X, y = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(data_dir, cls)
        if not os.path.exists(folder):
            print(f"  ❌ Not found: {folder}")
            continue
        files = os.listdir(folder)
        print(f"  📁 {cls}: {len(files)} images")
        for fname in files:
            path = os.path.join(folder, fname)
            img  = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img / 255.0
            X.append(img)
            y.append(idx)
    return np.array(X, dtype=np.float32), np.array(y)

# --------------------------------
# Build VGG16 Model
# --------------------------------
def build_model():
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Freeze first 15 layers
    for layer in base_model.layers[:15]:
        layer.trainable = False
    for layer in base_model.layers[15:]:
        layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(4, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"\n✅ Model built with VGG16 Transfer Learning")
    print(f"   Total params: {model.count_params():,}")
    return model

# --------------------------------
# Train
# --------------------------------
def train():
    print("\n📂 Loading Training data...")
    X_train, y_train = load_images(TRAIN_DIR)

    print("\n📂 Loading Testing data...")
    X_test, y_test = load_images(TEST_DIR)

    if len(X_train) == 0:
        print("\n❌ No data found!")
        return

    print(f"\n✅ Train: {len(X_train)} images")
    print(f"✅ Test : {len(X_test)} images")

    y_train_cat = to_categorical(y_train, num_classes=4)
    y_test_cat  = to_categorical(y_test,  num_classes=4)

    # Data Augmentation — brightness_range हटवलं (Pillow issue)
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        shear_range=0.1
    )
    datagen.fit(X_train)

    print("\n🔨 Building VGG16 Transfer Learning model...")
    model = build_model()

    os.makedirs("model", exist_ok=True)

    checkpoint = ModelCheckpoint(
        "model/best_brain_tumor_model.h5",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )

    print("\n🚀 Training started (30-60 minutes)...")
    model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_test, y_test_cat),
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )

    model.save("model/brain_tumor_model.h5")
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\n✅ Training Complete!")
    print(f"📈 Test Accuracy : {acc*100:.2f}%")
    print(f"💾 Saved: model/best_brain_tumor_model.h5")

if __name__ == "__main__":
    train()