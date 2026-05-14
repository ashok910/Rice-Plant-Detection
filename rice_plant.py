import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNet, EfficientNetB0
from tensorflow.keras.applications.mobilenet import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# ======================
# GPU CONFIG
# ======================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU detected and configured")
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ GPU not detected, running on CPU")

# ======================
# PATHS
# ======================
dataset_path = "/mnt/d/apps_Ap/rice_plant/rice_leaf_dt"
output_dir = "results_soft_ensemble"
os.makedirs(output_dir, exist_ok=True)

# ======================
# PARAMETERS
# ======================
img_size = (224, 224)
batch_size = 16
epochs_initial = 10
epochs_finetune = 10

# ======================
# DATA GENERATORS
# preprocessing is done inside each model
# ======================
train_datagen = ImageDataGenerator(
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

class_names = list(train_generator.class_indices.keys())
num_classes = train_generator.num_classes

print("Classes:", class_names)
print("Class Indices:", train_generator.class_indices)

# ======================
# CLASS WEIGHTS
# ======================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# ======================
# CALLBACKS
# ======================
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        verbose=1
    )
]

# ======================
# BUILD MODEL FUNCTION
# ======================
def build_model(base_model_class, preprocess_fn, model_name):
    print(f"\n🚀 Building {model_name}")

    inputs = Input(shape=(224, 224, 3))
    x = Lambda(preprocess_fn, name=f"{model_name}_preprocess")(inputs)

    base_model = base_model_class(
        weights="imagenet",
        include_top=False,
        input_tensor=x
    )

    y = GlobalAveragePooling2D()(base_model.output)
    y = Dense(256, activation="relu")(y)
    y = Dropout(0.5)(y)
    outputs = Dense(num_classes, activation="softmax")(y)

    model = Model(inputs=inputs, outputs=outputs, name=model_name)
    return model, base_model

# ======================
# TRAIN MODEL FUNCTION
# ======================
def train_model(model, base_model, model_name):
    print(f"\n📘 Training {model_name} - Phase 1")

    for layer in base_model.layers:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history1 = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=epochs_initial,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    print(f"\n🔧 Fine-tuning {model_name} - Phase 2")

    for layer in base_model.layers[-20:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=0.00001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history2 = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=epochs_finetune,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    model.save(os.path.join(output_dir, f"{model_name}.h5"))
    return history1, history2

# ======================
# EVALUATE SINGLE MODEL
# ======================
def evaluate_single_model(model, model_name):
    print(f"\n📊 Evaluating {model_name}")

    validation_generator.reset()
    preds = model.predict(validation_generator, verbose=0)

    y_pred = np.argmax(preds, axis=1)
    y_true = validation_generator.classes[:len(y_pred)]

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        os.path.join(output_dir, f"{model_name}_classification_report.csv")
    )

    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_confusion_matrix.png"))
    plt.close()

# ======================
# PLOT TRAINING HISTORY
# ======================
def plot_history(h1, h2, model_name):
    acc = h1.history["accuracy"] + h2.history["accuracy"]
    val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss = h1.history["loss"] + h2.history["loss"]
    val_loss = h1.history["val_loss"] + h2.history["val_loss"]

    plt.figure()
    plt.plot(acc, label="Train Accuracy")
    plt.plot(val_acc, label="Validation Accuracy")
    plt.title(f"{model_name} Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_accuracy.png"))
    plt.close()

    plt.figure()
    plt.plot(loss, label="Train Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.title(f"{model_name} Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_loss.png"))
    plt.close()

# ======================
# SOFT ENSEMBLE EVALUATION
# ======================
def soft_voting_ensemble(models, model_names):
    print("\n📊 Evaluating Soft Voting Ensemble")

    all_preds = []

    for model, name in zip(models, model_names):
        print(f"Getting predictions from {name}...")
        validation_generator.reset()
        preds = model.predict(validation_generator, verbose=0)
        all_preds.append(preds)

    avg_preds = np.mean(all_preds, axis=0)

    y_pred = np.argmax(avg_preds, axis=1)
    y_true = validation_generator.classes[:len(y_pred)]

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        os.path.join(output_dir, "SoftVoting_Ensemble_classification_report.csv")
    )

    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title("Soft Voting Ensemble Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "SoftVoting_Ensemble_confusion_matrix.png"))
    plt.close()

# ======================
# BUILD MODELS
# ======================
mobilenet_model, mobilenet_base = build_model(
    MobileNet,
    mobilenet_preprocess,
    "MobileNet"
)

efficientnet_model, efficientnet_base = build_model(
    EfficientNetB0,
    efficientnet_preprocess,
    "EfficientNetB0"
)

# ======================
# TRAIN MODELS
# ======================
mob_h1, mob_h2 = train_model(
    mobilenet_model,
    mobilenet_base,
    "MobileNet"
)

eff_h1, eff_h2 = train_model(
    efficientnet_model,
    efficientnet_base,
    "EfficientNetB0"
)

# ======================
# EVALUATE SINGLE MODELS
# ======================
evaluate_single_model(mobilenet_model, "MobileNet")
evaluate_single_model(efficientnet_model, "EfficientNetB0")

# ======================
# PLOT SINGLE MODELS
# ======================
plot_history(mob_h1, mob_h2, "MobileNet")
plot_history(eff_h1, eff_h2, "EfficientNetB0")

# ======================
# SOFT VOTING ENSEMBLE
# ======================
soft_voting_ensemble(
    models=[mobilenet_model, efficientnet_model],
    model_names=["MobileNet", "EfficientNetB0"]
)

print("\n✅ Done.")
print(f"📁 Check the folder: {output_dir}")