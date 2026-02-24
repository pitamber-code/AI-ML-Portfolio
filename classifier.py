"""
Image Classifier using TensorFlow & Keras
==========================================
A CNN-based image classifier trained on CIFAR-10 with transfer learning
support using MobileNetV2. Includes training, evaluation, and inference.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# CIFAR-10 class labels
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


class ImageClassifier:
    """
    A complete image classification pipeline with CNN architecture,
    data augmentation, training, evaluation, and inference capabilities.
    """

    def __init__(self, model_type: str = "custom", num_classes: int = 10,
                 input_shape: tuple = (32, 32, 3)):
        self.model_type = model_type
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.history = None
        logger.info(f"ImageClassifier initialized | Model: {model_type} | Classes: {num_classes}")

    def build_custom_cnn(self) -> keras.Model:
        """Build a custom CNN architecture from scratch."""
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                         input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),

            # Block 2
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),

            # Block 3
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),

            # Classifier Head
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation="softmax"),
        ], name="CustomCNN")

        return model

    def build_transfer_learning_model(self) -> keras.Model:
        """Build a model using MobileNetV2 transfer learning (for larger images)."""
        resized_input = keras.Input(shape=self.input_shape)
        # Resize for MobileNetV2 minimum size requirements
        x = layers.Resizing(96, 96)(resized_input)
        x = layers.Rescaling(1./127.5, offset=-1)(x)

        base_model = keras.applications.MobileNetV2(
            input_shape=(96, 96, 3),
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False  # Freeze base

        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        return keras.Model(resized_input, outputs, name="MobileNetV2_Transfer")

    def build(self) -> "ImageClassifier":
        """Build and compile the model."""
        if self.model_type == "transfer":
            self.model = self.build_transfer_learning_model()
        else:
            self.model = self.build_custom_cnn()

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        logger.info(f"Model built: {self.model.name}")
        self.model.summary()
        return self

    def load_cifar10(self):
        """Load and preprocess CIFAR-10 dataset."""
        logger.info("Loading CIFAR-10 dataset...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

        # Normalize pixel values
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

        logger.info(f"Train: {x_train.shape} | Test: {x_test.shape}")
        return (x_train, y_train), (x_test, y_test)

    def get_data_augmentation(self) -> keras.Sequential:
        """Build data augmentation pipeline."""
        return keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomTranslation(0.1, 0.1),
        ], name="DataAugmentation")

    def train(self, x_train, y_train, x_val, y_val,
              epochs: int = 30, batch_size: int = 64) -> "ImageClassifier":
        """Train the model with callbacks for best performance."""
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                "best_model.keras", save_best_only=True, monitor="val_accuracy", verbose=1
            ),
            keras.callbacks.EarlyStopping(
                patience=7, restore_best_weights=True, monitor="val_accuracy"
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.5, patience=3, min_lr=1e-6, monitor="val_loss"
            ),
            keras.callbacks.TensorBoard(log_dir="./logs"),
        ]

        # Apply augmentation
        augmentation = self.get_data_augmentation()
        aug_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
        aug_dataset = (
            aug_dataset
            .shuffle(10000)
            .batch(batch_size)
            .map(lambda x, y: (augmentation(x, training=True), y),
                 num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )

        val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

        logger.info(f"Starting training for {epochs} epochs...")
        self.history = self.model.fit(
            aug_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
        )
        return self

    def evaluate(self, x_test, y_test) -> dict:
        """Evaluate the model and return metrics."""
        logger.info("Evaluating model on test set...")
        loss, accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"\n📊 Test Results:\n  Loss: {loss:.4f} | Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

        # Detailed classification report
        y_pred = np.argmax(self.model.predict(x_test, verbose=0), axis=1)
        y_true = y_test.flatten()
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

        return {"loss": loss, "accuracy": accuracy, "y_pred": y_pred, "y_true": y_true}

    def predict(self, image: np.ndarray) -> dict:
        """Predict class for a single image."""
        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)
        probs = self.model.predict(image, verbose=0)[0]
        predicted_class = np.argmax(probs)
        return {
            "class": CLASS_NAMES[predicted_class],
            "class_id": int(predicted_class),
            "confidence": float(probs[predicted_class]),
            "all_probs": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
        }

    def plot_training_history(self):
        """Plot training and validation accuracy/loss curves."""
        if not self.history:
            logger.warning("No training history available.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Model Training History", fontsize=16, fontweight="bold")

        # Accuracy
        ax1.plot(self.history.history["accuracy"], label="Train", linewidth=2)
        ax1.plot(self.history.history["val_accuracy"], label="Validation", linewidth=2)
        ax1.set_title("Accuracy Over Epochs")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Loss
        ax2.plot(self.history.history["loss"], label="Train", linewidth=2)
        ax2.plot(self.history.history["val_loss"], label="Validation", linewidth=2)
        ax2.set_title("Loss Over Epochs")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
        logger.info("Training history plot saved to training_history.png")
        plt.show()

    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to confusion_matrix.png")
        plt.show()

    def save_model(self, path: str = "image_classifier.keras"):
        self.model.save(path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load_model(cls, path: str) -> "ImageClassifier":
        instance = cls()
        instance.model = keras.models.load_model(path)
        logger.info(f"Model loaded from {path}")
        return instance


def main():
    print("="*60)
    print("   CIFAR-10 IMAGE CLASSIFIER — TensorFlow/Keras")
    print("="*60)

    # Initialize classifier
    classifier = ImageClassifier(model_type="custom", num_classes=10)
    classifier.build()

    # Load data
    (x_train, y_train), (x_test, y_test) = classifier.load_cifar10()

    # Use a subset for quick demo (remove for full training)
    x_train, y_train = x_train[:5000], y_train[:5000]
    x_test, y_test = x_test[:1000], y_test[:1000]

    # Train
    classifier.train(x_train, y_train, x_test, y_test, epochs=10, batch_size=64)

    # Evaluate
    results = classifier.evaluate(x_test, y_test)

    # Plot results
    classifier.plot_training_history()
    classifier.plot_confusion_matrix(results["y_true"], results["y_pred"])

    # Single image prediction demo
    sample_image = x_test[0]
    prediction = classifier.predict(sample_image)
    print(f"\n🔍 Sample Prediction:")
    print(f"  Predicted: {prediction['class']} ({prediction['confidence']*100:.1f}% confidence)")
    print(f"  Actual   : {CLASS_NAMES[int(y_test[0])]}")

    # Save model
    classifier.save_model("cifar10_classifier.keras")
    print("\n✅ Image classifier training complete!")


if __name__ == "__main__":
    main()
