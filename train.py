"""Train a CNN to recognise handwritten digits (MNIST) and report test accuracy.

    python train.py              # 8 epochs, about 10-12 minutes on a laptop CPU
    python train.py --epochs 3   # quicker
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise
import keras
import numpy as np
from keras import layers

MODEL_PATH = "models/mnist_cnn.keras"


def load_mnist():
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()  # downloads once to ~/.keras
    return (x_tr[..., None] / 255.0, y_tr), (x_te[..., None] / 255.0, y_te)


def build_model():
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        # Small random shifts/rotations (training only) so the model copes with real drawings.
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
        layers.Conv2D(32, 3, activation="relu"),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    (x_tr, y_tr), (x_te, y_te) = load_mnist()
    print(f"MNIST: {len(x_tr)} training images, {len(x_te)} test images, 28x28 grayscale\n")

    model = build_model()
    model.summary()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_tr, y_tr, epochs=args.epochs, batch_size=128, validation_split=0.1,
              callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])

    pred = model.predict(x_te, batch_size=512, verbose=0).argmax(axis=1)
    print(f"\nTest accuracy: {(pred == y_te).mean():.2%}  ({(pred != y_te).sum()} of {len(y_te)} wrong)\n")

    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y_te, pred), 1)
    print("Confusion matrix (rows = true digit, columns = predicted digit):")
    print("      " + "".join(f"{d:>6}" for d in range(10)))
    for d in range(10):
        print(f"{d:>6}" + "".join(f"{n:>6}" for n in cm[d]) + f"   acc {cm[d, d] / cm[d].sum():.1%}")

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\nSaved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
