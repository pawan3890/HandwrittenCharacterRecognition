"""Train a CNN to recognise handwritten characters and report test accuracy.

    python train.py                  # EMNIST: digits + letters (47 classes), ~25 min on a laptop CPU
    python train.py --data mnist     # MNIST: digits only, ~10 min, most accurate for numbers
    python train.py --epochs 3       # quicker
"""
import argparse
import gzip
import os
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up noise
import keras
import numpy as np
from keras import layers

EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
DATASETS = {
    # box = size of the character inside the 28x28 image, as in the original dataset.
    # min_ink = thicken thinner strokes up to this share of the image (tuned on real photos;
    # EMNIST strokes are thicker than MNIST ones).
    "mnist": {"classes": "0123456789", "box": 20, "min_ink": 0.05},
    # EMNIST "balanced": lowercase letters that look like their capital (c, o, s...) are merged into it.
    "emnist": {"classes": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt", "box": 24, "min_ink": 0.15},
}


def model_path(data):
    return f"models/{data}_cnn.keras"


def load(data):
    if data == "mnist":
        (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()  # downloads once to ~/.keras
    else:
        (x_tr, y_tr), (x_te, y_te) = load_emnist()
    scale = lambda x: x[..., None].astype("float32") / 255
    return (scale(x_tr), y_tr.astype("int64")), (scale(x_te), y_te.astype("int64"))


def load_emnist():
    # 562 MB download on first run, cached in data/emnist/
    path = keras.utils.get_file("gzip.zip", EMNIST_URL, cache_dir=os.path.abspath("data"), cache_subdir="emnist")
    with zipfile.ZipFile(path) as z:
        def read(part, header):
            raw = gzip.decompress(z.read(f"gzip/emnist-balanced-{part}-ubyte.gz"))
            return np.frombuffer(raw, np.uint8, offset=header)

        mapping = z.read("gzip/emnist-balanced-mapping.txt").split()
        assert "".join(chr(int(c)) for c in mapping[1::2]) == DATASETS["emnist"]["classes"]
        # EMNIST stores images transposed; transposing back makes the characters upright.
        x_tr = read("train-images-idx3", 16).reshape(-1, 28, 28).transpose(0, 2, 1)
        x_te = read("test-images-idx3", 16).reshape(-1, 28, 28).transpose(0, 2, 1)
        return (x_tr, read("train-labels-idx1", 8)), (x_te, read("test-labels-idx1", 8))


def build_model(n_classes):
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
        layers.Dense(n_classes, activation="softmax"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=DATASETS, default="emnist")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    classes = DATASETS[args.data]["classes"]

    (x_tr, y_tr), (x_te, y_te) = load(args.data)
    print(f"{args.data.upper()}: {len(x_tr)} training images, {len(x_te)} test images, "
          f"{len(classes)} classes: {classes}\n")

    model = build_model(len(classes))
    model.summary()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_tr, y_tr, epochs=args.epochs, batch_size=128, validation_split=0.1,
              callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])

    pred = model.predict(x_te, batch_size=512, verbose=0).argmax(axis=1)
    print(f"\nTest accuracy: {(pred == y_te).mean():.2%}  ({(pred != y_te).sum()} of {len(y_te)} wrong)\n")

    cm = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(cm, (y_te, pred), 1)
    print("Accuracy per character:")
    per_class = [f"{c}:{cm[i, i] / cm[i].sum():.0%}" for i, c in enumerate(classes)]
    for i in range(0, len(per_class), 12):
        print("  " + "  ".join(f"{s:<6}" for s in per_class[i:i + 12]))
    np.fill_diagonal(cm, 0)
    top = np.dstack(np.unravel_index(np.argsort(cm, axis=None)[::-1][:8], cm.shape))[0]
    print("Most common mistakes (true -> predicted): " + ", ".join(f"{classes[t]}->{classes[p]} ({cm[t, p]})" for t, p in top))

    os.makedirs("models", exist_ok=True)
    model.save(model_path(args.data))
    print(f"\nSaved -> {model_path(args.data)}")


if __name__ == "__main__":
    main()
