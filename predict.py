"""Recognise handwritten digits with the trained CNN, right in the terminal.

    python predict.py my_digit.png other.jpg   # your own images (dark ink on light paper is fine)
    python predict.py                          # 5 random MNIST test images, drawn as text
"""
import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # its start-up notice ignores the log level; speed is irrelevant here
import keras
import numpy as np
import tensorflow as tf

from train import MODEL_PATH, load_mnist

SHADES = " .:-=+*#%@"


def to_mnist(path):
    """Turn any digit photo/scan into MNIST format: white digit on black, centred in 28x28."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
    img = img.numpy()[..., 0].astype("float32") / 255.0
    if img.mean() > 0.5:  # light background -> invert, MNIST digits are white on black
        img = 1.0 - img
    img[img < 0.2] = 0  # drop paper texture / scanner noise

    rows, cols = np.nonzero(img)
    if rows.size == 0:
        raise ValueError("no digit found in the image")
    img = img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    # Pad to a square, shrink to 20x20 and centre in 28x28 like the MNIST images.
    side = max(img.shape)
    sq = np.zeros((side, side), "float32")
    top, left = (side - img.shape[0]) // 2, (side - img.shape[1]) // 2
    sq[top:top + img.shape[0], left:left + img.shape[1]] = img
    small = tf.image.resize(sq[..., None], (20, 20), antialias=True).numpy()
    out = np.zeros((28, 28, 1), "float32")
    out[4:24, 4:24] = small
    return np.clip(out / max(out.max(), 1e-6), 0, 1)


def ascii_art(img):
    # rstrip: trailing spaces make rows wrap into blank lines in narrow terminals
    rows = ("".join(SHADES[int(v * (len(SHADES) - 1))] * 2 for v in row).rstrip() for row in img[..., 0])
    return "\n".join(rows)


def show(img, probs, label=None):
    print(ascii_art(img))
    top = probs.argsort()[::-1][:3]
    guess = f"Prediction: {top[0]}  ({probs[top[0]]:.1%} sure)"
    others = ", ".join(f"{d}: {probs[d]:.1%}" for d in top[1:])
    truth = "" if label is None else f"   true: {label} {'OK' if label == top[0] else 'WRONG'}"
    print(f"{guess}   next: {others}{truth}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="*", help="image files (png, jpg, bmp, gif)")
    parser.add_argument("-n", type=int, default=5, help="random test images to show when no files are given")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        sys.exit(f"No trained model at {MODEL_PATH}. Run: python train.py")
    model = keras.models.load_model(MODEL_PATH)

    if args.images:
        for path in args.images:
            print(f"== {path}")
            if not os.path.isfile(path):
                print("  skipped: file not found\n")
                continue
            try:
                img = to_mnist(path)
            except tf.errors.InvalidArgumentError:
                print("  skipped: not a readable image (use png, jpg, bmp, gif or webp)\n")
                continue
            except ValueError as e:
                print(f"  skipped: {e}\n")
                continue
            show(img, model.predict(img[None], verbose=0)[0])
    else:
        _, (x_te, y_te) = load_mnist()
        idx = np.random.default_rng().choice(len(x_te), args.n, replace=False)
        probs = model.predict(x_te[idx], verbose=0)
        for i, p in zip(idx, probs):
            show(x_te[i], p, y_te[i])


if __name__ == "__main__":
    main()
