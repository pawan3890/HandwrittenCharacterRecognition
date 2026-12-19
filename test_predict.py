"""Self-check for the image pipeline, using MNIST test digits redrawn as black ink on white paper.
Needs the digits model (python train.py --data mnist).

    python test_predict.py
"""
import os
import tempfile

import keras
import numpy as np
from PIL import Image

from predict import find_lines, read_ink, to_input
from train import load, model_path

_, (x_te, y_te) = load("mnist")
model = keras.models.load_model(model_path("mnist"))
tmp = tempfile.mkdtemp()


def save(page):
    """Save a 0..1 ink array as black-on-white PNG and return its path."""
    path = os.path.join(tmp, f"{len(os.listdir(tmp))}.png")
    Image.fromarray(((1 - page) * 255).astype("uint8")).save(path)
    return path


def read(path):
    lines = find_lines(read_ink(path))
    crops = [c for line in lines for c in line if c is not None]
    labels = iter(model.predict(np.stack([to_input(c, "mnist") for c in crops]), verbose=0).argmax(axis=1)) if crops else None
    return ["".join(" " if c is None else str(next(labels)) for c in line) for line in lines]


# 1) Single big digit, off-centre on a larger page: exactly one character, recognised.
correct = 0
for i in range(30):
    page = np.zeros((200, 260))
    page[20:160, 90:230] = np.kron(x_te[i, ..., 0], np.ones((5, 5)))
    text = read(save(page))
    correct += text == [str(y_te[i])]
assert correct >= 28, f"single digits: only {correct}/30 read correctly"
print(f"ok  single digits: {correct}/30 read correctly")

# 2) A page with 3 lines of words made of digits: lines, word gaps and characters come back.
rng = np.random.default_rng(0)
page, expected, i = np.zeros((330, 900)), [], 100
for row in range(3):
    x, words = 20, []
    for _ in range(3):
        word = ""
        for _ in range(rng.integers(2, 5)):
            d = x_te[i, ..., 0]
            cols = np.flatnonzero(d.max(axis=0) > 0.2)
            d = np.kron(d[:, cols[0]:cols[-1] + 1], np.ones((2, 2)))  # ink-tight, 2x size
            page[20 + row * 100:76 + row * 100, x:x + d.shape[1]] = d
            x += d.shape[1] + 8  # small gap between characters
            word += str(y_te[i])
            i += 1
        words.append(word)
        x += 50  # word gap
    expected.append(" ".join(words))
got = read(save(page))
assert len(got) == 3 and [g.count(" ") for g in got] == [2, 2, 2], f"layout wrong: {got}"
chars = sum(a == b for e, g in zip(expected, got) for a, b in zip(e, g))
total = sum(len(e) for e in expected)
assert chars >= 0.9 * total, f"page: {chars}/{total} characters, expected {expected} got {got}"
print(f"ok  page: 3 lines and word gaps found, {chars}/{total} characters right")

# 3) Match score: spaces ignored, merged lowercase letters count as capitals, extra characters cost nothing.
from predict import match  # noqa: E402
from train import DATASETS  # noqa: E402

letters = DATASETS["emnist"]["classes"]
assert match("AQBbCC", "Aa Bb Cc", letters) == (5, 6)
assert match("AaBbCCq8", "Aa Bb Cc", letters) == (6, 6)
print("ok  match score")

# 4) A blank page has no writing.
assert read(save(np.zeros((60, 60)))) == []
print("ok  blank page has no writing")
