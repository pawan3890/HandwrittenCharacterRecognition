"""Self-check for the image pipeline: save MNIST test digits the way a person would draw them
(black ink on white, bigger, off-centre), read them back with to_mnist() and check the model
still recognises them. Needs a trained model.

    python test_predict.py
"""
import os
import tempfile

import keras
import numpy as np
import tensorflow as tf

from predict import to_mnist
from train import MODEL_PATH, load_mnist

_, (x_te, y_te) = load_mnist()
model = keras.models.load_model(MODEL_PATH)
tmp = tempfile.mkdtemp()

correct = 0
for i in range(50):
    drawn = 1.0 - tf.image.resize(x_te[i], (140, 140)).numpy()  # black on white, 5x bigger
    page = np.ones((200, 260, 1), "float32")
    page[20:160, 90:230] = drawn  # off-centre on a larger page
    path = os.path.join(tmp, f"{i}.png")
    tf.io.write_file(path, tf.io.encode_png((page * 255).astype("uint8")))
    correct += model.predict(to_mnist(path)[None], verbose=0)[0].argmax() == y_te[i]

assert correct >= 47, f"only {correct}/50 re-drawn digits recognised"
print(f"ok  {correct}/50 re-drawn digits recognised")

blank = os.path.join(tmp, "blank.png")
tf.io.write_file(blank, tf.io.encode_png(np.full((50, 50, 1), 255, "uint8")))
try:
    to_mnist(blank)
    raise AssertionError("blank image should be rejected")
except ValueError:
    print("ok  blank image rejected")
