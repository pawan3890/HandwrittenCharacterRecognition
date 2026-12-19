# Handwritten Character Recognition

A Convolutional Neural Network (CNN) recognises handwritten digits. It is trained on MNIST, and you can run it on your own photos or scans of digits. Everything runs in the terminal.

**Test accuracy: 99.41 %** (59 mistakes out of 10,000 unseen images)

## How it works
1. **Data:** MNIST has 60,000 training and 10,000 test images, each a 28×28 grayscale digit (0–9). Pixel values are scaled to the 0–1 range.
2. **Augmentation:** during training, each image is randomly rotated (±18°), zoomed (±10 %) and shifted (±10 %). This helps the model cope with real handwriting that isn't perfectly centred.
3. **CNN:** the network is `Conv(32)→Conv(32)→MaxPool → Conv(64)→Conv(64)→MaxPool → Dropout(0.4) → Dense(128) → Dense(10, softmax)`. It trains with Adam and stops early if validation loss stops improving.
4. **Your own images:** `predict.py` converts any image into MNIST format. It inverts dark ink on light paper, removes background noise, crops to the digit, fits it into a 20×20 box and centres it in 28×28.

## Results

Per-digit accuracy on the 10,000 test images:

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 100.0 % | 99.4 % | 99.6 % | 99.9 % | 99.4 % | 99.0 % | 98.9 % | 99.2 % | 99.6 % | 99.1 % |

The most common confusions are 5→3 (6 cases), 7→2 (6) and 9→4 (5). `train.py` prints the full confusion matrix.

## Run it

Requires 64-bit Python (built and tested with 3.12; TensorFlow does not support 32-bit Python).

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python train.py                    # ~10-12 min on a laptop CPU, saves models/mnist_cnn.keras
python predict.py                  # 5 random test digits, drawn as text art, with predictions
python predict.py samples/*.png    # your own images: png, jpg, bmp, gif or webp
python test_predict.py             # self-check of the image pipeline
```

MNIST (11 MB) downloads automatically on the first run.

**Try your own handwriting:** draw a digit in Paint (dark pen on a white background), save it as PNG and run `python predict.py my_digit.png`.

## Example
```
$ python predict.py samples/digit_2.png
== samples/digit_2.png
              ::--++****==..
            ==####%%%%%%##==
          ==##%%%%##**##%%##::
        ::##%%**--....--####--
        ::****::      ==%%##::
          ....      ..**%%**..
                    ==%%%%==
                  --##%%**..
                ..++%%##--
                ++####==
              ::##%%**..
            ..**%%##--
            --##%%++
          ..**%%##--
          ==%%%%==
        ..##%%##..                    ......
        ..##@@##--::::::::......::::--++++++--
        ..**%%%%%%%%%%%%##**++**%%%%%%%%####++..
          ==########%%%%%%%%######****++----::
            ::------++******==--::..
Prediction: 2  (100.0% sure)   next: 0: 0.0%, 8: 0.0%
```

## Project structure
```
train.py          load MNIST, build and train the CNN, print accuracy and confusion matrix
predict.py        image -> MNIST format -> prediction, plus a random test-digit demo
test_predict.py   self-check: re-drawn digits are still recognised, blank images rejected
samples/          two example digit images
```
