# Handwritten Character Recognition

A Convolutional Neural Network (CNN) recognises handwritten **letters and digits**. It reads whole pages: it finds the lines, words and characters in a photo or scan and prints the text in the terminal.

| Model | Trained on | Classes | Test accuracy |
|---|---|---|---|
| Characters (default) | EMNIST Balanced, 112,800 images | 47: `0-9`, `A-Z`, `a b d e f g h n q r t` | **87.93 %** |
| Digits only | MNIST, 60,000 images | 10: `0-9` | **99.41 %** |

## How it works
1. **Data:** EMNIST Balanced (from NIST) and MNIST provide 28×28 grayscale images of handwritten characters. EMNIST images are stored transposed, so they are flipped upright when loaded. In EMNIST Balanced, lowercase letters that look the same as their capital (c, o, s, x…) share one class with it.
2. **Augmentation:** during training, each image is randomly rotated (±18°), zoomed (±10 %) and shifted (±10 %), so the model copes with real, imperfect handwriting.
3. **CNN:** the network is `Conv(32)→Conv(32)→MaxPool → Conv(64)→Conv(64)→MaxPool → Dropout(0.4) → Dense(128) → Dense(classes, softmax)`. It trains with Adam and stops early if validation loss stops improving.
4. **Reading a page** (`predict.py`):
   - **Ink:** the photo is turned into ink vs paper. Dividing by a blurred copy evens out shadows, and an Otsu threshold drops paper texture and light ruled lines.
   - **Characters:** each connected blob of ink is a candidate. Pieces of ruled lines, page margins, hands or pens in the photo, and specks are thrown out. Blobs stacked in the same columns are merged, such as the dot of an *i* or *j*, or broken strokes.
   - **Lines and words:** blobs are grouped into lines by height, ordered left to right, and a gap wider than 0.3 × character height becomes a space.
   - **Recognition:** each character is fitted into 28×28 the way the training data was made (white on black, centred, thin pen strokes thickened) and classified by the CNN.

## Results

**EMNIST, 18,800 test images:** 32 of the 47 characters are recognised at least 90 % of the time. The errors are mostly pairs that look the same in handwriting even to people: `F/f` (204), `1/L` (197), `O/0` (185), `q/9` (116), `I/L` (82).

**MNIST, 10,000 test images:** 59 mistakes. Per-digit accuracy ranges from 98.9 % (6) to 100 % (0).

**Real photos** (images found online, not included in this repo):

| Image | Model | Result |
|---|---|---|
| Notebook page, alphabet `Aa`–`Zz` in pen on ruled paper | characters | All 4 lines, 26 letter pairs and every word gap found; 45/52 letters right (misses: `a→Q`, `G→C`, `Ii→L1`, `Oo→00`, `v→Y`); the pen tip and hand in the photo add 2 stray characters |
| Calligraphy numbers 1–20 on white | digits | 30/31 digits right (`9→2` once) |
| Same numbers | characters | 27/31 (`7→T`, `9→g`: look-alike letters) |

**Limits:** it works best on dark writing on plain, light paper, with characters that do not touch. Characters joined together (cursive) are read as one character. Busy backgrounds (posters, coloured worksheets, watermarks) and tilted or overlapping text are not supported. For pages that contain only numbers, use `--data mnist`.

## Run it

Requires 64-bit Python (built and tested with 3.12; TensorFlow does not support 32-bit Python).

```bash
python -m venv .venv
.venv\Scripts\activate                       # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python train.py                              # characters model, ~25 min on a laptop CPU (EMNIST 562 MB download)
python train.py --data mnist                 # digits model, ~10 min (MNIST 11 MB download)

python predict.py samples/page.png           # read a page of handwriting
python predict.py --data mnist my_numbers.jpg
python predict.py                            # 5 random test characters drawn as text art
python test_predict.py                       # self-check (needs the digits model)
```

Trained models are saved in `models/`, and downloads are cached in `data/` (both git-ignored). TensorFlow can take a minute or more to start on a laptop.

**Try your own handwriting:** write on plain white paper with a dark pen, leave a little space between letters, take a straight photo and run `python predict.py photo.jpg`.

## Example
```
$ python predict.py samples/page.png
== samples/page.png
  line 1: MACHINE LEARNING
  line 2: READ BY A CNN
  (25 characters, average confidence 91%)
```
`samples/page.png` is made from EMNIST test characters (the first test image of each letter, not hand-picked). All 25 are read correctly.

An image with a single character also shows what the model sees:
```
$ python predict.py --data mnist samples/digit_7.png
== samples/digit_7.png
            ::++++==::..
            --**++****##**++++++++++++++==..
                    ..--++==++++++==--**%%::
                                      ==##..
                                      ++==
                                    ==##..
                                  ..**++
                                  ++##..
                                ..**==
                                --**..
                              ..**--
                              ++**
                            ==##--
                          --##++
                          ****..
                        ==##::
                      ..####..
                      ++@@##
                    ..##%%++
                      **++
Prediction: 7  (100.0% sure)   next: 9: 0.0%, 2: 0.0%
```

## Project structure
```
train.py          load EMNIST / MNIST, build and train the CNN, print accuracy and common mistakes
predict.py        photo -> ink -> lines, words, characters -> CNN -> text in the terminal
test_predict.py   self-check: single digits, a 3-line page with word gaps, a blank page
samples/          a sample page and two single digits
```
