"""Read handwritten characters from images with the trained CNN, right in the terminal.

    python predict.py page.jpg                   # read every line of writing (letters + digits)
    python predict.py numbers.png --data mnist   # digits-only model, best for pure numbers
    python predict.py page.jpg --expect "Hello 2026"   # also print how much was read correctly
    python predict.py                            # random test images as text art + test-set accuracy

Works best on dark writing on plain light paper with the characters not touching.
"""
import argparse
import difflib
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # its start-up notice ignores the log level; speed is irrelevant here
import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter, UnidentifiedImageError
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

from train import DATASETS, load, model_path

SHADES = " .:-=+*#%@"


def read_ink(path):
    """Load an image as ink strength 0..1 per pixel, evening out shadows and dropping paper texture."""
    gray = Image.open(path).convert("L")
    g = np.asarray(gray, "float32") / 255
    if g.mean() < 0.5:  # light writing on a dark board -> treat it like dark ink on paper
        g = 1 - g
        gray = Image.fromarray((g * 255).astype("uint8"))
    # Paper brightness estimated by a heavy blur; dividing by it removes uneven lighting.
    paper = np.asarray(gray.filter(ImageFilter.GaussianBlur(max(g.shape) / 25)), "float32") / 255
    ink = np.clip(1 - g / np.maximum(paper, 1e-3), 0, 1)
    ink[ink < max(otsu(ink), 0.15)] = 0
    # Ruled notebook lines: rows/columns where "ink" runs across most of the page.
    ink[(ink > 0).mean(axis=1) > 0.4, :] = 0
    ink[:, (ink > 0).mean(axis=0) > 0.4] = 0
    return ink


def otsu(values):
    """Threshold that best splits pixel values into two groups (ink vs paper)."""
    hist, edges = np.histogram(values, 256, (0, 1))
    p = hist / hist.sum()
    w, mu = np.cumsum(p), np.cumsum(p * edges[:-1])
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-9)
    return edges[np.argmax(between)]


def find_lines(ink):
    """Split the page into text lines, each a list of character crops (None = space between words)."""
    labels, _ = ndimage.label(ink > 0, structure=np.ones((3, 3)))
    # Each blob of connected ink: [top, bottom, left, right, set of blob ids]
    blobs = [[s[0].start, s[0].stop, s[1].start, s[1].stop, {i}]
             for i, s in enumerate(ndimage.find_objects(labels), 1) if s is not None]
    if not blobs:
        return []
    h = lambda b: b[1] - b[0]
    w = lambda b: b[3] - b[2]
    # Typical character height: median of blobs big enough not to be noise (absolute 20 px, so a
    # hand or pen in the photo cannot set the scale).
    heights = [h(b) for b in blobs if h(b) * w(b) >= 20]
    size = np.median(heights) if heights else max(h(b) for b in blobs)

    # Drop what is not a character: leftover pieces of ruled lines (flat and wide),
    # page margins (thin and very tall) and big blobs such as a hand or pen in the photo.
    blobs = [b for b in blobs if not (
        (h(b) < 0.3 * size and w(b) > 2 * h(b)) or (w(b) < 0.3 * size and h(b) > 3 * size)
        or h(b) > 3 * size or w(b) > 6 * size)]

    blobs = [b for b in blobs if max(h(b), w(b)) >= 0.1 * size]  # scanner/paper noise
    if not blobs:
        return []

    # Merge blobs stacked in the same columns: the dot of i/j, broken strokes, "=".
    t, bt, l, r = (np.array([b[k] for b in blobs])[:, None] for k in range(4))
    overlap = np.minimum(r, r.T) - np.maximum(l, l.T)
    gap = np.maximum(t, t.T) - np.minimum(bt, bt.T)
    same = (overlap > 0.5 * np.minimum(r - l, (r - l).T)) & (gap < 0.5 * size)
    _, group = connected_components(same, directed=False)
    groups = {}
    for b, g in zip(blobs, group):
        if g in groups:
            a = groups[g]
            a[:4] = min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])
            a[4] |= b[4]
        else:
            groups[g] = b
    blobs = [b for b in groups.values() if max(h(b), w(b)) >= 0.35 * size]  # specks, full stops

    # Group into lines by vertical centre, top to bottom, then left to right within a line.
    lines = []
    for b in sorted(blobs, key=lambda b: (b[0] + b[1]) / 2):
        centre = (b[0] + b[1]) / 2
        if lines and abs(centre - np.mean([(c[0] + c[1]) / 2 for c in lines[-1]])) < 0.6 * size:
            lines[-1].append(b)
        else:
            lines.append([b])

    out = []
    for line in lines:
        line.sort(key=lambda b: b[2])
        crops = []
        for i, b in enumerate(line):
            if i and b[2] - line[i - 1][3] > 0.3 * size:
                crops.append(None)  # word gap
            region = labels[b[0]:b[1], b[2]:b[3]]
            crops.append(np.where(np.isin(region, list(b[4])), ink[b[0]:b[1], b[2]:b[3]], 0))
        out.append(crops)
    return out


def to_input(crop, data):
    """Fit one character into a 28x28 image like the training data: white on black, centred."""
    box, min_ink = DATASETS[data]["box"], DATASETS[data]["min_ink"]
    side = max(crop.shape)
    sq = np.zeros((side, side), "float32")
    top, left = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    sq[top:top + crop.shape[0], left:left + crop.shape[1]] = crop
    out = np.zeros((28, 28), "float32")
    m = (28 - box) // 2
    out[m:m + box, m:m + box] = tf.image.resize(sq[..., None], (box, box), antialias=True).numpy()[..., 0]
    out /= max(out.max(), 1e-6)
    for _ in range(2):  # thin pen strokes shrink to faint lines; thicken them to training-data width
        if (out > 0.3).mean() >= min_ink:
            break
        p = np.pad(out, 1)
        out = np.max([p[i:i + 28, j:j + 28] for i in range(3) for j in range(3)], axis=0)
    return out[..., None]


def ascii_art(img):
    # rstrip: trailing spaces make rows wrap into blank lines in narrow terminals
    rows = ("".join(SHADES[int(v * (len(SHADES) - 1))] * 2 for v in row).rstrip() for row in img[..., 0])
    return "\n".join(rows)


def show(img, probs, classes, label=None):
    print(ascii_art(img))
    top = probs.argsort()[::-1][:3]
    guess = f"Prediction: {classes[top[0]]}  ({probs[top[0]]:.1%} sure)"
    others = ", ".join(f"{classes[d]}: {probs[d]:.1%}" for d in top[1:])
    truth = "" if label is None else f"   true: {classes[label]} {'OK' if label == top[0] else 'WRONG'}"
    print(f"{guess}   next: {others}{truth}\n")


def match(got, expected, classes):
    """How many expected characters were read, in order. Spaces are ignored, and a lowercase
    letter the model has no class for (c, o, s...) counts as its capital."""
    want = "".join(c if c in classes else c.upper() for c in expected if not c.isspace())
    blocks = difflib.SequenceMatcher(None, got, want, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks), len(want)


def read_image(path, model, data, expect=None):
    """Print the text found in one image (or the character with its drawing if there is only one)."""
    classes = DATASETS[data]["classes"]
    lines = find_lines(read_ink(path))
    crops = [c for line in lines for c in line if c is not None]
    if not crops:
        print("  no writing found\n")
        return
    imgs = np.stack([to_input(c, data) for c in crops])
    probs = model.predict(imgs, verbose=0)
    text = "".join(classes[k] for k in probs.argmax(axis=1))
    if len(crops) == 1:
        show(imgs[0], probs[0], classes)
    else:
        it = iter(text)
        for n, line in enumerate(lines, 1):
            print(f"  line {n}: " + "".join(" " if c is None else next(it) for c in line))
        print(f"  ({len(crops)} characters, average confidence {probs.max(axis=1).mean():.0%})")
    if expect:
        ok, total = match(text, expect, classes)
        print(f"  Matched {ok}/{total} expected characters ({ok / max(total, 1):.1%})")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="*", help="image files (png, jpg, bmp, gif, webp)")
    parser.add_argument("--data", choices=DATASETS, default="emnist",
                        help="emnist = letters + digits (default), mnist = digits only")
    parser.add_argument("-n", type=int, default=5, help="random test images to show when no files are given")
    parser.add_argument("--expect", metavar="TEXT",
                        help="what is really written in the image; prints how much of it was read correctly")
    args = parser.parse_args()

    path = model_path(args.data)
    if not os.path.exists(path):
        sys.exit(f"No trained model at {path}. Run: python train.py --data {args.data}")
    model = keras.models.load_model(path)

    if not args.images:
        _, (x_te, y_te) = load(args.data)
        idx = np.random.default_rng().choice(len(x_te), args.n, replace=False)
        probs = model.predict(x_te[idx], verbose=0)
        for i, p in zip(idx, probs):
            show(x_te[i], p, DATASETS[args.data]["classes"], y_te[i])
        hits = (probs.argmax(axis=1) == y_te[idx]).sum()
        print(f"Matched {hits}/{args.n} characters shown above ({hits / args.n:.0%})")
        right = model.predict(x_te, batch_size=512, verbose=0).argmax(axis=1) == y_te
        print(f"Whole {args.data.upper()} test set: {right.sum()}/{len(right)} correct ({right.mean():.2%})")
        return

    for path in args.images:
        print(f"== {path}")
        if not os.path.isfile(path):
            print("  skipped: file not found\n")
            continue
        try:
            read_image(path, model, args.data, args.expect)
        except UnidentifiedImageError:
            print("  skipped: not a readable image (use png, jpg, bmp, gif or webp)\n")


if __name__ == "__main__":
    main()
