"""
Knowledge Distillation from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Distilling the Knowledge in a Neural Network, on MNIST.

Story: train a large teacher with dropout, max-norm and two-pixel jitter; train a small student on the
labels alone and again on the teacher's soft targets; check the high-temperature limit on real logits;
repeat with only 3% of the transfer set; then remove the 3s (and, separately, everything but 7s and 8s)
from the transfer set and repair the student with one bias shift chosen on a validation set.
Takes about two minutes on a CPU.
"""
import os
import gzip
import tempfile
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_mnist(n_train=10000, n_test=10000):
    """The first n_train MNIST training images and the first n_test test images, downloaded once.
    Images come back flattened to 784 values in 0..1 (float32), labels as int64."""
    base = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = (("X_train", "train-images-idx3-ubyte.gz"), ("y_train", "train-labels-idx1-ubyte.gz"),
             ("X_test", "t10k-images-idx3-ubyte.gz"), ("y_test", "t10k-labels-idx1-ubyte.gz"))
    out = {}
    for key, name in files:
        path = os.path.join(tempfile.gettempdir(), "dml_mnist_" + name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(base + name, path + ".part")
            os.replace(path + ".part", path)
        with gzip.open(path, "rb") as f:
            buf = f.read()
        n = n_train if key.endswith("train") else n_test
        if key.startswith("X"):
            pixels = np.frombuffer(buf, dtype=np.uint8, offset=16).reshape(-1, 784)[:n]
            out[key] = torch.tensor(pixels, dtype=torch.float32) / 255.0
        else:
            out[key] = torch.tensor(np.frombuffer(buf, dtype=np.uint8, offset=8)[:n].astype(np.int64))
    return out


def main():
    d = load_mnist(n_train=12000, n_test=10000)
    X, y = d["X_train"][:10000], d["y_train"][:10000]      # training set, also the transfer set
    Xv, yv = d["X_train"][10000:], d["y_train"][10000:]    # 2,000 validation images, used only to pick bias shifts
    Xt, yt = d["X_test"], d["y_test"]
    T, STEPS, SMALL = 20.0, 1500, 100
    print(f"MNIST: {len(X)} training images, {len(Xv)} validation, {len(Xt)} test")

    # ---- 1. The teacher: wide, dropout, max-norm, jittered inputs ----
    torch.manual_seed(0)
    teacher = MLP(hidden=400, p_input=0.2, p_hidden=0.5)
    train_hard(teacher, X, y, steps=2000, max_shift=2, max_norm=3.5)
    t_logits = predict_logits(teacher, X)
    print(f"\n[1] teacher 784-400-400-10 with dropout, max-norm and jitter: {count_errors(predict_logits(teacher, Xt), yt)} test errors")

    # ---- 2. The same small student, trained on hard labels and distilled ----
    def student():
        torch.manual_seed(1)
        return MLP(hidden=SMALL)

    hard = student()
    train_hard(hard, X, y, steps=STEPS)
    print(f"\n[2] student 784-{SMALL}-{SMALL}-10, no regularization ({sum(p.numel() for p in hard.parameters()):,} parameters)")
    print(f"    trained on the hard labels:          {count_errors(predict_logits(hard, Xt), yt)} test errors")
    for temp in (1.0, T):
        s = student()
        train_distilled(s, X, softmax_with_temperature(t_logits, temp), y, steps=STEPS, T=temp)
        print(f"    distilled at T = {temp:<4g} (hard weight 0.1): {count_errors(predict_logits(s, Xt), yt)} test errors")

    # ---- 3. The high-temperature limit on real logits ----
    z, v = predict_logits(hard, Xt[:500]), predict_logits(teacher, Xt[:500])
    gaps = []
    for temp in (1.0, 5.0, 20.0, 100.0):
        exact, approx = logit_matching_gradients(z, v, temp)
        gaps.append(f"T = {temp:g}: {float((exact - approx).norm() / exact.norm()):.3f}")
    print("\n[3] distance between the exact soft gradient and the logit-matching gradient (relative):")
    print("    " + ", ".join(gaps))

    # ---- 4. Soft targets as a regularizer: only 3% of the transfer set ----
    few = torch.arange(300)
    hard_few = student()
    train_hard(hard_few, X[few], y[few], steps=STEPS)
    soft_few = student()
    train_distilled(soft_few, X[few], softmax_with_temperature(t_logits[few], T), y[few], steps=STEPS, T=T)
    print(f"\n[4] only 300 images (3%), teacher still trained on all 10,000:")
    print(f"    hard labels {count_errors(predict_logits(hard_few, Xt), yt)} test errors, soft targets {count_errors(predict_logits(soft_few, Xt), yt)} test errors")

    # ---- 5. A transfer set with no 3s ----
    soft = softmax_with_temperature(t_logits, T)
    deltas = [0.5 * i for i in range(0, 25)]
    X3, y3, s3 = omit_digits(X, y, soft, [3])
    no3 = student()
    train_distilled(no3, X3, s3, y3, steps=STEPS, T=T)
    total, per = errors_by_class(predict_logits(no3, Xt), yt)
    n3 = int((yt == 3).sum())
    print(f"\n[5] transfer set without a single 3 ({len(X3)} images)")
    print(f"    {total} test errors, {per[3]} of them on the {n3} test 3s")
    delta, _ = best_bias_shift(predict_logits(no3, Xv), yv, [3], deltas)
    shift_output_bias(no3, [3], delta)
    total, per = errors_by_class(predict_logits(no3, Xt), yt)
    print(f"    3-bias raised by {delta} (chosen on validation): {total} test errors, {per[3]} on 3s, so {100 * (1 - per[3] / n3):.1f}% of the 3s are right")

    # ---- 6. A transfer set with only 7s and 8s ----
    X78, y78, s78 = omit_digits(X, y, soft, [0, 1, 2, 3, 4, 5, 6, 9])
    only78 = student()
    train_distilled(only78, X78, s78, y78, steps=STEPS, T=T)
    total, _ = errors_by_class(predict_logits(only78, Xt), yt)
    print(f"\n[6] transfer set of 7s and 8s only ({len(X78)} images): {100 * total / len(yt):.1f}% test errors")
    delta, _ = best_bias_shift(predict_logits(only78, Xv), yv, [7, 8], [-0.5 * i for i in range(0, 25)])
    shift_output_bias(only78, [7, 8], delta)
    total, _ = errors_by_class(predict_logits(only78, Xt), yt)
    print(f"    biases of 7 and 8 shifted by {delta} (chosen on validation): {100 * total / len(yt):.1f}% test errors")


if __name__ == "__main__":
    main()

