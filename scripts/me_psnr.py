import json
import sys

import numpy as np


def read_luma(path):
    with open(path, "rb") as f:
        header = f.readline().split()
        if not header or header[0] != b"YUV4MPEG2":
            sys.exit(f"to nie jest Y4M: {path}")
        tags = {t[:1]: t[1:] for t in header[1:]}
        w, h = int(tags[b"W"]), int(tags[b"H"])
        chroma = 2 * ((w + 1) // 2) * ((h + 1) // 2)
        frames = []
        while f.readline().startswith(b"FRAME"):
            y = np.frombuffer(f.read(w * h), dtype=np.uint8)
            f.seek(chroma, 1)
            frames.append(y.astype(np.int64))
    return np.stack(frames)


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


curr = read_luma(sys.argv[1])
pred = read_luma(sys.argv[2])
if curr.shape != pred.shape:
    sys.exit(f"rozne wymiary: {curr.shape} i {pred.shape}")
reference = psnr(curr, pred)
with open(sys.argv[3], encoding="utf-8") as f:
    ours = float(next(r for r in json.load(f) if r["etap"] == "psnr")["psnr_y"])
ok = reference == ours or abs(reference - ours) < 1e-5
print(f"{'OK' if ok else 'BLAD'}: mycodec {ours:.6f} dB, numpy {reference:.6f} dB")
sys.exit(0 if ok else 1)
