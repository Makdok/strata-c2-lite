"""The two checks of test.ps1.

  python check.py answers PROMPTS.json REFERENCE CANDIDATE      two folders written by `golden --out`: the same texts, read by the kernels of Strata and by those of this fork
  python check.py picture [URL]                                 draws a picture, shows it to the running server and looks at the answer

"answers" compares the probabilities of the next token at each position of the model's turn (see verify/README.md). Both sides round, and not in the same way: a mean KL of 0.002 to
0.010 and the same first choice for 96 to 99 % of the tokens is what two right engines give. Exit code 1: more than rounding explains.
"""
import base64
import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

RECORD = [("lse", "<f4"), ("ids", "<i4", 64), ("logits", "<f4", 64), ("at_ref", "<f4", 64)]          # one position of a .bin
KL_MAX, SAME_MIN = 0.02, 94.0


def answers(prompts, reference, candidate):
    import numpy as np
    kl, same = [], []
    for p in json.loads(Path(prompts).read_text(encoding="utf-8")):
        a, b = (np.fromfile(Path(d) / f"{p['id']}.bin", np.dtype(RECORD), offset=4)[-p["judged"]:] for d in (reference, candidate))
        if len(a) != p["judged"] or len(b) != p["judged"]:
            raise SystemExit(f"{p['id']}: a file is not complete")
        la, lb = (x["logits"].astype(np.float64) - x["lse"][:, None] for x in (a, b))
        if not (np.isfinite(la).all() and np.isfinite(lb).all()):
            raise SystemExit(f"{p['id']}: NaN or infinity in the answers. The engine does not work on this card.")
        equal = a["ids"][:, :, None] == b["ids"][:, None, :]
        found = equal.any(2)
        lq = np.where(found, np.take_along_axis(lb, equal.argmax(2), 1), lb.min(1)[:, None])          # an id that is not among the 64 best of the other side is at most as likely as its last one
        pa, pb = np.exp(la), np.where(found, np.exp(lq), 0)
        rest_a, rest_b = np.maximum(1 - pa.sum(1), 1e-9), np.maximum(1 - pb.sum(1), 1e-9)
        kl.append(np.maximum((pa * (la - lq)).sum(1) + rest_a * np.log(rest_a / rest_b), 0))
        same.append(a["ids"][:, 0] == b["ids"][:, 0])
    kl, same = np.concatenate(kl), 100 * float(np.concatenate(same).mean())
    good = kl.mean() <= KL_MAX and same >= SAME_MIN
    print(f"{'OK' if good else 'WRONG'}: same first choice for {same:.1f} % of {len(kl):,} tokens, KL {kl.mean():.4f} (largest {kl.max():.2f})")
    return 0 if good else 1


def drawing(n=336):
    """A PNG: a red triangle on white, with a blue bar under it."""
    rows = bytearray()
    for y in range(n):
        rows.append(0)
        for x in range(n):
            half = (y - 60) * 0.55
            rows += b"\xd8\x1e\x1e" if 60 <= y < 230 and abs(x - n // 2) <= half else b"\x1e\x3c\xd8" if 265 <= y < 300 and 60 <= x < n - 60 else b"\xff\xff\xff"
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b"")


def picture(url="http://127.0.0.1:8093"):
    image = "data:image/png;base64," + base64.b64encode(drawing()).decode()
    body = {"model": "nemochonk-nano-95b-a7b", "temperature": 0, "max_tokens": 2000, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Which shapes are in this picture, and in which colours? One short sentence."}, {"type": "image_url", "image_url": {"url": image}}]}]}
    r = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=900) as f:
        text = " ".join((json.load(f)["choices"][0]["message"].get("content") or "").split())
    good = all(w in text.lower() for w in ("red", "triangle", "blue"))
    print(f"{'OK' if good else 'WRONG'}: {text[:200]!r}")
    return 0 if good else 1


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "answers":
        sys.exit(answers(*sys.argv[2:]))
    if len(sys.argv) in (2, 3) and sys.argv[1] == "picture":
        sys.exit(picture(*sys.argv[2:]))
    raise SystemExit(__doc__)
