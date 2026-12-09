"""COCO compressed RLE encode / decode.

The annotation format used by the HVS/DeepInsight pipeline stores every mask as
COCO *compressed* RLE:

    {"size": [height, width], "counts": "<string>"}

pycocotools is used when it is installed (fast C implementation).  A pure
numpy/python implementation of the exact same encoding is used as fallback so
the labeling tool works on machines where pycocotools cannot be built.
"""
from __future__ import annotations

import numpy as np

try:  # optional fast path
    from pycocotools import mask as _mask_utils  # type: ignore
except Exception:  # pragma: no cover - depends on environment
    _mask_utils = None


# ----------------------------------------------------------------------------
# pure python implementation (mirrors maskApi.c rleToString / rleFrString)
# ----------------------------------------------------------------------------
def _counts_to_string(counts) -> str:
    out = []
    prev2 = 0  # counts[i-2]
    prev1 = 0  # counts[i-1]
    for i, c in enumerate(counts):
        x = int(c)
        if i > 2:
            x -= prev2
        prev2, prev1 = prev1, int(c)
        more = True
        while more:
            ch = x & 0x1F
            x >>= 5
            more = (x != -1) if (ch & 0x10) else (x != 0)
            if more:
                ch |= 0x20
            out.append(chr(ch + 48))
    return "".join(out)


def _string_to_counts(s: str) -> list[int]:
    counts: list[int] = []
    p = 0
    n = len(s)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def _mask_to_counts(mask: np.ndarray) -> list[int]:
    """Column-major run lengths, starting with a run of zeros."""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    flat = (flat > 0).astype(np.int8)
    if flat.size == 0:
        return [0]
    change = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [flat.size]))
    runs = (ends - starts).tolist()
    if flat[0] == 1:  # RLE must start with a zero run
        runs = [0] + runs
    return runs


def _counts_to_mask(counts, height: int, width: int) -> np.ndarray:
    total = height * width
    flat = np.zeros(total, dtype=np.uint8)
    pos = 0
    val = 0
    for run in counts:
        run = int(run)
        if val:
            flat[pos:min(pos + run, total)] = 1
        pos += run
        val ^= 1
        if pos >= total:
            break
    return flat.reshape((height, width), order="F")


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
def encode(mask: np.ndarray) -> dict:
    """Binary mask [H,W] -> {"size": [H, W], "counts": str}."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    h, w = mask.shape
    m8 = (mask > 0).astype(np.uint8)
    if _mask_utils is not None:
        rle = _mask_utils.encode(np.asfortranarray(m8))
        counts = rle["counts"]
        if isinstance(counts, bytes):
            counts = counts.decode("ascii")
        return {"size": [int(h), int(w)], "counts": counts}
    return {"size": [int(h), int(w)], "counts": _counts_to_string(_mask_to_counts(m8))}


def decode(rle: dict, height: int | None = None, width: int | None = None) -> np.ndarray:
    """{"size": [H, W], "counts": str|list} -> uint8 mask [H, W] with values 0/1.

    If the RLE size differs from (height, width) the mask is resized (nearest).
    """
    size = rle.get("size")
    counts = rle.get("counts")
    if isinstance(size, (list, tuple)) and len(size) >= 2:
        h, w = int(size[0]), int(size[1])
    else:
        if height is None or width is None:
            raise ValueError("RLE has no size and no fallback size was given")
        h, w = int(height), int(width)

    if isinstance(counts, (list, tuple)):
        mask = _counts_to_mask(counts, h, w)
    else:
        if isinstance(counts, bytes):
            counts = counts.decode("ascii")
        if _mask_utils is not None:
            mask = _mask_utils.decode({"size": [h, w], "counts": counts.encode("ascii")})
            if mask.ndim == 3:
                mask = np.any(mask > 0, axis=2)
            mask = (mask > 0).astype(np.uint8)
        else:
            mask = _counts_to_mask(_string_to_counts(counts), h, w)

    if height is not None and width is not None and (mask.shape != (int(height), int(width))):
        import cv2

        mask = cv2.resize(mask, (int(width), int(height)), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(mask, dtype=np.uint8)


def area(rle: dict) -> int:
    return int(decode(rle).sum())


def bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    """Tight [x, y, w, h] of the non-zero pixels, or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def using_pycocotools() -> bool:
    return _mask_utils is not None
