"""Host-side packing of tensors and parameters into the kernels' layouts (see cvk_common.h).

Activations [C,H,W] <-> [C/8][H][W][8]. Dense weights [OC,IC,k,k] -> [OC/8][IC/8][tap][8 ic][8 oc]. Depthwise
weights [C,1,k,k] -> [C/8][tap][8 px][8 c] (the 8 channel taps repeated for each of the 8 pixels of a tile).
Per-channel int32 vectors (bias, mult) are replicated across the 8 pixels of a tile: [C/8][8 px][8 c].
"""
from __future__ import annotations

import numpy as np


def pack_act(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    assert c % 8 == 0
    return np.ascontiguousarray(x.reshape(c // 8, 8, h, w).transpose(0, 2, 3, 1))


def unpack_act(b: np.ndarray, c: int, h: int, w: int) -> np.ndarray:
    return np.ascontiguousarray(b.reshape(c // 8, h, w, 8).transpose(0, 3, 1, 2).reshape(c, h, w))


def split_parity(x: np.ndarray) -> np.ndarray:
    """[C,H,W] -> [C,H,2,ceil(W/2)] with the even then the odd columns (the input of the stride-2 kernels)."""
    c, h, w = x.shape
    wh = (w + 1) // 2
    out = np.zeros((c, h, 2, wh), x.dtype)
    out[:, :, 0, : len(range(0, w, 2))] = x[:, :, 0::2]
    out[:, :, 1, : len(range(1, w, 2))] = x[:, :, 1::2]
    return out.reshape(c, h * 2, wh)  # rows of 2 planes: row y even plane at 2y, odd plane at 2y+1


def tile_vec(v: np.ndarray) -> np.ndarray:
    """int32 [C] -> [C/8][8 px][8 c] (as a flat int32 array)."""
    c = len(v)
    return np.ascontiguousarray(np.broadcast_to(np.asarray(v, np.int32).reshape(c // 8, 1, 8), (c // 8, 8, 8)))


def aux_blob(bias: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """Per channel block: bias tile (64 x int32) then mult tile (64 x int32)."""
    t = np.stack([tile_vec(bias), tile_vec(mult)], axis=1)  # [C/8][2][8][8]
    return t.reshape(-1)


def conv_weights(wq: np.ndarray) -> np.ndarray:
    """int8 [OC, IC, k, k] -> [OC/8][IC/8][k*k][8 ic][8 oc]."""
    oc, ic, k, _ = wq.shape
    w = wq.reshape(oc // 8, 8, ic // 8, 8, k * k)  # [ob, o8, ib, i8, tap]
    return np.ascontiguousarray(w.transpose(0, 2, 4, 3, 1))


def dw_weights(wq: np.ndarray) -> np.ndarray:
    """int8 [C, 1, k, k] -> [C/8][k*k][8 px][8 c]."""
    c, _, k, _ = wq.shape
    w = wq.reshape(c // 8, 8, k * k).transpose(0, 2, 1)  # [cb, tap, c8]
    return np.ascontiguousarray(np.broadcast_to(w[:, :, None, :], (c // 8, k * k, 8, 8)))


def conv_blob(q) -> np.ndarray:
    """The weights blob of a dense QLayer as bytes: packed weights, then the aux tiles."""
    return np.concatenate([conv_weights(q.wq).reshape(-1).view(np.uint8), aux_blob(q.bias, q.mult).view(np.uint8)])


def dw_blob(q) -> np.ndarray:
    return np.concatenate([dw_weights(q.wq).reshape(-1).view(np.uint8), aux_blob(q.bias, q.mult).view(np.uint8)])


def tap_expand(xp: np.ndarray, stride: int, w: int) -> np.ndarray:
    """Zero-padded [C, R, Wp] -> [C, R*3, W]: row r's copy dx holds padded columns stride*j + dx (j < W), the input
    of the aligned (CVK_TAPX) 3x3 kernel."""
    c, r, _ = xp.shape
    out = np.zeros((c, r, 3, w), xp.dtype)
    for dx in range(3):
        out[:, :, dx, :] = xp[:, :, dx : dx + stride * (w - 1) + 1 : stride]
    return out.reshape(c, r * 3, w)
