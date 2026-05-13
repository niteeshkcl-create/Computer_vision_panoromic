import math
import numpy as np
from uwimg import Image, make_image


def get_pixel(im: Image, x: int, y: int, c: int) -> float:
    x = max(0, min(im.w - 1, int(x)))
    y = max(0, min(im.h - 1, int(y)))
    c = max(0, min(im.c - 1, int(c)))
    return float(im.data[c, y, x])


def set_pixel(im: Image, x: int, y: int, c: int, v: float) -> None:
    if x < 0 or x >= im.w or y < 0 or y >= im.h or c < 0 or c >= im.c:
        return
    im.data[c, y, x] = v


def copy_image(im: Image) -> Image:
    copy = make_image(im.w, im.h, im.c)
    copy.data = np.copy(im.data)
    return copy


def rgb_to_grayscale(im: Image) -> Image:
    assert im.c == 3
    gray = make_image(im.w, im.h, 1)
    gray.data[0] = 0.299 * im.data[0] + 0.587 * im.data[1] + 0.114 * im.data[2]
    return gray


def shift_image(im: Image, c: int, v: float) -> None:
    im.data[c] += v


def clamp_image(im: Image) -> None:
    np.clip(im.data, 0, 1, out=im.data)


# These might be handy
def three_way_max(a: float, b: float, c: float) -> float:
    return (a if a > b else b) if ((a if a > b else b) > c) else c


def three_way_min(a: float, b: float, c: float) -> float:
    return (a if a < b else b) if ((a if a < b else b) < c) else c


def rgb_to_hsv(im: Image) -> None:
    assert im.c == 3
    r = im.data[0]
    g = im.data[1]
    b = im.data[2]
    
    v = np.max(im.data, axis=0)
    m = np.min(im.data, axis=0)
    c = v - m
    
    s = np.zeros_like(v)
    mask = v != 0
    s[mask] = c[mask] / v[mask]
    
    h = np.zeros_like(v)
    
    mask_c = c != 0
    mask_r = mask_c & (v == r)
    mask_g = mask_c & (~mask_r) & (v == g)
    mask_b = mask_c & (~mask_r) & (~mask_g) & (v == b)
    
    h[mask_r] = (g[mask_r] - b[mask_r]) / c[mask_r]
    h[mask_g] = (b[mask_g] - r[mask_g]) / c[mask_g] + 2
    h[mask_b] = (r[mask_b] - g[mask_b]) / c[mask_b] + 4
    
    h /= 6
    h %= 1.0
    
    im.data[0] = h
    im.data[1] = s
    im.data[2] = v


def hsv_to_rgb(im: Image) -> None:
    assert im.c == 3
    h = im.data[0] * 6
    s = im.data[1]
    v = im.data[2]
    
    c = v * s
    x = c * (1 - np.abs(h % 2 - 1))
    m = v - c
    
    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)
    
    mask0 = (h >= 0) & (h < 1)
    mask1 = (h >= 1) & (h < 2)
    mask2 = (h >= 2) & (h < 3)
    mask3 = (h >= 3) & (h < 4)
    mask4 = (h >= 4) & (h < 5)
    mask5 = (h >= 5) & (h < 6)
    
    r[mask0], g[mask0], b[mask0] = c[mask0], x[mask0], 0
    r[mask1], g[mask1], b[mask1] = x[mask1], c[mask1], 0
    r[mask2], g[mask2], b[mask2] = 0, c[mask2], x[mask2]
    r[mask3], g[mask3], b[mask3] = 0, x[mask3], c[mask3]
    r[mask4], g[mask4], b[mask4] = x[mask4], 0, c[mask4]
    r[mask5], g[mask5], b[mask5] = c[mask5], 0, x[mask5]
    
    im.data[0] = r + m
    im.data[1] = g + m
    im.data[2] = b + m