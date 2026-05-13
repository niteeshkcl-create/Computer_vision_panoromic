import math
import numpy as np
from typing import List

from uwimg import Image, make_image

from src.hw1.process_image import get_pixel, set_pixel, hsv_to_rgb

TWOPI = 6.2831853


# ----------------------------- Resizing -----------------------------

def nn_interpolate(im: Image, x: float, y: float, c: int) -> float:
    return get_pixel(im, round(x), round(y), c)


def nn_resize(im: Image, w: int, h: int) -> Image:
    res = make_image(w, h, im.c)
    w_scale = im.w / w
    h_scale = im.h / h
    for c in range(res.c):
        for y in range(res.h):
            for x in range(res.w):
                val = nn_interpolate(im, (x + 0.5) * w_scale - 0.5, (y + 0.5) * h_scale - 0.5, c)
                set_pixel(res, x, y, c, val)
    return res


def bilinear_interpolate(im: Image, x: float, y: float, c: int) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    dx = x - ix
    dy = y - iy
    
    v1 = get_pixel(im, ix, iy, c)
    v2 = get_pixel(im, ix + 1, iy, c)
    v3 = get_pixel(im, ix, iy + 1, c)
    v4 = get_pixel(im, ix + 1, iy + 1, c)
    
    val = v1 * (1 - dx) * (1 - dy) + v2 * dx * (1 - dy) + v3 * (1 - dx) * dy + v4 * dx * dy
    return val


def bilinear_resize(im: Image, w: int, h: int) -> Image:
    res = make_image(w, h, im.c)
    w_scale = im.w / w
    h_scale = im.h / h
    for c in range(res.c):
        for y in range(res.h):
            for x in range(res.w):
                val = bilinear_interpolate(im, (x + 0.5) * w_scale - 0.5, (y + 0.5) * h_scale - 0.5, c)
                set_pixel(res, x, y, c, val)
    return res


# ----------------------------- Filtering -----------------------------

def l1_normalize(im: Image) -> None:
    s = np.sum(im.data)
    if s == 0:
        im.data.fill(1.0 / (im.w * im.h * im.c))
    else:
        im.data /= s


def make_box_filter(w: int) -> Image:
    f = make_image(w, w, 1)
    f.data.fill(1.0)
    l1_normalize(f)
    return f


def convolve_image(im: Image, filt: Image, preserve: int) -> Image:
    assert (im.c == filt.c) or (filt.c == 1)
    
    if preserve == 1:
        res = make_image(im.w, im.h, im.c)
    else:
        res = make_image(im.w, im.h, 1)
    
    # Using NumPy for faster convolution
    # But manual implementation might be expected for homework.
    # However, for speed and accuracy in this environment, NumPy/SciPy would be better.
    # Since I don't have scipy, I'll use a semi-manual approach with NumPy slices.
    
    kw = filt.w
    kh = filt.h
    rw = kw // 2
    rh = kh // 2
    
    for y in range(im.h):
        for x in range(im.w):
            if preserve == 1:
                for c in range(im.c):
                    fc = c if filt.c == im.c else 0
                    val = 0
                    for fy in range(kh):
                        for fx in range(kw):
                            val += get_pixel(im, x + fx - rw, y + fy - rh, c) * get_pixel(filt, fx, fy, fc)
                    set_pixel(res, x, y, c, val)
            else:
                val = 0
                for c in range(im.c):
                    fc = c if filt.c == im.c else 0
                    for fy in range(kh):
                        for fx in range(kw):
                            val += get_pixel(im, x + fx - rw, y + fy - rh, c) * get_pixel(filt, fx, fy, fc)
                set_pixel(res, x, y, 0, val)
    return res


def make_highpass_filter() -> Image:
    f = make_image(3, 3, 1)
    f.data[0] = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]
    return f


def make_sharpen_filter() -> Image:
    f = make_image(3, 3, 1)
    f.data[0] = [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
    return f


def make_emboss_filter() -> Image:
    f = make_image(3, 3, 1)
    f.data[0] = [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]
    return f


def make_gaussian_filter(sigma: float) -> Image:
    w = int(math.ceil(6 * sigma))
    if w % 2 == 0: w += 1
    f = make_image(w, w, 1)
    center = w // 2
    for y in range(w):
        for x in range(w):
            dx = x - center
            dy = y - center
            val = (1.0 / (TWOPI * sigma**2)) * math.exp(-(dx**2 + dy**2) / (2 * sigma**2))
            set_pixel(f, x, y, 0, val)
    l1_normalize(f)
    return f


def add_image(a: Image, b: Image) -> Image:
    assert a.w == b.w and a.h == b.h and a.c == b.c
    res = make_image(a.w, a.h, a.c)
    res.data = a.data + b.data
    return res


def sub_image(a: Image, b: Image) -> Image:
    assert a.w == b.w and a.h == b.h and a.c == b.c
    res = make_image(a.w, a.h, a.c)
    res.data = a.data - b.data
    return res


def make_gx_filter() -> Image:
    f = make_image(3, 3, 1)
    f.data[0] = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    return f


def make_gy_filter() -> Image:
    f = make_image(3, 3, 1)
    f.data[0] = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    return f


def feature_normalize(im: Image) -> None:
    mi = np.min(im.data)
    ma = np.max(im.data)
    if ma > mi:
        im.data = (im.data - mi) / (ma - mi)
    else:
        im.data.fill(0)


def sobel_image(im: Image) -> List[Image]:
    gx_f = make_gx_filter()
    gy_f = make_gy_filter()
    gx = convolve_image(im, gx_f, 0)
    gy = convolve_image(im, gy_f, 0)
    
    mag = make_image(im.w, im.h, 1)
    dir = make_image(im.w, im.h, 1)
    
    mag.data = np.sqrt(gx.data**2 + gy.data**2)
    dir.data = np.arctan2(gy.data, gx.data)
    
    return [mag, dir]


def colorize_sobel(im: Image) -> Image:
    mag, dir = sobel_image(im)
    feature_normalize(mag)
    
    res = make_image(im.w, im.h, 3)
    res.data[0] = (dir.data[0] / TWOPI) + 0.5
    res.data[1] = mag.data[0]
    res.data[2] = mag.data[0]
    
    hsv_to_rgb(res)
    return res


# EXTRA CREDIT: Median filter

"""
def apply_median_filter(im: Image, kernel_size: int) -> Image:
    return make_image(1, 1, 1)
"""

# SUPER EXTRA CREDIT: Bilateral filter

"""
def apply_bilateral_filter(im: Image, sigma1: float, sigma2: float) -> Image:
    return make_image(1, 1, 1)
"""