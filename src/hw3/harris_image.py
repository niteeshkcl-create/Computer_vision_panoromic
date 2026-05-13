import math
import numpy as np
from typing import List
from src.hw1.process_image import get_pixel, set_pixel, copy_image
from src.hw2.modify_image import make_gaussian_filter, make_gx_filter, make_gy_filter, convolve_image
from uwimg import make_image

class Point:
    def __init__(self, x: float = 0, y: float = 0):
        self.x = x
        self.y = y

class Descriptor:
    def __init__(self):
        self.p = Point()
        self.data = None
        self.n = 0

# Create a feature descriptor for an index in an image.
# image im: source image.
# int i: index in image for the pixel we want to describe.
# returns: descriptor for that index.
def describe_index(im, i: int) -> Descriptor:
    w = 5
    d = Descriptor()
    d.p.x = i % im.w
    d.p.y = i // im.w
    d.data = np.zeros(w * w * im.c, dtype=np.float32)
    d.n = w * w * im.c
    count = 0
    # If you want you can experiment with other descriptors
    # This subtracts the central value from neighbors
    # to compensate some for exposure/lighting changes.
    for c in range(im.c):
        cval = im.data[c, i // im.w, i % im.w]
        for dx in range(-(w // 2), (w + 1) // 2):
            for dy in range(-(w // 2), (w + 1) // 2):
                val = get_pixel(im, (i % im.w) + dx, (i // im.w) + dy, c)
                d.data[count] = cval - val
                count += 1
    return d

# Marks the spot of a point in an image.
# image im: image to mark.
# ponit p: spot to mark in the image.
def mark_spot(im, p: Point) -> None:
    x = int(p.x)
    y = int(p.y)
    for i in range(-9, 10):
        set_pixel(im, x + i, y, 0, 1.0)
        set_pixel(im, x, y + i, 0, 1.0)
        set_pixel(im, x + i, y, 1, 0.0)
        set_pixel(im, x, y + i, 1, 0.0)
        set_pixel(im, x + i, y, 2, 1.0)
        set_pixel(im, x, y + i, 2, 1.0)

# Marks corners denoted by an array of descriptors.
# image im: image to mark.
# descriptor *d: corners in the image.
# int n: number of descriptors to mark.
def mark_corners(im, d: List[Descriptor]) -> None:
    for i in range(len(d)):
        mark_spot(im, d[i].p)

# Creates a 1d Gaussian filter.
# float sigma: standard deviation of Gaussian.
# returns: single row image of the filter.
def make_1d_gaussian(sigma: float):
    w = int(math.ceil(6 * sigma))
    if w % 2 == 0: w += 1
    f = make_image(w, 1, 1)
    center = w // 2
    for x in range(w):
        dx = x - center
        val = (1.0 / (math.sqrt(2 * math.pi) * sigma)) * math.exp(-(dx**2) / (2 * sigma**2))
        set_pixel(f, x, 0, 0, val)
    
    # Normalize manually because l1_normalize is in modify_image which we import from
    s = np.sum(f.data)
    if s != 0: f.data /= s
    return f

def smooth_image(im, sigma: float):
    f = make_1d_gaussian(sigma)
    f_vert = make_image(1, f.w, 1)
    f_vert.data[0, :, 0] = f.data[0, 0, :]
    
    temp = convolve_image(im, f, 1)
    res = convolve_image(temp, f_vert, 1)
    return res

def structure_matrix(im, sigma: float):
    gx_f = make_gx_filter()
    gy_f = make_gy_filter()
    
    # Sobel derivatives (1-channel output)
    ix = convolve_image(im, gx_f, 0)
    iy = convolve_image(im, gy_f, 0)
    
    # Measures
    ix2 = make_image(im.w, im.h, 1)
    iy2 = make_image(im.w, im.h, 1)
    ixiy = make_image(im.w, im.h, 1)
    
    ix2.data = ix.data * ix.data
    iy2.data = iy.data * iy.data
    ixiy.data = ix.data * iy.data
    
    # Smooth
    ix2 = smooth_image(ix2, sigma)
    iy2 = smooth_image(iy2, sigma)
    ixiy = smooth_image(ixiy, sigma)
    
    S = make_image(im.w, im.h, 3)
    S.data[0] = ix2.data[0]
    S.data[1] = iy2.data[0]
    S.data[2] = ixiy.data[0]
    return S

def cornerness_response(S):
    R = make_image(S.w, S.h, 1)
    ix2 = S.data[0]
    iy2 = S.data[1]
    ixiy = S.data[2]
    
    det = ix2 * iy2 - ixiy * ixiy
    trace = ix2 + iy2
    alpha = 0.06
    R.data[0] = det - alpha * (trace * trace)
    return R

def nms_image(im, w: int):
    r = copy_image(im)
    for y in range(im.h):
        for x in range(im.w):
            val = get_pixel(im, x, y, 0)
            for dy in range(-w, w + 1):
                for dx in range(-w, w + 1):
                    if get_pixel(im, x + dx, y + dy, 0) > val:
                        set_pixel(r, x, y, 0, -999999)
                        break
                else: continue
                break
    return r

def harris_corner_detector(im, sigma: float, thresh: float, nms: int) -> List[Descriptor]:
    # Calculate structure matrix
    S = structure_matrix(im, sigma)

    # Estimate cornerness
    R = cornerness_response(S)

    # Run NMS on the responses
    Rnms = nms_image(R, nms)

    indices = np.where(Rnms.data[0] > thresh)
    count = len(indices[0])

    d = []
    for i in range(count):
        y, x = indices[0][i], indices[1][i]
        idx = y * im.w + x
        d.append(describe_index(im, idx))

    return d

# Find and draw corners on an image.
# image im: input image.
# float sigma: std. dev for harris.
# float thresh: threshold for cornerness.
# int nms: distance to look for local-maxes in response map.
def detect_and_draw_corners(im, sigma: float, thresh: float, nms: int) -> None:
    d = harris_corner_detector(im, sigma, thresh, nms)
    mark_corners(im, d)