import math
import random
import numpy as np
from typing import List
from src.hw1.process_image import get_pixel, set_pixel, copy_image
from src.hw2.modify_image import bilinear_interpolate
from uwimg import Image, make_image, save_image
from src.hw3.harris_image import Point, Descriptor, harris_corner_detector, mark_corners

class Match:
    def __init__(self):
        self.p = Point()
        self.q = Point()
        self.ai = 0
        self.bi = 0
        self.distance = 0.0

# Comparator for matches
# Match a, b: objects to compare.
# returns: result of comparison, 0 if same, 1 if a > b, -1 if a < b.
def match_compare(a: Match, b: Match) -> int:
    if a.distance < b.distance: return -1
    elif a.distance > b.distance: return 1
    else: return 0

# Helper function to create 2d points.
# float x, y: coordinates of point.
# returns: the point.
def make_point(x: float, y: float) -> Point:
    p = Point()
    p.x = x
    p.y = y
    return p

# Place two images side by side on canvas, for drawing matching pixels.
# image a, b: images to place.
# returns: image with both a and b side-by-side.
def both_images(a: Image, b: Image):
    both = make_image(a.w + b.w, max(a.h, b.h), max(a.c, b.c))
    for k in range(a.c):
        for j in range(a.h):
            for i in range(a.w):
                set_pixel(both, i, j, k, get_pixel(a, i, j, k))

    for k in range(b.c):
        for j in range(b.h):
            for i in range(b.w):
                set_pixel(both, i + a.w, j, k, get_pixel(b, i, j, k))

    return both

# Draws lines between matching pixels in two images.
# image a, b: two images that have matches.
# List[Match] matches: list of matches between a and b.
# int n: number of matches.
# int inliers: number of inliers at beginning of matches, drawn in green.
# returns: image with matches drawn between a and b on same canvas.
def draw_matches(a: Image, b: Image, matches: List[Match], n: int, inliers: int):
    both = both_images(a, b)
    for i in range(n):
        bx = int(matches[i].p.x)
        ex = int(matches[i].q.x)
        by = int(matches[i].p.y)
        ey = int(matches[i].q.y)
        for j in range(bx, ex + a.w):
            r = int(float(j - bx) / (ex + a.w - bx) * (ey - by) + by)
            set_pixel(both, j, r, 0, 0.0 if i < inliers else 1.0)
            set_pixel(both, j, r, 1, 1.0 if i < inliers else 0.0)
            set_pixel(both, j, r, 2, 0.0)
    return both

# Draw the matches with inliers in green between two images.
# image a, b: two images to match.
# List[Match] m: matches list
def draw_inliers(a: Image, b: Image, H: np.ndarray, m: List[Match], n: int, thresh: float):
    inliers = model_inliers(H, m, n, thresh)
    lines = draw_matches(a, b, m, n, inliers)
    return lines

# Find corners, match them, and draw them between two images.
# image a, b: images to match.
# float sigma: gaussian for harris corner detector. Typical: 2
# float thresh: threshold for corner/no corner. Typical: 1-5
# int nms: window to perform nms on. Typical: 3
def find_and_draw_matches(a: Image, b: Image, sigma: float, thresh: float, nms: int):
    mn = [0]
    ad = harris_corner_detector(a, sigma, thresh, nms)
    bd = harris_corner_detector(b, sigma, thresh, nms)
    m = match_descriptors(ad, len(ad), bd, len(bd), mn)

    mark_corners(a, ad)
    mark_corners(b, bd)
    lines = draw_matches(a, b, m, mn[0], 0)
    return lines

# Calculates L1 distance between to floating point arrays.
# float array a, b: arrays to compare.
# int n: number of values in each array.
# returns: l1 distance between arrays (sum of absolute differences).
def l1_distance(a: np.ndarray, b: np.ndarray, n: int) -> float:
    return float(np.sum(np.abs(a - b)))

def match_descriptors(a: List[Descriptor], an: int, b: List[Descriptor], bn: int, mn: List[int]) -> List[Match]:
    m = [Match() for _ in range(an)]
    for j in range(an):
        best_dist = float('inf')
        best_idx = 0
        for i in range(bn):
            dist = l1_distance(a[j].data, b[i].data, a[j].n)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        m[j].ai = j
        m[j].bi = best_idx
        m[j].p = a[j].p
        m[j].q = b[best_idx].p
        m[j].distance = best_dist

    m.sort(key=lambda x: x.distance)
    
    count = 0
    seen = [False] * bn
    matches = []
    for match in m:
        if not seen[match.bi]:
            seen[match.bi] = True
            matches.append(match)
            count += 1
    
    mn[0] = count
    return matches

def project_point(H: np.ndarray, p: Point) -> Point:
    res = np.dot(H, [p.x, p.y, 1])
    if res[2] == 0:
        return make_point(0, 0)
    return make_point(res[0] / res[2], res[1] / res[2])

def point_distance(p: Point, q: Point) -> float:
    return math.sqrt((p.x - q.x)**2 + (p.y - q.y)**2)

def model_inliers(H: np.ndarray, m: List[Match], n: int, thresh: float) -> int:
    # Vectorized inlier counting
    P = np.array([[match.p.x, match.p.y, 1.0] for match in m[:n]]).T
    Q = np.array([[match.q.x, match.q.y] for match in m[:n]])
    
    P_prime_h = np.dot(H, P)
    mask = P_prime_h[2, :] != 0
    P_prime = np.zeros((n, 2))
    P_prime[mask, 0] = P_prime_h[0, mask] / P_prime_h[2, mask]
    P_prime[mask, 1] = P_prime_h[1, mask] / P_prime_h[2, mask]
    
    dists = np.sqrt(np.sum((P_prime - Q)**2, axis=1))
    inlier_mask = dists < thresh
    
    # Rearrange matches list
    inliers = []
    outliers = []
    for i in range(n):
        if inlier_mask[i]:
            inliers.append(m[i])
        else:
            outliers.append(m[i])
    
    count = len(inliers)
    m[:n] = inliers + outliers
    return count

def compute_homography(matches: List[Match], n: int) -> np.ndarray:
    M = np.zeros((n * 2, 8), dtype=np.float64)
    b = np.zeros((n * 2, 1), dtype=np.float64)

    for i in range(n):
        x  = matches[i].p.x
        y  = matches[i].p.y
        xp = matches[i].q.x
        yp = matches[i].q.y
        
        M[2*i] = [x, y, 1, 0, 0, 0, -x*xp, -y*xp]
        M[2*i+1] = [0, 0, 0, x, y, 1, -x*yp, -y*yp]
        b[2*i] = xp
        b[2*i+1] = yp

    try:
        a, _, _, _ = np.linalg.lstsq(M, b, rcond=None)
        H = np.zeros((3, 3), dtype=np.float64)
        H[0, 0], H[0, 1], H[0, 2] = a[0, 0], a[1, 0], a[2, 0]
        H[1, 0], H[1, 1], H[1, 2] = a[3, 0], a[4, 0], a[5, 0]
        H[2, 0], H[2, 1], H[2, 2] = a[6, 0], a[7, 0], 1.0
        return H
    except Exception:
        return None

def RANSAC(m: List[Match], n: int, thresh: float, k: int, cutoff: int) -> np.ndarray:
    best_inliers = -1
    Hb = np.eye(3, dtype=np.float64)
    
    if n < 4:
        return Hb

    # Pre-compute points for fast vector operations
    P_all = np.array([[match.p.x, match.p.y, 1.0] for match in m[:n]]).T
    Q_all = np.array([[match.q.x, match.q.y] for match in m[:n]])

    for i in range(k):
        # Pick 4 random indices
        indices = random.sample(range(n), 4)
        sample = [m[idx] for idx in indices]
        
        H = compute_homography(sample, 4)
        if H is None: continue
        
        # Fast inlier check using vectorized operations
        P_prime_h = np.dot(H, P_all)
        # Avoid division by zero
        w = P_prime_h[2, :]
        mask = w != 0
        
        P_prime = np.zeros((n, 2))
        P_prime[mask, 0] = P_prime_h[0, mask] / w[mask]
        P_prime[mask, 1] = P_prime_h[1, mask] / w[mask]
        
        dists_sq = np.sum((P_prime - Q_all)**2, axis=1)
        inliers_count = np.sum(dists_sq < thresh**2)
        
        if inliers_count > best_inliers:
            best_inliers = inliers_count
            # Refine using all current inliers
            # We need to find which ones are inliers to pass to compute_homography
            inlier_indices = np.where(dists_sq < thresh**2)[0]
            inlier_matches = [m[idx] for idx in inlier_indices]
            
            ref_H = compute_homography(inlier_matches, len(inlier_matches))
            if ref_H is not None:
                Hb = ref_H
                # Update best_inliers if the refined model is actually better
                # (usually it is, but let's be safe or just use it)
            else:
                Hb = H
                
            if best_inliers > cutoff:
                # Still need to rearrange m for the final output (draw_inliers uses it)
                model_inliers(Hb, m, n, thresh)
                return Hb
                
    # Final rearrangement for the best model found
    model_inliers(Hb, m, n, thresh)
    return Hb

def combine_images(a: Image, b: Image, H: np.ndarray):
    Hinv = np.linalg.inv(H)

    c1 = project_point(Hinv, make_point(0, 0))
    c2 = project_point(Hinv, make_point(b.w - 1, 0))
    c3 = project_point(Hinv, make_point(0, b.h - 1))
    c4 = project_point(Hinv, make_point(b.w - 1, b.h - 1))

    botright = make_point(max(a.w - 1, c1.x, c2.x, c3.x, c4.x), max(a.h - 1, c1.y, c2.y, c3.y, c4.y))
    topleft = make_point(min(0, c1.x, c2.x, c3.x, c4.x), min(0, c1.y, c2.y, c3.y, c4.y))

    dx = int(math.floor(topleft.x))
    dy = int(math.floor(topleft.y))
    w = int(math.ceil(botright.x)) - dx + 1
    h = int(math.ceil(botright.y)) - dy + 1

    if w > 10000 or h > 10000:
        print("output too big, stopping")
        return copy_image(a)

    c = make_image(w, h, a.c)

    for k in range(a.c):
        for j in range(a.h):
            for i in range(a.w):
                set_pixel(c, i - dx, j - dy, k, get_pixel(a, i, j, k))

    for j in range(c.h):
        for i in range(c.w):
            p = project_point(H, make_point(i + dx, j + dy))
            if 0 <= p.x < b.w and 0 <= p.y < b.h:
                for k in range(c.c):
                    val = bilinear_interpolate(b, p.x, p.y, k)
                    # Simple blending or overwrite. Overwrite b over a if it exists.
                    # Or check if c already has a value.
                    set_pixel(c, i, j, k, val)

    return c

def panorama_image(a: Image, b: Image, sigma: float = 2, thresh: float = 5, nms: int = 3, inlier_thresh: float = 3, iters: int = 10000, cutoff: int = 100, draw: int = 0):
    random.seed(10)
    mn = [0]

    ad = harris_corner_detector(a, sigma, thresh, nms)
    bd = harris_corner_detector(b, sigma, thresh, nms)

    m = match_descriptors(ad, len(ad), bd, len(bd), mn)

    H = RANSAC(m, mn[0], inlier_thresh, iters, cutoff)

    if draw:
        mark_corners(a, ad)
        mark_corners(b, bd)
        inlier_matches = draw_inliers(a, b, H, m, mn[0], inlier_thresh)
        save_image(inlier_matches, "output/inliers")

    comb = combine_images(a, b, H)
    return comb

def cylindrical_project(im: Image, f: float):
    w_cyl = int(2 * f * math.atan2(im.w / 2, f))
    h_cyl = im.h
    c = make_image(w_cyl, h_cyl, im.c)
    
    w_mid = im.w / 2
    h_mid = im.h / 2
    
    for j in range(h_cyl):
        for i in range(w_cyl):
            theta = (i - w_cyl / 2) / f
            h = (j - h_mid) / f
            
            x_hat = math.sin(theta)
            y_hat = h
            z_hat = math.cos(theta)
            
            x = f * x_hat / z_hat + w_mid
            y = f * y_hat / z_hat + h_mid
            
            if 0 <= x < im.w and 0 <= y < im.h:
                for k in range(im.c):
                    val = bilinear_interpolate(im, x, y, k)
                    set_pixel(c, i, j, k, val)
    return c