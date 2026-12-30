"""Star field with the Milky Way, for the space scenes (numpy, runs in the main venv): python space_bg.py out.webp"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

W, H = 1240, 2200
rng = np.random.default_rng(12)


def fractal(shape, start=3, octaves=7, rough=0.56):
    out = np.zeros(shape); a = 1.0
    for o in range(octaves):
        n = start * 2 ** o
        g = rng.standard_normal((n * shape[0] // shape[1] + 3, n + 3))
        z = zoom(g, (shape[0] / (g.shape[0] - 2), shape[1] / (g.shape[1] - 2)), order=3)[:shape[0], :shape[1]]
        out += a * z; a *= rough
    out -= out.mean(); return out / out.std()


yy, xx = np.mgrid[0:H, 0:W].astype(float)
img = np.zeros((H, W, 3))
# Milky Way: a soft slanted band, broken up by dust lanes
d = (xx - W * 0.56) * 0.86 + (yy - H * 0.40) * 0.50
band = np.exp(-(d / 330) ** 2)
f1, f2 = fractal((H, W)), fractal((H, W), 4)
glow = band * np.clip(0.55 + 0.34 * f1, 0, 2)
dust = np.exp(-(d / 120 + 0.5 * f2) ** 2) * np.clip(0.6 + 0.4 * f1, 0, 1)
glow *= 1 - 0.72 * dust
img += glow[..., None] * np.array([0.115, 0.100, 0.130]) + (band ** 2 * np.clip(f2, 0, 2))[..., None] * np.array([0.060, 0.022, 0.050])
img += np.clip(fractal((H, W), 2, 5) * 0.5 + 0.35, 0, 1.4)[..., None] * np.array([0.004, 0.010, 0.026]) + np.array([0.003, 0.004, 0.010])
# stars: many faint, few bright, real colours, more of them in the band
n = 26000
x, y = rng.uniform(0, W, n), rng.uniform(0, H, n)
keep = rng.random(n) < 0.35 + 0.65 * band[y.astype(int), x.astype(int)]
x, y = x[keep], y[keep]
mag = rng.pareto(1.55, len(x)) * 0.05
tint = rng.choice(4, len(x), p=[0.45, 0.25, 0.2, 0.1])
cols = np.array([[1, 1, 1], [0.72, 0.83, 1.0], [1.0, 0.86, 0.68], [1.0, 0.70, 0.50]])[tint]
fine, soft = np.zeros_like(img), np.zeros_like(img)
np.add.at(fine, (y.astype(int), x.astype(int)), cols * np.minimum(mag, 2.4)[:, None] * 2.2)
big = mag > 0.65
np.add.at(soft, (y[big].astype(int), x[big].astype(int)), cols[big] * np.minimum(mag[big], 3)[:, None] * 26)
img += gaussian_filter(fine, (0.62, 0.62, 0)) * 1.5 + gaussian_filter(soft, (2.0, 2.0, 0)) * 0.55 + gaussian_filter(soft, (9, 9, 0)) * 0.55
img = 1 - np.exp(-img * 1.55)
img = np.clip(img, 0, 1) ** (1 / 2.2)
img += rng.normal(0, 0.0035, img.shape)      # a little grain so dark gradients do not band
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(sys.argv[1], quality=94, method=5)
