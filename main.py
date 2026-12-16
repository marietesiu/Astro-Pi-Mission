"""ISS ground displacement and orbital speed from photos of the Earth (Astro Pi).

Each new photo is compared with the previous one in a single pass that gives
both quantities for that pair:

Displacement (pinhole camera pointing straight down):
    GSD = h * w_sensor / (f * N_px)        metres of ground per pixel
    d   = |movement of the image centre| * GSD
    The movement is a least-squares similarity transform (rotation + zoom +
    translation) fitted by RANSAC to SIFT matches.

Speed. Velocity is the derivative of position, v = dx/dt. Chaining the pair
steps gives position x(t); the speed is its least-squares slope, which uses
every timestamp once instead of differencing noisy pairs:
    V = sum((t - t_mean)(x - x_mean)) / sum((t - t_mean)^2)

The camera sees the ground move relative to the ISS, but the ground turns east
at u = omega_E R cos(lat). With inclination i the track's angle to east obeys
cos(psi) = cos(i) / cos(lat) (Clairaut); solving |v e_track - u e_east| = m
for the ISS ground speed v gives
    v = omega_E R cos i + sqrt(m^2 - (omega_E R)^2 (cos^2 lat - cos^2 i))
(about +0.29 km/s, ~4 % lost if ignored). The ISS flies on radius R + h at the
same angular speed as its ground point, so v_iss = v (R + h) / R.

On the Astro Pi it takes photos; elsewhere it analyses the *.jpg files next to
it using their EXIF times. Writes result.txt (km/s, 5 significant figures) and
returns a Result. No printing, no logging. Python 3.13.
"""

from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from math import cos, hypot, nan, radians, sqrt
from pathlib import Path
from statistics import median
from time import monotonic, sleep
from typing import NamedTuple

import cv2
import numpy as np

_T0 = monotonic()          # program start, for the hard deadline

HERE = Path(__file__).parent.resolve()

# Run schedule
RUN_SECONDS = 540          # whole run from program start, rule: under 600 s
PHOTO_EVERY = 15.0         # seconds between photos
MAX_PHOTOS = 40            # rule: at most 42 images
PHOTO_MARGIN = 20.0        # time kept for analysing the last photo
USE_ORBIT = True           # astro_pi_orbit live altitude (fixes ~2.5 % error)

# Camera and Earth
FOCAL_LENGTH_MM = 5.0      # HQ camera with 5 mm lens
SENSOR_WIDTH_MM = 6.287    # IMX477 active width: 4056 px * 1.55 um
ALTITUDE_M = 420_000.0     # fallback when no live altitude is available
EARTH_RADIUS_M = 6_371_000.0
EARTH_OMEGA = 7.2921159e-5          # rad/s, sidereal rotation
COS_I = cos(radians(51.64))         # ISS orbit inclination

# Image analysis
REDUCE = 4                 # decode JPEG at 1/REDUCE size (1, 2, 4 or 8): 4056 -> 1014 px
DARK_LEVEL = 25            # mean grey level below this = night, skip
N_FEATURES = 1500
RATIO = 0.75               # Lowe ratio test
STATIC_PX = 3.0            # matches that move less than this are ISS hardware
RANSAC_PX = 1.5            # inlier threshold, decoded pixels
MIN_INLIERS = 15
MAX_ZOOM_ERROR = 0.05      # fitted zoom must be within 5 % of 1
OUTLIER_K = 3.0            # pairs further than 3 robust sigmas are dropped

# libjpeg decodes straight to the smaller size (DCT scaling): much faster than
# decoding 12 MP and resizing. EXIF rotation is ignored so the image width is
# always the sensor width the GSD formula assumes.
_READ = {1: cv2.IMREAD_GRAYSCALE,
         2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
         4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
         8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[REDUCE] | cv2.IMREAD_IGNORE_ORIENTATION

if hasattr(cv2, "SIFT_create"):
    _detector = cv2.SIFT_create(nfeatures=N_FEATURES)
    _matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 64})
else:  # very old OpenCV
    _detector = cv2.ORB_create(nfeatures=N_FEATURES)
    _matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

type Frame = tuple[Path, float, float, float | None]  # photo, time s, altitude m, latitude rad


class Features(NamedTuple):
    pts: np.ndarray        # (n, 2) float32 sub-pixel keypoint positions
    des: np.ndarray        # descriptors
    width: int             # decoded image width, pixels
    centre: tuple          # decoded image centre (x, y)


class Result(NamedTuple):
    speed_kms: float           # ISS orbital speed
    uncertainty_kms: float     # 1-sigma standard error of the speed
    displacement_km: float     # total ground displacement measured from photos
    pairs: int                 # photo pairs used


# ---------------------------------------------------------------------------
# Displacement
# ---------------------------------------------------------------------------
def gsd(width_px: int, altitude_m: float = ALTITUDE_M) -> float:
    """Metres of ground covered by one pixel of an image width_px wide."""
    return altitude_m * SENSOR_WIDTH_MM / (FOCAL_LENGTH_MM * width_px)


def features(path) -> Features | None:
    """Keypoints of one photo, or None if it is unreadable, dark or bare."""
    img = cv2.imread(str(path), _READ)
    if img is None or img.mean() < DARK_LEVEL:
        return None
    kp, des = _detector.detectAndCompute(img, None)
    if des is None or len(kp) < MIN_INLIERS:
        return None
    h, w = img.shape
    return Features(cv2.KeyPoint_convert(kp), des, w, ((w - 1) / 2, (h - 1) / 2))


def shift_px(a: Features, b: Features) -> float | None:
    """How far the image centre moved from a to b, in decoded pixels."""
    pairs = _matcher.knnMatch(a.des, b.des, k=2)
    good = [p[0] for p in pairs
            if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None

    src = a.pts[[m.queryIdx for m in good]]
    dst = b.pts[[m.trainIdx for m in good]]
    moving = np.hypot(*(dst - src).T) > STATIC_PX   # ground always moves
    src, dst = src[moving], dst[moving]
    if len(src) < MIN_INLIERS:
        return None

    m, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX,
        maxIters=2000, confidence=0.999, refineIters=10)
    if m is None or int(inliers.sum()) < MIN_INLIERS:
        return None
    if abs(sqrt(abs(np.linalg.det(m[:, :2]))) - 1) > MAX_ZOOM_ERROR:
        return None

    cx, cy = a.centre
    return hypot(m[0, 0] * cx + m[0, 1] * cy + m[0, 2] - cx,
                 m[1, 0] * cx + m[1, 1] * cy + m[1, 2] - cy)


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
def _inertial(m: float, lat: float | None) -> float:
    """Ground-track speed in space from the speed m seen against the ground."""
    u = EARTH_OMEGA * EARTH_RADIUS_M
    c2 = cos(lat) ** 2 if lat is not None else (1 + COS_I ** 2) / 2  # mid value
    return u * COS_I + sqrt(max(m * m - u * u * (c2 - COS_I ** 2), 0.0))


def _fit(steps) -> Result | None:
    """Pooled least-squares slope of position against time.

    steps: (t_a, t_b, orbital step m, ground displacement m) per photo pair.
    """
    if not steps:
        return None
    v = [s / (tb - ta) for ta, tb, s, _ in steps]
    keep = [True] * len(v)
    if len(v) >= 3:
        m = median(v)
        limit = OUTLIER_K * 1.4826 * median(abs(x - m) for x in v) or float("inf")
        keep = [abs(x - m) <= limit for x in v]

    # Chain consecutive good steps into segments of (t, x); a dropped or
    # missing step starts a new segment with its own offset.
    segments, last, ground = [], None, 0.0
    for (ta, tb, s, d), ok in zip(steps, keep):
        if not ok:
            last = None
            continue
        ground += d
        if ta != last:
            segments.append([(ta, 0.0)])
        segments[-1].append((tb, segments[-1][-1][1] + s))
        last = tb

    sxx = sxy = 0.0
    centred = []
    for seg in segments:
        tm = sum(t for t, _ in seg) / len(seg)
        xm = sum(x for _, x in seg) / len(seg)
        for t, x in seg:
            centred.append((t - tm, x - xm))
            sxx += (t - tm) ** 2
            sxy += (t - tm) * (x - xm)
    speed = sxy / sxx
    dof = len(centred) - len(segments) - 1
    sse = sum((x - speed * t) ** 2 for t, x in centred)
    err = sqrt(sse / dof / sxx) if dof > 0 else nan
    return Result(speed / 1000, err / 1000, ground / 1000, sum(keep))


def estimate(frames: Iterable[Frame]) -> Result | None:
    """Displacement and speed from a stream of (photo, time, altitude, latitude)."""
    steps, prev = [], None
    for path, t, alt, lat in frames:
        try:
            f = features(path)
        except Exception:
            f = None
        if f is None:
            continue
        if prev is not None:
            fa, ta, ha, la = prev
            try:
                px = shift_px(fa, f)
            except Exception:
                px = None
            if px is not None and t > ta:
                h, dt = (ha + alt) / 2, t - ta
                d = px * gsd(f.width, h)                          # displacement
                mid_lat = None if la is None or lat is None else (la + lat) / 2
                v = _inertial(d / dt, mid_lat) * (EARTH_RADIUS_M + h) / EARTH_RADIUS_M
                steps.append((ta, t, v * dt, d))                  # speed step
        prev = (f, t, alt, lat)
    return _fit(steps)


# ---------------------------------------------------------------------------
# Photo sources
# ---------------------------------------------------------------------------
def _position():
    """Live (altitude m, latitude rad) from astro_pi_orbit."""
    try:
        if not USE_ORBIT:
            raise ImportError
        from astro_pi_orbit import ISS
        iss = ISS() if isinstance(ISS, type) else ISS
    except Exception:
        return lambda: (ALTITUDE_M, None)

    def live():
        try:
            p = iss.coordinates()
            return float(p.elevation.m), float(p.latitude.radians)
        except Exception:
            return ALTITUDE_M, None
    return live


def _camera():
    try:
        from picamzero import Camera
        return Camera()
    except Exception:
        return None


def camera_frames(cam) -> Iterator[Frame]:
    """Photos on a fixed schedule; each is analysed while waiting for the next.

    Uses the real clock from program start, so slow analysis can never push
    the run past RUN_SECONDS.
    """
    position = _position()
    last_shot = _T0 + RUN_SECONDS - PHOTO_MARGIN
    first = monotonic()
    for n in range(MAX_PHOTOS):
        due = max(first + n * PHOTO_EVERY, monotonic())
        if due > last_shot:
            return
        wait = due - monotonic()
        if wait > 0:
            sleep(wait)
        path = HERE / f"photo_{n:03d}.jpg"
        t = monotonic()  # exposure starts here; JPEG saving after is variable
        try:
            cam.take_photo(str(path))
        except Exception:
            continue
        yield (path, t, *position())


def _exif_time(path) -> float | None:
    try:
        from PIL import Image
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
        stamp = sub.get(36867) or exif.get(306)                             # DateTimeOriginal
        frac = "".join(c for c in str(sub.get(37521, "")) if c.isdigit())  # SubSecTimeOriginal
        t = datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return t.timestamp() + (float("0." + frac) if frac else 0.0)
    except Exception:
        return None


def file_frames(paths: Iterable) -> Iterator[Frame]:
    """Existing photos in time order (EXIF time, 1 s resolution at worst)."""
    timed = [(t, Path(p)) for p in paths if (t := _exif_time(p)) is not None]
    for t, p in sorted(timed):
        yield p, t, ALTITUDE_M, None


def run(paths: Iterable | None = None) -> Result | None:
    if paths is None:
        cam = _camera()
        frames = (camera_frames(cam) if cam is not None
                  else file_frames(HERE.glob("*.jpg")))
    else:
        frames = file_frames(paths)
    result = estimate(frames)
    if result is not None:
        (HERE / "result.txt").write_text(f"{result.speed_kms:.5g}\n")
    return result


if __name__ == "__main__":
    try:
        ok = run() is not None
    except Exception:
        ok = False
    raise SystemExit(0 if ok else 1)
