"""ISS orbital speed from photos of the Earth, and a 10-second trajectory
prediction checked against the ISS orbit (Astro Pi Mission Space Lab).

Camera model. A matched feature at image offset (x, y) from the centre is seen
along the ray (x / f, y / f, 1) of a pinhole camera with focal length f, after
correcting the lens's radial distortion: with q the offset in units of the
half-diagonal, the corrected offset is q (1 + k1 |q|^2). The camera is not
assumed to look straight down: it is turned by two tilt angles from the local
vertical. Each ray is followed until it hits a spherical Earth, which also
accounts for the Earth's curvature towards the edges of the picture.

Self-calibration from the photos. Seen from the ISS, which keeps the same
attitude to the ground, the Earth between two photos turns as one rigid
rotation about its centre. For a guess of (tilt_x, tilt_y, k1), every pair's
ground points are fitted with the best rotation (Kabsch, by SVD); the guess is
scored by how far the rotated points land from where they were actually seen,
in pixels. The guess with the smallest error (Nelder-Mead search) is the
camera's real tilt and distortion. A tilt of a few degrees changes the ground
scale by a few percent, and a straight-down formula misses exactly that.

Displacement. With the calibrated camera, each pair's rotation moves the
ground point that was below the ISS through an angle phi; the ground distance
is d = R phi.

Speed. Velocity is the derivative of position, v = dx/dt. Each photo is
matched with up to MAX_GAP photos before it, so every photo gets several
displacement measurements, the longer ones with a smaller relative error.
The positions x_i of all photos are the weighted least-squares solution of
    x_j - x_i = s_ij        (one equation per matched pair, weight = inliers)
and the speed is the least-squares slope of x against t:
    V = sum((t - t_mean)(x - x_mean)) / sum((t - t_mean)^2)
Photo times come from the camera's EXIF capture time when every photo has
one, otherwise from the clock just before each photo is taken.

The camera sees the ground move relative to the ISS, but the ground turns east
at u = omega_E R cos(lat). With inclination i the track's angle to east obeys
cos(psi) = cos(i) / cos(lat) (Clairaut); solving |v e_track - u e_east| = m
for the ISS ground speed v gives
    v = omega_E R cos i + sqrt(m^2 - (omega_E R)^2 (cos^2 lat - cos^2 i))
(about +0.29 km/s, ~4 % lost if ignored). The latitude is not read from the
orbit: cos^2 lat is replaced by its average over an orbit, (1 + cos^2 i) / 2,
which is at most 5 m/s (0.07 %) off. The ISS flies on radius R + h at the same
angular speed as its ground point, so v_iss = v (R + h) / R.

Attitude comes only from the photos: the calibrated tilt is the camera's
fixed pointing relative to the ground. The Sense HAT gyroscope is not used: on
the ISS its noise (~0.002 rad/s) and bias exceed the orbital pitch rate it
would have to measure (0.0011 rad/s), so h * omega would add ~1 km/s of error.

Inputs from astro_pi_orbit: only what cannot be measured or worked out, all
in metres, all from one call, iss.coordinates():
  - the ISS's height above the ground (elevation), which sets the photos'
    scale; without it the program could only assume a height;
  - the ISS's position (Earth-fixed x, y, z), for the trajectory check.
The orbit's speed or velocity is never used.

10-second trajectory check (trajectory.csv). The ISS position is read at each
photo and again PREDICT_SECONDS later. The direction of travel comes from the
previous reading and this one, put into a space-fixed frame by undoing the
Earth's rotation (omega_E t). From the photo, the ISS is flown PREDICT_SECONDS
ahead at the speed measured from the photos, by 4th-order Runge-Kutta
integration of
    r'' = -mu r / |r|^3
and the prediction is compared with the position read PREDICT_SECONDS later.
A straight line would be ~430 m off after 10 s; RK4 follows the curved orbit,
so the error left is essentially the speed error times 10 s.

On the Astro Pi it takes photos; elsewhere it analyses the *.jpg files in the
folder it runs from, using their EXIF times. Writes result.txt (the speed in
km/s, 5 significant figures, on one line) and, when astro_pi_orbit is
available, trajectory.csv. All paths are relative. No printing, no logging.
Python 3.13.

AI disclosure: this program was developed with the help of AI assistants.
"""

import csv
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from math import atan2, cos, hypot, radians, sin, sqrt
from pathlib import Path
from statistics import median
from time import monotonic, sleep
from typing import NamedTuple

import cv2
import numpy as np

_T0 = monotonic()          # program start, for the hard deadline

# Run schedule
RUN_SECONDS = 540          # whole run from program start, rule: under 600 s
PHOTO_EVERY = 15.0         # seconds between photos
MAX_PHOTOS = 40            # rule: at most 42 images
PHOTO_MARGIN = 20.0        # time kept for analysing the last photo

# Camera and Earth
FOCAL_LENGTH_MM = 5.0      # HQ camera with 5 mm lens
SENSOR_WIDTH_MM = 6.287    # IMX477 active width: 4056 px * 1.55 um
ALTITUDE_M = 420_000.0     # used when astro_pi_orbit gives no live altitude
EARTH_RADIUS_M = 6_371_000.0
EARTH_OMEGA = 7.2921159e-5          # rad/s, sidereal rotation
COS_I = cos(radians(51.64))         # ISS orbit inclination

# Image analysis
REDUCE = 4                 # decode JPEG at 1/REDUCE size (1, 2, 4 or 8): 4056 -> 1014 px
DARK_LEVEL = 25            # mean grey level below this = night, skip
N_FEATURES = 1500
RATIO = 0.75               # Lowe ratio test
STATIC_PX = 3.0            # matches that move less than this are ISS hardware
RANSAC_PX = 2.0            # false-match removal (homography RANSAC), decoded px
FIT_PX = 1.5               # largest reprojection error kept after calibration, decoded px
MIN_INLIERS = 15
MAX_GAP = 3                # match each photo with up to 3 photos before it
OUTLIER_K = 3.0            # pairs further than 3 robust sigmas are dropped

# 10-second trajectory prediction
PREDICT_SECONDS = 10.0
MU_EARTH = 3.986004418e14  # Earth's gravitational parameter GM, m^3/s^2

# Camera self-calibration
MAX_TILT_DEG = 25.0        # search limit for each tilt angle from straight down
MAX_K1 = 0.3               # search limit for lens distortion
CAL_POINTS = 200           # matches per pair used while calibrating (for speed)

# libjpeg decodes straight to the smaller size (DCT scaling): much faster than
# decoding 12 MP and resizing. EXIF rotation is ignored so the image width is
# always the sensor width the camera model assumes.
_READ = {1: cv2.IMREAD_GRAYSCALE,
         2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
         4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
         8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[REDUCE] | cv2.IMREAD_IGNORE_ORIENTATION

_detector = cv2.SIFT_create(nfeatures=N_FEATURES)
_matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 64})

# photo, clock time s, EXIF time s (or None), altitude m
type Frame = tuple[str | Path, float, float | None, float]


class Features(NamedTuple):
    pts: np.ndarray        # (n, 2) float32 sub-pixel keypoint positions
    des: np.ndarray        # descriptors
    width: int             # decoded image width, pixels
    centre: tuple          # decoded image centre (x, y)


class Shot(NamedTuple):
    clock: float           # monotonic time just before the photo, s
    exif: float | None     # camera capture time, s
    altitude: float        # m


class Fix(NamedTuple):
    time: float            # monotonic clock, s
    altitude: float        # height above the ground (WGS84 ellipsoid), m
    position: np.ndarray   # Earth-fixed x, y, z, m


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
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


def match(a: Features, b: Features) -> tuple[np.ndarray, np.ndarray] | None:
    """Matched ground points of a and b (decoded pixels), or None. False
    matches and still ISS hardware are removed. A homography is used because
    a tilted camera sees the ground in perspective, not as a flat shift."""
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

    _, inliers = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX,
                                    maxIters=2000, confidence=0.999)
    if inliers is None or int(inliers.sum()) < MIN_INLIERS:
        return None
    keep = inliers.ravel().astype(bool)
    return src[keep].astype(np.float64), dst[keep].astype(np.float64)


# ---------------------------------------------------------------------------
# Camera geometry. Lengths in Earth radii; the Earth's centre is the origin
# and the ISS is at (0, 0, top) with top = (R + h) / R. Image offsets q are in
# half-diagonals; scale = half-diagonal / focal length (tan of the corner angle).
# p = (tilt_x, tilt_y, k1).
# ---------------------------------------------------------------------------
_DOWN = np.diag([1.0, -1.0, -1.0])     # camera z (view) axis pointing straight down


def _attitude(tilt_x: float, tilt_y: float) -> np.ndarray:
    """Rotation from camera axes to local axes (z up)."""
    cx, sx, cy, sy = cos(tilt_x), sin(tilt_x), cos(tilt_y), sin(tilt_y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return _DOWN @ rx @ ry


def _to_ground(q, p, top, scale):
    """Ground points seen at image offsets q, and which rays hit the Earth."""
    tx, ty, k1 = p
    r = q * (1 + k1 * (q * q).sum(1, keepdims=True)) * scale
    d = np.column_stack([r, np.ones(len(r))]) @ _attitude(tx, ty).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b = d[:, 2] * top
    disc = b * b - (top * top - 1)
    g = d * (-b - np.sqrt(np.maximum(disc, 0.0)))[:, None]
    g[:, 2] += top
    return g, disc > 0


def _to_image(g, p, top, scale):
    """Image offsets at which ground points g are seen."""
    tx, ty, k1 = p
    w = g.copy()
    w[:, 2] -= top
    c = w @ _attitude(tx, ty)
    u = c[:, :2] / c[:, 2:3] / scale
    q = u
    for _ in range(8):                         # undo the distortion correction
        q = u / (1 + k1 * (q * q).sum(1, keepdims=True))
    return q


def _rotations(a, b, w, starts):
    """Best rotation b = R a for each pair (Kabsch), all pairs at once."""
    h = np.add.reduceat((a * w[:, None])[:, :, None] * b[:, None, :], starts)
    u, _, vt = np.linalg.svd(h)
    v, ut = vt.transpose(0, 2, 1), u.transpose(0, 2, 1)
    fix = np.ones((len(h), 3))
    fix[:, 2] = np.sign(np.linalg.det(v @ ut))  # a rotation, never a mirror
    return (v * fix[:, None, :]) @ ut


def _errors(p, src, dst, top, starts, idx, scale):
    """Rotation of each pair, and each match's squared reprojection error."""
    a, ok_a = _to_ground(src, p, top, scale)
    b, ok_b = _to_ground(dst, p, top, scale)
    ok = ok_a & ok_b
    rot = _rotations(a, b, ok.astype(float), starts)
    e = _to_image(np.einsum("nij,nj->ni", rot[idx], a), p, top, scale) - dst
    e2 = (e * e).sum(1)
    e2[~ok] = np.inf
    return rot, e2


def _minimise(f, x0, step, iterations=150):
    """Nelder-Mead minimum of f near x0."""
    pts = [x0] + [x0 + step * e for e in np.eye(len(x0))]
    vals = [f(x) for x in pts]
    for _ in range(iterations):
        order = np.argsort(vals)
        pts, vals = [pts[k] for k in order], [vals[k] for k in order]
        mid = np.mean(pts[:-1], axis=0)
        xr = 2 * mid - pts[-1]
        fr = f(xr)
        if fr < vals[0]:
            xe = 3 * mid - 2 * pts[-1]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = (mid + pts[-1]) / 2
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:                              # shrink towards the best point
                pts = [pts[0]] + [(x + pts[0]) / 2 for x in pts[1:]]
                vals = [vals[0]] + [f(x) for x in pts[1:]]
    return pts[int(np.argmin(vals))]


def _stack(raw, tops):
    """All pairs' matches in one array, with each pair's start and index."""
    sizes = [len(s) for s, _ in raw]
    return (np.vstack([s for s, _ in raw]), np.vstack([d for _, d in raw]),
            np.repeat(tops, sizes), np.cumsum([0] + sizes[:-1]),
            np.repeat(np.arange(len(raw)), sizes))


def _calibrate(raw, tops, scale, px) -> np.ndarray:
    """Camera tilt and lens distortion that best explain every pair.

    raw: (src, dst) offsets per pair; tops: (R + h) / R per pair;
    px: one decoded pixel in half-diagonals.
    """
    if len(raw) < 3:
        return np.zeros(3)
    steps = [max(1, len(s) // CAL_POINTS) for s, _ in raw]
    src, dst, top, starts, idx = _stack(
        [(s[::k], d[::k]) for (s, d), k in zip(raw, steps)], tops)
    cap = (3 * FIT_PX * px) ** 2               # one bad match cannot dominate
    limit = np.array([radians(MAX_TILT_DEG), radians(MAX_TILT_DEG), MAX_K1])

    def cost(p):
        if np.any(np.abs(p) > limit):
            return np.inf
        _, e2 = _errors(p, src, dst, top, starts, idx, scale)
        return float(np.minimum(e2, cap).mean())

    return _minimise(cost, np.zeros(3), np.array([radians(5), radians(5), 0.05]))


def _arc(src, dst, top, p, scale, px) -> tuple[float, int] | None:
    """Angle (radians) through which the ground below the ISS moved between
    two photos, and the number of matches behind it, or None."""
    top = np.full(len(src), top)
    first = np.zeros(1, dtype=int)
    for _ in range(2):                         # fit, drop poor matches, refit
        _, e2 = _errors(p, src, dst, top, first, np.zeros(len(src), dtype=int), scale)
        ok = e2 < (FIT_PX * px) ** 2
        if ok.sum() < MIN_INLIERS:
            return None
        src, dst, top = src[ok], dst[ok], top[ok]
    rot, _ = _errors(p, src, dst, top, first, np.zeros(len(src), dtype=int), scale)
    n = rot[0][:, 2]                           # where the point below the ISS went
    return atan2(hypot(n[0], n[1]), n[2]), len(src)


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
def _inertial(m: float) -> float:
    """Ground-track speed in space from the speed m seen against the ground
    (cos^2 lat at its orbit average, so cos^2 lat - cos^2 i = sin^2 i / 2)."""
    u = EARTH_OMEGA * EARTH_RADIUS_M
    return u * COS_I + sqrt(max(m * m - u * u * (1 - COS_I ** 2) / 2, 0.0))


def _times(shots: list[Shot]) -> list[float]:
    """EXIF capture times if every photo has one and they increase, else clock."""
    exif = [s.exif for s in shots]
    if all(t is not None for t in exif) and all(b > a for a, b in zip(exif, exif[1:])):
        return exif
    return [s.clock for s in shots]


def _speed(shots: list[Shot], pairs) -> float | None:
    """Least-squares speed in m/s from all matched pairs.

    pairs: (i, j, ground displacement m, inliers) between shots i < j.
    """
    t = _times(shots)
    rows = []                                   # (i, j, orbital step m, speed, weight)
    for i, j, d, n in pairs:
        dt = t[j] - t[i]
        if dt <= 0:
            continue
        h = (shots[i].altitude + shots[j].altitude) / 2
        v = _inertial(d / dt) * (EARTH_RADIUS_M + h) / EARTH_RADIUS_M
        rows.append((i, j, v * dt, v, n))
    if not rows:
        return None

    if len(rows) >= 3:                          # drop bad matches
        m = median(r[3] for r in rows)
        mad = median(abs(r[3] - m) for r in rows)
        limit = max(OUTLIER_K * 1.4826 * mad, 0.01 * abs(m))  # never drop within 1 %
        rows = [r for r in rows if abs(r[3] - m) <= limit]

    # Photos linked by pairs form groups; each group gets its own positions.
    group = list(range(len(shots)))
    def root(k):
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k
    for i, j, *_ in rows:
        group[root(i)] = root(j)
    members = {}
    for k in sorted({k for r in rows for k in r[:2]}):
        members.setdefault(root(k), []).append(k)

    sxx = sxy = 0.0
    for nodes in members.values():
        col = {k: c for c, k in enumerate(nodes[1:])}       # first photo is x = 0
        eqs = [r for r in rows if r[0] in nodes or r[1] in nodes]
        A = np.zeros((len(eqs), len(col)))
        y = np.empty(len(eqs))
        for e, (i, j, s, _, n) in enumerate(eqs):
            w = sqrt(n)
            if j in col:
                A[e, col[j]] = w
            if i in col:
                A[e, col[i]] = -w
            y[e] = w * s
        x = np.concatenate(([0.0], np.linalg.lstsq(A, y, rcond=None)[0]))
        ts = np.array([t[k] for k in nodes])
        tc, xc = ts - ts.mean(), x - x.mean()
        sxx += float(tc @ tc)
        sxy += float(tc @ xc)
    return sxy / sxx


def estimate(frames: Iterable[Frame]) -> float | None:
    """ISS speed in m/s from a stream of photos."""
    shots, raw, recent, geometry = [], [], [], None
    for path, clock, exif, alt in frames:
        try:
            f = features(path)
        except Exception:
            f = None
        if f is None:
            continue
        j = len(shots)
        shots.append(Shot(clock, exif, alt))
        if geometry is None:
            centre = np.array(f.centre)
            geometry = f.width, centre, hypot(*centre)   # half-diagonal, px
        for i, fa in recent:
            try:
                found = match(fa, f)
            except Exception:
                found = None
            if found is not None:
                _, centre, half = geometry
                raw.append((i, j, (found[0] - centre) / half, (found[1] - centre) / half))
        recent = (recent + [(j, f)])[-MAX_GAP:]
    if geometry is None:
        return None

    width, _, half = geometry
    scale = half * SENSOR_WIDTH_MM / (width * FOCAL_LENGTH_MM)
    tops = [(EARTH_RADIUS_M + (shots[i].altitude + shots[j].altitude) / 2) / EARTH_RADIUS_M
            for i, j, _, _ in raw]
    p = _calibrate([(src, dst) for _, _, src, dst in raw], tops, scale, 1 / half)
    pairs = []
    for (i, j, src, dst), top in zip(raw, tops):
        found = _arc(src, dst, top, p, scale, 1 / half)
        if found is not None:
            angle, n = found
            pairs.append((i, j, angle * EARTH_RADIUS_M, n))
    return _speed(shots, pairs)


# ---------------------------------------------------------------------------
# Photo sources
# ---------------------------------------------------------------------------
def _iss():
    """The ISS from astro_pi_orbit, or None."""
    try:
        from astro_pi_orbit import ISS   # a function returning the satellite
        return ISS()
    except Exception:
        return None


def _fix(iss) -> Fix | None:
    """Where the ISS is now (metres), or None."""
    if iss is None:
        return None
    try:
        t = monotonic()
        p = iss.coordinates()
        return Fix(t, float(p.elevation.m), np.array(p.itrs_xyz.m, dtype=float))
    except Exception:
        return None


def _camera():
    try:
        from picamzero import Camera
        return Camera()
    except Exception:
        return None


def camera_frames(cam, iss, checks: list) -> Iterator[Frame]:
    """Photos on a fixed schedule; each is analysed while waiting for the next.

    Uses the real clock from program start, so slow analysis can never push
    the run past RUN_SECONDS. The ISS position is read at each photo and
    again PREDICT_SECONDS later; (photo, fix before, fix at the photo, fix
    later) is appended to checks.
    """
    last_shot = _T0 + RUN_SECONDS - PHOTO_MARGIN
    first = monotonic()
    before = None                  # latest fix before this photo
    for n in range(MAX_PHOTOS):
        due = max(first + n * PHOTO_EVERY, monotonic())
        if due > last_shot:
            return
        wait = due - monotonic()
        if wait > 0:
            sleep(wait)
        path = f"photo_{n:03d}.jpg"
        t = monotonic()  # exposure starts here; JPEG saving after is variable
        try:
            cam.take_photo(path)
        except Exception:
            continue
        now = _fix(iss)
        yield path, t, _exif_time(path), now.altitude if now is not None else ALTITUDE_M
        if now is None:
            continue
        # the photo has been analysed; now the reading PREDICT_SECONDS later
        later = None
        if now.time + PREDICT_SECONDS <= last_shot:
            sleep(max(now.time + PREDICT_SECONDS - monotonic(), 0.0))
            later = _fix(iss)
        if before is not None and later is not None:
            checks.append((path, before, now, later))
        before = later if later is not None else now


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
        yield p, t, t, ALTITUDE_M


# ---------------------------------------------------------------------------
# 10-second trajectory prediction
# ---------------------------------------------------------------------------
def _gravity(r):
    """Two-body acceleration -mu r / |r|^3, m/s^2."""
    return -MU_EARTH * r / np.linalg.norm(r) ** 3


def _rk4(r, v, seconds: float, steps: int = 10):
    """Position after `seconds` of two-body motion (4th-order Runge-Kutta)."""
    h = seconds / steps
    for _ in range(steps):
        k1r, k1v = v, _gravity(r)
        k2r, k2v = v + h / 2 * k1v, _gravity(r + h / 2 * k1r)
        k3r, k3v = v + h / 2 * k2v, _gravity(r + h / 2 * k2r)
        k4r, k4v = v + h * k3v, _gravity(r + h * k3r)
        r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r


def _turn(x, angle: float):
    """x turned by angle (rad) about the Earth's axis (z)."""
    c, s = cos(angle), sin(angle)
    return np.array([c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]])


def trajectory(checks, speed: float) -> list[list]:
    """Rows of trajectory.csv: where the photo-measured speed predicts the ISS
    will be PREDICT_SECONDS after each photo, where it really was, and the
    distance between the two (all Earth-fixed, metres).

    Space-fixed frame: the Earth-fixed axes at the photo. An earlier reading
    is turned back by the Earth's rotation since then; the prediction is
    turned back by the rotation until the later reading.
    """
    rows = [["photo", "seconds_ahead",
             "predicted_x_m", "predicted_y_m", "predicted_z_m",
             "actual_x_m", "actual_y_m", "actual_z_m", "error_m"]]
    for path, before, now, later in checks:
        back, ahead = now.time - before.time, later.time - now.time
        r0 = now.position
        # direction of travel at the photo, from the readings: r(t - back) =
        # r - v back + g back^2 / 2  =>  v = (r - r(t - back)) / back + g back / 2
        v = (r0 - _turn(before.position, -EARTH_OMEGA * back)) / back + _gravity(r0) * back / 2
        guess = _turn(_rk4(r0, speed * v / np.linalg.norm(v), ahead), -EARTH_OMEGA * ahead)
        rows.append([path, round(ahead, 3),
                     *(round(float(c), 1) for c in guess),
                     *(round(float(c), 1) for c in later.position),
                     round(float(np.linalg.norm(guess - later.position)), 1)])
    return rows


def run():
    cam, checks = _camera(), []
    frames = (camera_frames(cam, _iss(), checks) if cam is not None
              else file_frames(Path().glob("*.jpg")))
    speed = estimate(frames)
    if speed is None:
        return
    Path("result.txt").write_text(f"{speed / 1000:#.5g}")
    if checks:
        with open("trajectory.csv", "w", newline="") as f:
            csv.writer(f).writerows(trajectory(checks, speed))


run()
