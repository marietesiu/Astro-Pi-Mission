# main.py - Astro Pi Mission Space Lab 2026-2027
# Team: ______________________   Team ID: ______________
#
# QUESTION: How fast does the ISS move, measured only from photos?
# (Second dataset: how do the Sense HAT magnetometer, gyroscope and
#  accelerometer readings vary during the same run?)
#
# THE IDEA (all four team members must be able to explain this):
#   1. Take a photo of the Earth every PHOTO_EVERY seconds.
#   2. Find the SAME ground features (coastline, clouds, fields) in two
#      photos taken one after the other. A feature detector (SIFT) does this.
#   3. Each matched feature has moved a number of PIXELS between the photos.
#      The median of those shifts is the pixel shift of the whole picture.
#   4. Convert pixels to kilometres with the Ground Sample Distance (GSD):
#          GSD = altitude * sensor_width / (focal_length * image_width_in_pixels)
#      GSD is "how many metres of ground one pixel covers".
#   5. distance = shift_in_pixels * GSD
#      speed    = distance / time_between_the_two_photos
#   6. The ground distance is measured on Earth's surface, but the ISS flies
#      higher on a bigger circle, so we scale it by (R + h) / R to estimate
#      the ISS's own speed.
#
# Files written next to main.py: photo_000.jpg ..., speed.csv, data.csv,
# events.log, result.txt
#
# LIMITS WE MUST ADMIT IN THE REPORT:
#   * Altitude (ISS_ALTITUDE_KM) is a constant we assume, not a measurement.
#   * The GSD formula assumes the camera looks straight down. An oblique view
#     makes the real scale different and adds error.
#   * Photos of sea, thick cloud or night give no usable matches.
#   * Earth's rotation is ignored, so we measure the speed relative to the
#     ground below, which differs a little from the speed in space.
#
# AI declaration: AI (ChatGPT, then Claude) helped draft this program's
# structure and comments. The team reviewed and tested it - see the AI
# transparency log on the team card.
#
# Rules followed: no input(), no LED matrix, no networking, no threads,
# no system commands, no absolute paths, no new folders, <= 42 images.

from csv import writer
from datetime import datetime, timezone
from math import hypot, sqrt
from pathlib import Path
from statistics import mean, median
from time import monotonic, sleep

from logzero import logger, logfile
from sense_hat import SenseHat

# Camera and image libraries are imported in try blocks so that a problem with
# one of them can never crash the whole program: we fall back to sensors only.
try:
    import cv2
    import numpy as np
    CV_OK = True
except Exception:
    CV_OK = False

try:
    from picamzero import Camera
    CAMERA_OK = True
except Exception:
    CAMERA_OK = False

# ---------------------------------------------------------------------------
# Settings. While building set RUN_SECONDS = 20, PAUSE = 2, PHOTO_EVERY = 6.
# Set them back to the flight values below for the final test!
# ---------------------------------------------------------------------------
RUN_SECONDS = 540        # class budget: 9 minutes
PAUSE = 5                # seconds between Sense HAT readings
PHOTO_EVERY = 15         # seconds between photos (36 photos in 540 s)
MAX_PHOTOS = 40          # hard cap: rule says at most 42 images kept
PHOTO_MARGIN = 30        # do not start a photo in the last 30 s of the run
SAFE_LIMIT_SECONDS = 570 # absolute ceiling, rule: finish in under 600 s

# Camera facts. The deck says: High Quality camera with a 5 mm lens.
# The sensor width (6.287 mm) comes from the Raspberry Pi HQ camera datasheet.
FOCAL_LENGTH_MM = 5.0
SENSOR_WIDTH_MM = 6.287
ISS_ALTITUDE_KM = 420.0  # ASSUMED, the ISS is roughly 400-420 km up
EARTH_RADIUS_KM = 6371.0

# Image analysis settings
ANALYSIS_WIDTH = 1200    # shrink photos to this width before matching (speed)
DARK_LEVEL = 25          # mean brightness (0-255) below this = night, skip
RATIO = 0.75             # Lowe ratio test: keep only clearly-best matches
MIN_INLIERS = 8          # need at least this many agreeing matches
MIN_INLIER_FRACTION = 0.4
MIN_TOL_PX = 4.0         # matches within this many pixels of the median agree
MAX_LOGGED_ERRORS = 20   # avoid a huge log

# Folder where main.py lives. Every file is saved here.
folder = Path(__file__).parent.resolve()
logfile(str(folder / "events.log"))


def magnitude(x, y, z):
    """Length of a 3-axis vector."""
    return sqrt(x * x + y * y + z * z)


# ---------------------------------------------------------------------------
# Part 1: Sense HAT readings (same as before, orbital model removed)
# ---------------------------------------------------------------------------
def take_reading(sense):
    """Read the three IMU sensors once and return one CSV row."""
    now = datetime.now(timezone.utc).isoformat()
    mag = sense.get_compass_raw()          # microtesla
    gyro = sense.get_gyroscope_raw()       # rad/s
    acc = sense.get_accelerometer_raw()    # g
    orient = sense.get_orientation()       # degrees
    return [now,
            mag["x"], mag["y"], mag["z"], magnitude(mag["x"], mag["y"], mag["z"]),
            gyro["x"], gyro["y"], gyro["z"], magnitude(gyro["x"], gyro["y"], gyro["z"]),
            acc["x"], acc["y"], acc["z"], magnitude(acc["x"], acc["y"], acc["z"]),
            orient["pitch"], orient["roll"], orient["yaw"]]


SENSOR_HEADER = ["time",
                 "mag_x", "mag_y", "mag_z", "mag_magnitude",
                 "gyro_x", "gyro_y", "gyro_z", "gyro_magnitude",
                 "acc_x", "acc_y", "acc_z", "acc_magnitude",
                 "pitch", "roll", "yaw"]

SPEED_HEADER = ["pair", "photo_a", "photo_b", "dt_s", "brightness_b",
                "good_matches", "inliers", "shift_px", "gsd_m_per_px",
                "ground_distance_km", "ground_speed_kms", "iss_speed_kms",
                "status"]


# ---------------------------------------------------------------------------
# Part 2: measuring speed from two photos
# ---------------------------------------------------------------------------
def gsd_m_per_px(image_width_px):
    """Ground Sample Distance: metres of ground covered by one pixel."""
    return (ISS_ALTITUDE_KM * 1000 * SENSOR_WIDTH_MM) / (FOCAL_LENGTH_MM * image_width_px)


def load_features(path, detector):
    """Open a photo and find its features.

    Returns (data, status). data is None when the photo cannot be used,
    and status says why ("dark", "unreadable", "few_features").
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # grey is enough
    if img is None:
        return None, "unreadable", 0.0
    height, width = img.shape
    brightness = float(img.mean())
    if brightness < DARK_LEVEL:
        return None, "dark", brightness

    # Shrink the photo: matching a 12-megapixel image on a Raspberry Pi is slow.
    scale = min(1.0, ANALYSIS_WIDTH / width)
    if scale < 1.0:
        img = cv2.resize(img, (int(width * scale), int(height * scale)),
                         interpolation=cv2.INTER_AREA)
    keypoints, descriptors = detector.detectAndCompute(img, None)
    if descriptors is None or len(keypoints) < MIN_INLIERS:
        return None, "few_features", brightness

    data = {"pts": np.float32([k.pt for k in keypoints]),
            "des": descriptors,
            "full_width": width,
            "scale": scale}
    return data, "ok", brightness


def measure_shift(a, b, matcher):
    """Pixel shift (full-size pixels) between photo a and photo b.

    Returns (shift_px, good_matches, inliers). shift_px is None on failure.
    """
    pairs = matcher.knnMatch(a["des"], b["des"], k=2)
    # Ratio test: a match is only trusted if it is clearly better than the 2nd best.
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None, len(good), 0

    p1 = a["pts"][[m.queryIdx for m in good]]
    p2 = b["pts"][[m.trainIdx for m in good]]
    moves = p2 - p1                                   # one (dx, dy) per match

    # Outlier removal: the real shift is the same for the whole scene, so wrong
    # matches are the ones far away from the median movement.
    median_move = np.median(moves, axis=0)
    deviation = np.linalg.norm(moves - median_move, axis=1)
    tolerance = max(MIN_TOL_PX, 3 * 1.4826 * float(np.median(deviation)))
    keep = deviation <= tolerance
    inliers = int(keep.sum())
    if inliers < MIN_INLIERS or inliers / len(good) < MIN_INLIER_FRACTION:
        return None, len(good), inliers

    dx, dy = moves[keep].mean(axis=0)
    shift_small = hypot(float(dx), float(dy))
    return shift_small / a["scale"], len(good), inliers  # back to full-size pixels


def speed_from_shift(shift_px, full_width, dt):
    """Turn a pixel shift and a time gap into speeds (km/s)."""
    gsd = gsd_m_per_px(full_width)
    ground_km = shift_px * gsd / 1000.0
    ground_speed = ground_km / dt
    # The ISS travels on a circle of radius R+h, the ground point on radius R.
    iss_speed = ground_speed * (EARTH_RADIUS_KM + ISS_ALTITUDE_KM) / EARTH_RADIUS_KM
    return gsd, ground_km, ground_speed, iss_speed


def take_photo(cam, number):
    """Take one photo and return (path, time at the middle of the capture)."""
    path = folder / f"photo_{number:03d}.jpg"   # letters, digits, _ and . only
    t_start = monotonic()
    cam.take_photo(str(path))
    t_end = monotonic()
    return path, (t_start + t_end) / 2


def main():
    global RUN_SECONDS

    logger.info("Program started")
    if RUN_SECONDS + PAUSE > SAFE_LIMIT_SECONDS:
        RUN_SECONDS = SAFE_LIMIT_SECONDS - PAUSE
        logger.warning(f"RUN_SECONDS too high; reduced to {RUN_SECONDS}")

    # --- Sense HAT -------------------------------------------------------
    sense = None
    try:
        sense = SenseHat()
        sense.set_imu_config(True, True, True)  # compass, gyroscope, accelerometer
    except Exception as e:
        logger.error(f"Sense HAT not available: {e}")

    # --- Camera and image tools --------------------------------------------
    cam = None
    detector = matcher = None
    if CAMERA_OK and CV_OK:
        try:
            cam = Camera()
            if hasattr(cv2, "SIFT_create"):
                detector = cv2.SIFT_create(nfeatures=2000)
                matcher = cv2.BFMatcher(cv2.NORM_L2)
            else:  # older OpenCV: ORB is a simpler, faster alternative
                detector = cv2.ORB_create(nfeatures=2000)
                matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        except Exception as e:
            logger.error(f"Camera could not start: {e}")
            cam = None
    else:
        logger.warning(f"Camera not used (picamzero ok: {CAMERA_OK}, OpenCV ok: {CV_OK})")

    if sense is None and cam is None:
        logger.error("Nothing to measure with; stopping")
        return

    start = monotonic()
    end_time = start + RUN_SECONDS
    next_photo = start           # first photo straight away
    photos_taken = 0
    previous = None              # features + time of the previous usable photo
    previous_name = ""
    pair_number = 0
    speeds = []                  # good speed results (km/s)
    sensor_rows = failed_readings = 0
    error_count = 0

    with open(folder / "data.csv", "w", buffering=1, newline="") as f_data, \
         open(folder / "speed.csv", "w", buffering=1, newline="") as f_speed:
        data_out = writer(f_data)
        speed_out = writer(f_speed)
        data_out.writerow(SENSOR_HEADER)
        speed_out.writerow(SPEED_HEADER)

        while monotonic() < end_time:

            # ---- Sense HAT reading -------------------------------------
            if sense is not None:
                try:
                    data_out.writerow(take_reading(sense))
                    sensor_rows += 1
                except Exception as e:
                    failed_readings += 1
                    if failed_readings <= MAX_LOGGED_ERRORS:
                        logger.error(f"Sense HAT reading failed: {e}")

            # ---- Photo + speed ---------------------------------------
            now = monotonic()
            photo_allowed = (cam is not None
                             and now >= next_photo
                             and photos_taken < MAX_PHOTOS
                             and end_time - now > PHOTO_MARGIN)
            if photo_allowed:
                next_photo = now + PHOTO_EVERY
                try:
                    path, t_photo = take_photo(cam, photos_taken)
                    photos_taken += 1
                    current, status, brightness = load_features(path, detector)

                    if current is None:
                        logger.info(f"{path.name} unusable: {status}")
                        # Not usable: the NEXT photo cannot be compared with
                        # an older one across a gap, so start fresh only if the
                        # gap is large. Keep the old one for now.
                        if previous is not None:
                            pair_number += 1
                            speed_out.writerow([pair_number, previous_name, path.name,
                                                "", f"{brightness:.1f}", "", "", "",
                                                "", "", "", "", status])
                    elif previous is None:
                        logger.info(f"{path.name} is the first usable photo")
                        previous = {**current, "t": t_photo}
                        previous_name = path.name
                    else:
                        dt = t_photo - previous["t"]
                        pair_number += 1
                        shift, good, inl = measure_shift(previous, current, matcher)
                        if shift is None or dt <= 0:
                            speed_out.writerow([pair_number, previous_name, path.name,
                                                f"{dt:.3f}", f"{brightness:.1f}", good, inl,
                                                "", "", "", "", "", "no_match"])
                        else:
                            gsd, km, v_ground, v_iss = speed_from_shift(
                                shift, current["full_width"], dt)
                            speeds.append(v_iss)
                            speed_out.writerow([pair_number, previous_name, path.name,
                                                f"{dt:.3f}", f"{brightness:.1f}", good, inl,
                                                f"{shift:.1f}", f"{gsd:.2f}", f"{km:.2f}",
                                                f"{v_ground:.3f}", f"{v_iss:.3f}", "ok"])
                            logger.info(f"{previous_name}->{path.name}: shift {shift:.0f} px, "
                                        f"ISS speed {v_iss:.2f} km/s")
                        previous = {**current, "t": t_photo}
                        previous_name = path.name
                except Exception as e:
                    error_count += 1
                    if error_count <= MAX_LOGGED_ERRORS:
                        logger.error(f"Photo or analysis failed: {e}")

            # ---- Wait, but never past the end of the run --------------
            remaining = end_time - monotonic()
            if remaining <= 0:
                break
            sleep(min(PAUSE, remaining))

    elapsed = monotonic() - start

    # --- Summary for the report ------------------------------------------
    lines = [f"Photos taken: {photos_taken}",
             f"Speed measurements that worked: {len(speeds)} of {pair_number} pairs",
             f"Sense HAT rows saved: {sensor_rows}, failed: {failed_readings}",
             f"Total run time: {elapsed:.1f} s"]
    if speeds:
        lines.append(f"Median ISS speed: {median(speeds):.3f} km/s")
        lines.append(f"Mean ISS speed: {mean(speeds):.3f} km/s")
        lines.append(f"Lowest / highest: {min(speeds):.3f} / {max(speeds):.3f} km/s")
    else:
        lines.append("No usable speed result (night, cloud, sea or no camera).")
    lines.append(f"Assumed altitude: {ISS_ALTITUDE_KM} km, focal length: "
                 f"{FOCAL_LENGTH_MM} mm, sensor width: {SENSOR_WIDTH_MM} mm")
    with open(folder / "result.txt", "w") as f_result:
        f_result.write("\n".join(lines) + "\n")
    for line in lines:
        logger.info(line)
    logger.info("Program finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
