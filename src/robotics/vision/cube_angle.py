# -----------------------
# cube_angle.py
# How much the cube is rotated in the image.
# YOLO's boxes are axis aligned, so they can't tell a straight cube from a rotated one.
#
# How: GrabCut cuts the whole object (teal cube AND the rubber bands on it) out of the floor,
# seeded with the YOLO box and the clearly teal pixels, then a rotated rectangle is fitted.
# The older teal-only version failed when bands/blur/warm light left little teal visible, and
# worse, bands splitting the teal into pieces made it tilt the rectangle by 30-45 degrees.
# -----------------------
import cv2
import numpy as np

# pale teal cube, measured on grasp_data/images (OpenCV hue is 0-180). Only used to seed GrabCut
# with "definitely cube" pixels; GrabCut then adds the bands and the rest of the cube itself.
CUBE_HSV_LOW = (70, 20, 35)
CUBE_HSV_HIGH = (110, 255, 255)
# look this far outside the YOLO box (fraction of box size per side), all of it marked background
BOX_MARGIN = 0.3
# the middle of the box (minus this fraction per side) starts as "probably cube"
INNER_MARGIN = 0.15
# at least this much of the box must be clearly teal, otherwise it isn't our cube
MIN_TEAL = 0.03
# the cut out object must cover this range of the box area to be trusted
MIN_FILL, MAX_FILL = 0.35, 1.3
GRABCUT_ITERATIONS = 4
# stored next to every angle in the csv; angles from any other method are measured again by
# train_grasp.py (the old teal-only method gave wrong angles on cubes split by rubber bands)
ANGLE_METHOD = "grabcut-v1"
# GrabCut starts from a random split and is run once per seed: the angle is only trusted when
# all runs agree within SEED_AGREEMENT_DEG (a few pictures are borderline and flip between answers)
GRABCUT_SEEDS = (0, 1, 2)
SEED_AGREEMENT_DEG = 6.0
# cut off cubes: outline pieces within this many pixels of the frame edge are the cut, not the cube
FRAME_BORDER_PX = 3
# cut off cubes: the remaining real edges must mostly agree on one direction (0-1)
MIN_EDGE_AGREEMENT = 0.5


def teal_mask(hsv):
    mask = cv2.inRange(hsv, CUBE_HSV_LOW, CUBE_HSV_HIGH)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def cube_mask(frame, bbox, seed=0):
    """Mask of the cube (with its rubber bands) around the box, plus the crop's corner offset.
    None if there's too little cube color to be sure it's the cube."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - bw * BOX_MARGIN)), max(0, int(y1 - bh * BOX_MARGIN))
    cx2, cy2 = min(width, int(x2 + bw * BOX_MARGIN)), min(height, int(y2 + bh * BOX_MARGIN))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0 or bw <= 0 or bh <= 0:
        return None, (cx1, cy1)

    # box corners inside the crop
    bx1, by1 = max(0, int(x1) - cx1), max(0, int(y1) - cy1)
    bx2, by2 = int(x2) - cx1, int(y2) - cy1
    ix, iy = int(bw * INNER_MARGIN), int(bh * INNER_MARGIN)

    teal = teal_mask(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    in_box = np.zeros_like(teal)
    in_box[by1:by2, bx1:bx2] = 255
    teal &= in_box
    if np.count_nonzero(teal) < MIN_TEAL * bw * bh:
        return None, (cx1, cy1)

    seeds = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)          # outside the box: floor
    seeds[by1:by2, bx1:bx2] = cv2.GC_PR_BGD                         # box edges: probably floor
    seeds[by1 + iy:by2 - iy, bx1 + ix:bx2 - ix] = cv2.GC_PR_FGD     # box middle: probably cube
    seeds[teal > 0] = cv2.GC_FGD                                    # teal: definitely cube
    bg_model, fg_model = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    # GrabCut starts from a random split, fix it so the same picture always gives the same angle
    cv2.setRNGSeed(seed)
    cv2.grabCut(crop, seeds, None, bg_model, fg_model, GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_MASK)

    mask = np.where((seeds == cv2.GC_FGD) | (seeds == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # keep the biggest blob only
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None, (cx1, cy1)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == biggest, 255, 0).astype(np.uint8), (cx1, cy1)


def fold(angle):
    """Into [-45, 45): a cube looks the same every 90 degrees."""
    return float((angle + 45.0) % 90.0 - 45.0)


def _cube_points(frame, bbox, seed):
    """Cube pixels in full frame coordinates (N x 2) plus the mask, or (None, None)."""
    mask, (ox, oy) = cube_mask(frame, bbox, seed)
    if mask is None:
        return None, None
    points = cv2.findNonZero(mask).reshape(-1, 2) + np.array([ox, oy])
    box_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    if not MIN_FILL <= len(points) / box_area <= MAX_FILL:
        return None, None
    return points, (mask, (ox, oy))


def _touches_frame(points, shape):
    height, width = shape[:2]
    xs, ys = points[:, 0], points[:, 1]
    return bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= width - 2 or ys.max() >= height - 2)


def cube_rect(frame, bbox, seed=0):
    """
    Rotated rectangle ((cx, cy), (w, h), angle) around the cube in full frame pixels.
    None if the cube wasn't found reliably, or it runs off the frame edge (then only the
    angle can be measured, see cut_off_angle).
    """
    points, _ = _cube_points(frame, bbox, seed)
    if points is None or _touches_frame(points, frame.shape):
        return None
    return cv2.minAreaRect(cv2.convexHull(points.reshape(-1, 1, 2)).astype(np.float32))


def cut_off_angle(mask, offset, shape):
    """
    Angle of a cube that runs off the frame, from its REAL edges only.
    The outline is simplified to straight pieces; pieces lying along the frame edge are the cut
    (a fake straight edge) and are skipped. The rest vote for a direction (folded every 90
    degrees, weighted by length). None if they don't mostly agree.
    """
    height, width = shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)
    corners = cv2.approxPolyDP(outline, 0.02 * cv2.arcLength(outline, True), True).reshape(-1, 2) + np.array(offset)

    def on_border(p):
        b = FRAME_BORDER_PX
        return p[0] <= b or p[1] <= b or p[0] >= width - 1 - b or p[1] >= height - 1 - b

    sin_sum = cos_sum = total = 0.0
    for i in range(len(corners)):
        p, q = corners[i], corners[(i + 1) % len(corners)]
        if on_border(p) and on_border(q):
            continue
        dx, dy = q - p
        length = float(np.hypot(dx, dy))
        direction = np.arctan2(dy, dx)
        sin_sum += length * np.sin(4 * direction)
        cos_sum += length * np.cos(4 * direction)
        total += length
    if total == 0 or np.hypot(sin_sum, cos_sum) / total < MIN_EDGE_AGREEMENT:
        return None
    return fold(np.degrees(np.arctan2(sin_sum, cos_sum)) / 4)


def _angle_once(frame, bbox, seed):
    points, found = _cube_points(frame, bbox, seed)
    if points is None:
        return None
    if not _touches_frame(points, frame.shape):
        return fold(cv2.minAreaRect(cv2.convexHull(points.reshape(-1, 1, 2)).astype(np.float32))[2])
    mask, offset = found
    return cut_off_angle(mask, offset, frame.shape)


def cube_angle(frame, bbox):
    """
    Cube rotation in the image in degrees, folded into [-45, 45) because a cube looks the
    same every 90 degrees. Works for cubes cut off by the frame edge too (from the edges that
    are visible). None if the cube could not be measured reliably.
    """
    angles = [_angle_once(frame, bbox, seed) for seed in GRABCUT_SEEDS]
    if any(a is None for a in angles):
        return None
    if max(abs(fold(a - b)) for a in angles for b in angles) > SEED_AGREEMENT_DEG:
        return None
    # average on the 4x circle so -44 and +44 (nearly the same pose) average to 45, not 0
    radians = np.radians(4 * np.array(angles))
    return fold(np.degrees(np.arctan2(np.sin(radians).sum(), np.cos(radians).sum())) / 4)


def draw_cube_angle(frame, bbox):
    """Copy of the frame with the box, the fitted rectangle and the angle drawn, for checking."""
    out = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    angle = cube_angle(frame, bbox)
    rect = cube_rect(frame, bbox)
    if rect is not None:
        cv2.drawContours(out, [cv2.boxPoints(rect).astype(np.int32)], 0, (255, 0, 255), 2)
    label = "angle: not found" if angle is None else f"angle: {angle:+.1f}" + ("" if rect is not None else " (cut off)")
    cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    return out


# ---- storing the angle in grasps.csv ----
# empty cell: not computed yet (training fills it in), "none": looked, cube not found
ANGLE_NOT_FOUND = "none"


def angle_to_csv(angle):
    return ANGLE_NOT_FOUND if angle is None else f"{angle:.2f}"


def angle_from_csv(text):
    """Returns (computed, angle): computed False means the cell is empty and needs filling in."""
    text = (text or "").strip()
    if text == "":
        return False, None
    if text == ANGLE_NOT_FOUND:
        return True, None
    return True, float(text)
