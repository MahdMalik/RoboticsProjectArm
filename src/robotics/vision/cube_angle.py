# -----------------------
# cube_angle.py
# How much the cube is rotated in the image, from its color inside the YOLO box.
# YOLO's boxes are axis aligned, so they can't tell a straight cube from a rotated one.
# -----------------------
import cv2
import numpy as np

# pale teal cube, measured on grasp_data/images (OpenCV hue is 0-180).
# the orange rubber bands are left out on purpose, the pieces they split the cube into are merged
CUBE_HSV_LOW = (70, 20, 35)
CUBE_HSV_HIGH = (110, 255, 255)
# look a bit outside the YOLO box so the cube isn't cut off by it (fraction of box size per side)
BOX_MARGIN = 0.2
# cube pieces must add up to at least this much of the box to be trusted
MIN_FILL = 0.15
# pieces smaller than this (fraction of the box area) are treated as noise
MIN_PIECE = 0.02


def cube_mask(frame, bbox):
    """Binary mask of cube colored pixels around the box, plus the crop's corner offset."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * BOX_MARGIN, (y2 - y1) * BOX_MARGIN
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(width, int(round(x2 + mx))), min(height, int(round(y2 + my)))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, (x1, y1)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, CUBE_HSV_LOW, CUBE_HSV_HIGH)
    # remove speckle, then bridge the rubber bands, both scaled to the box size
    box_size = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
    small = max(3, int(box_size * 0.04) | 1)
    large = max(5, int(box_size * 0.15) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small, small)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (large, large)))
    return mask, (x1, y1)


def cube_rect(frame, bbox):
    """
    Rotated rectangle ((cx, cy), (w, h), angle) around the cube in full frame pixels.
    None if not enough cube colored pixels were found, or the cube runs off the frame edge
    (a cut off cube makes a fake straight edge, which would read as 0 degrees).
    """
    mask, (ox, oy) = cube_mask(frame, bbox)
    if mask is None:
        return None
    box_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pieces = [c for c in contours if cv2.contourArea(c) >= MIN_PIECE * box_area]
    if not pieces or sum(cv2.contourArea(c) for c in pieces) < MIN_FILL * box_area:
        return None
    points = np.vstack(pieces) + np.array([ox, oy])

    height, width = frame.shape[:2]
    xs, ys = points[:, 0, 0], points[:, 0, 1]
    if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= width - 2 or ys.max() >= height - 2:
        return None
    return cv2.minAreaRect(cv2.convexHull(points).astype(np.float32))


def cube_angle(frame, bbox):
    """
    Cube rotation in the image in degrees, folded into [-45, 45) because a cube looks the
    same every 90 degrees. None if the cube could not be found inside the box.
    """
    rect = cube_rect(frame, bbox)
    if rect is None:
        return None
    angle = rect[2]
    return float((angle + 45.0) % 90.0 - 45.0)


def draw_cube_angle(frame, bbox):
    """Copy of the frame with the box, the fitted rectangle and the angle drawn, for checking."""
    out = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    rect = cube_rect(frame, bbox)
    if rect is None:
        label = "angle: not found"
    else:
        cv2.drawContours(out, [cv2.boxPoints(rect).astype(np.int32)], 0, (255, 0, 255), 2)
        label = f"angle: {cube_angle(frame, bbox):+.1f}"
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
