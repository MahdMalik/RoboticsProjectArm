import csv
from pathlib import Path
from datetime import datetime
import cv2

from vision.cube_angle import cube_angle, angle_to_csv

# ------------------------
# Directory configuration
# ------------------------

DATA_DIR = Path(__file__).parent / "grasp_data"
IMAGE_DIR = DATA_DIR / "images"
CSV_FILE = DATA_DIR / "grasps_v2.csv"
# Create directories if they don't exist
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

def upgrade_csv_header(fieldnames):
    """
    If grasps.csv was written with older columns, rewrite it with the new ones so appended
    rows line up. Old rows get empty cells for the new columns (training fills cube_angle in).
    """
    if not (CSV_FILE.exists() and CSV_FILE.stat().st_size > 0):
        return
    with open(CSV_FILE, newline="") as file:
        reader = csv.DictReader(file)
        old_fields = reader.fieldnames
        rows = list(reader)
    if old_fields == fieldnames:
        return
    merged = list(fieldnames) + [f for f in old_fields if f not in fieldnames]
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=merged, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Upgraded {CSV_FILE.name} columns: added {[f for f in fieldnames if f not in old_fields]}")


def store_sample(image, bbox, original_positions, joint_positions, success):
    """
    SAVE AN IMAGE AND ITS CORRESPONDING GRASP DATA
    args:
        image: captured image
        bbox: bounding box (x1, y1, x2, y2)
        joint_positions: dictionary of joint names and positions
        success: whether the grasp was successful
    """
    sample_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # Save image
    image_filename = f"{sample_id}.jpg"
    image_path = IMAGE_DIR / image_filename

    if not cv2.imwrite(str(image_path), image):
        raise IOError(f"Failed to save image: {image_path}")
    # CSV columns
    fieldnames = [
        "sample_id",
        "image_path",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "cube_angle",
        *[f"original_{joint}" for joint in original_positions.keys()],
        *joint_positions.keys(),
        "success"
    ]
    # Construct CSV row
    row = {
        "sample_id": sample_id,
        "image_path": str(image_path.relative_to(DATA_DIR)),
        "bbox_x1": bbox[0],
        "bbox_y1": bbox[1],
        "bbox_x2": bbox[2],
        "bbox_y2": bbox[3],
        # rotation of the cube in the image, YOLO's box can't show it (see vision/cube_angle.py)
        "cube_angle": angle_to_csv(cube_angle(image, bbox)),
        **{
            f"original_{joint}": position for joint, position in original_positions.items()},
        **joint_positions,
        "success": success
    }

    upgrade_csv_header(fieldnames)

    # Append to CSV, creating it if necessary
    file_exists = CSV_FILE.exists() and CSV_FILE.stat().st_size > 0

    if file_exists:
        # keep the file's own column order (it may have extra columns)
        with open(CSV_FILE, newline="") as file:
            fieldnames = next(csv.reader(file))

    with open(CSV_FILE, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, restval="")

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"Saved sample {sample_id}")

    return sample_id
