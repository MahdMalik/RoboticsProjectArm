import csv
from pathlib import Path
from datetime import datetime
import cv2

# ------------------------
# Directory configuration
# ------------------------

DATA_DIR = Path(__file__).parent / "grasp_data"
IMAGE_DIR = DATA_DIR / "images"
CSV_FILE = DATA_DIR / "grasps.csv"
# Create directories if they don't exist
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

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
        **{
            f"original_{joint}": position for joint, position in original_positions.items()},
        **joint_positions,
        "success": success
    }

    # Append to CSV, creating it if necessary
    file_exists = CSV_FILE.exists() and CSV_FILE.stat().st_size > 0

    with open(CSV_FILE, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"Saved sample {sample_id}")

    return sample_id
