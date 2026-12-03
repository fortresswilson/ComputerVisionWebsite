import cv2
import numpy as np
import os

# Input and output directories
IMAGE_DIR = "static/images/module7"
OUTPUT_DIR = "static/module7_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

left = cv2.imread(f"{IMAGE_DIR}/left.jpg")
right = cv2.imread(f"{IMAGE_DIR}/right.jpg")

if left is None or right is None:
    raise FileNotFoundError("Stereo images not found.")

# Camera intrinsic matrix (approximate EXIF calibration)
def camera_matrix(image):
    h, w = image.shape[:2]

    focal = 24.0 * np.hypot(w, h) / np.hypot(36, 24)

    return np.array([
        [focal, 0, w / 2],
        [0, focal, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)


K1 = camera_matrix(left)
K2 = camera_matrix(right)

dist = np.zeros((5, 1))

# Reference card dimensions in centimeters
CARD_WIDTH = 8.56
CARD_HEIGHT = 5.398

card_3d = np.array([
    [0, 0, 0],
    [CARD_WIDTH, 0, 0],
    [CARD_WIDTH, CARD_HEIGHT, 0],
    [0, CARD_HEIGHT, 0]
], dtype=np.float64)

# Approximate corner coordinates from the supplied images.
# Coordinates are normalized to the original image size.
def scale_points(points, image):
    h, w = image.shape[:2]

    return np.array([
        [x * w / 1056, y * h / 1408]
        for x, y in points
    ], dtype=np.float64)


card_left = scale_points([
    [724, 402],
    [972, 401],
    [979, 554],
    [725, 557]
], left)

card_right = scale_points([
    [666, 550],
    [878, 561],
    [877, 692],
    [659, 679]
], right)

paper_left = scale_points([
    [72, 159],
    [679, 173],
    [675, 978],
    [17, 963]
], left)

paper_right = scale_points([
    [139, 309],
    [644, 354],
    [588, 1041],
    [22, 984]
], right)

# Estimate camera poses using the known reference card
success1, rvec1, tvec1 = cv2.solvePnP(
    card_3d, card_left, K1, dist
)

success2, rvec2, tvec2 = cv2.solvePnP(
    card_3d, card_right, K2, dist
)

if not success1 or not success2:
    raise RuntimeError("Camera pose estimation failed.")

R1, _ = cv2.Rodrigues(rvec1)
R2, _ = cv2.Rodrigues(rvec2)

# Camera projection matrices
P1 = K1 @ np.hstack((R1, tvec1))
P2 = K2 @ np.hstack((R2, tvec2))

# Camera positions and stereo baseline
C1 = -R1.T @ tvec1
C2 = -R2.T @ tvec2

baseline = np.linalg.norm(C2 - C1)

# Triangulate the four paper corners
points_4d = cv2.triangulatePoints(
    P1,
    P2,
    paper_left.T,
    paper_right.T
)

points_3d = (
    points_4d[:3] / points_4d[3]
).T

# Calculate depth relative to the left camera
camera_points = (
    R1 @ points_3d.T + tvec1
).T

depth = np.mean(camera_points[:, 2])

# Calculate paper dimensions
top_width = np.linalg.norm(
    points_3d[1] - points_3d[0]
)

bottom_width = np.linalg.norm(
    points_3d[2] - points_3d[3]
)

left_length = np.linalg.norm(
    points_3d[3] - points_3d[0]
)

right_length = np.linalg.norm(
    points_3d[2] - points_3d[1]
)

width = (top_width + bottom_width) / 2
length = (left_length + right_length) / 2

# Display results
print("\nMODULE 7 - CALIBRATED STEREO")
print("=" * 45)

print("\nCamera intrinsic matrix:")
print(K1)

print("\nLeft camera position:")
print(C1.flatten())

print("\nRight camera position:")
print(C2.flatten())

print(f"\nEstimated baseline: {baseline:.2f} cm")

print("\nReconstructed 3D paper corners:")
print(points_3d)

print(f"\nEstimated depth (Z): {depth:.2f} cm")
print(f"Estimated paper width: {width:.2f} cm")
print(f"Estimated paper length: {length:.2f} cm")

# Compare against US Letter dimensions
# Reference only; paper type is not yet confirmed.
actual_width = 21.59
actual_length = 27.94

width_error = (
    abs(width - actual_width) / actual_width
) * 100

length_error = (
    abs(length - actual_length) / actual_length
) * 100

print("\nComparison against US Letter paper:")
print(f"Width error: {width_error:.2f}%")
print(f"Length error: {length_error:.2f}%")

# Visualize detected corners and boundaries
def visualize(image, paper, card, filename):
    result = image.copy()

    cv2.polylines(
        result,
        [paper.astype(np.int32)],
        True,
        (0, 255, 0),
        10
    )

    cv2.polylines(
        result,
        [card.astype(np.int32)],
        True,
        (255, 0, 0),
        10
    )

    for i, point in enumerate(paper):
        x, y = point.astype(int)

        cv2.circle(
            result, (x, y), 20, (0, 0, 255), -1
        )

        cv2.putText(
            result,
            f"P{i + 1}",
            (x + 25, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 0, 255),
            5
        )

    cv2.imwrite(
        f"{OUTPUT_DIR}/{filename}", result
    )


visualize(
    left,
    paper_left,
    card_left,
    "module7_left_result.jpg"
)

visualize(
    right,
    paper_right,
    card_right,
    "module7_right_result.jpg"
)

print("\nStereo result images saved successfully.")