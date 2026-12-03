import cv2
import numpy as np
import os

# MODULE 7 - ROOM DIMENSION ESTIMATION

VIDEO = "static/videos/module7_room.mov"
OUTPUT = "static/module7_results"

os.makedirs(OUTPUT, exist_ok=True)

# Assumed ceiling tile dimensions (meters)
TILE_WIDTH = 0.6096
TILE_HEIGHT = 0.6096

# Selected timestamps
TIME1 = 10.5
TIME2 = 12.0

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise FileNotFoundError("Room video not found.")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
duration = frame_count / fps

print("MODULE 7 - ROOM DIMENSION ESTIMATION")
print("=" * 50)
print(f"Video duration: {duration:.2f} seconds")
print(f"First frame: {TIME1} seconds")
print(f"Second frame: {TIME2} seconds")


# Extract selected frames
def extract_frame(timestamp):
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = cap.read()

    if not success:
        raise RuntimeError(
            f"Cannot extract frame at {timestamp} seconds"
        )

    return frame


frame1 = extract_frame(TIME1)
frame2 = extract_frame(TIME2)

cap.release()

cv2.imwrite(f"{OUTPUT}/room_frame1.jpg", frame1)
cv2.imwrite(f"{OUTPUT}/room_frame2.jpg", frame2)


# Select points manually
def select_points(image, title, labels):

    points = []

    height, width = image.shape[:2]

    scale = min(1100 / width, 700 / height, 1)

    display = cv2.resize(
        image, None, fx=scale, fy=scale
    )

    canvas = display.copy()

    def mouse_callback(event, x, y, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:

            if len(points) >= len(labels):
                return

            original_x = x / scale
            original_y = y / scale

            points.append([original_x, original_y])

            cv2.circle(
                canvas, (x, y), 5, (0, 0, 255), -1
            )

            cv2.putText(
                canvas,
                str(len(points)),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            print(
                f"{labels[len(points)-1]}: "
                f"({original_x:.2f}, {original_y:.2f})"
            )

    print(f"\n{title}")
    print("Select points in this order:")

    for label in labels:
        print(label)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, canvas)
    cv2.setMouseCallback(title, mouse_callback)

    while len(points) < len(labels):

        cv2.imshow(title, canvas)

        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("Selection cancelled.")

    cv2.destroyAllWindows()

    return np.array(points, dtype=np.float32)


# Select the same ceiling tile in both frames
labels = [
    "Tile top-left",
    "Tile top-right",
    "Tile bottom-right",
    "Tile bottom-left"
]

tile1 = select_points(
    frame1,
    "Frame 1 - Ceiling Tile",
    labels
)

tile2 = select_points(
    frame2,
    "Frame 2 - Ceiling Tile",
    labels
)


# Real-world ceiling tile coordinates
world_points = np.array([
    [0, 0, 0],
    [TILE_WIDTH, 0, 0],
    [TILE_WIDTH, TILE_HEIGHT, 0],
    [0, TILE_HEIGHT, 0]
], dtype=np.float32)


# Approximate camera intrinsic matrix
height, width = frame1.shape[:2]

# 24 mm equivalent focal length
focal_pixels = (
    24.0 / np.sqrt(36**2 + 24**2)
) * np.sqrt(width**2 + height**2)

K = np.array([
    [focal_pixels, 0, width / 2],
    [0, focal_pixels, height / 2],
    [0, 0, 1]
], dtype=np.float64)

distortion = np.zeros((5, 1))

print("\nApproximate camera intrinsic matrix:")
print(K)


# Estimate camera positions
success1, rvec1, tvec1 = cv2.solvePnP(
    world_points,
    tile1,
    K,
    distortion,
    flags=cv2.SOLVEPNP_ITERATIVE
)

success2, rvec2, tvec2 = cv2.solvePnP(
    world_points,
    tile2,
    K,
    distortion,
    flags=cv2.SOLVEPNP_ITERATIVE
)

if not success1 or not success2:
    raise RuntimeError("Camera pose estimation failed.")

R1, _ = cv2.Rodrigues(rvec1)
R2, _ = cv2.Rodrigues(rvec2)

C1 = -R1.T @ tvec1
C2 = -R2.T @ tvec2

baseline = np.linalg.norm(C2 - C1)

print("\nCamera position 1 (meters):")
print(C1.flatten())

print("\nCamera position 2 (meters):")
print(C2.flatten())

print(f"\nEstimated baseline: {baseline:.3f} m")

print(
    f"Camera 1 distance from ceiling plane: "
    f"{abs(C1[2, 0]):.3f} m"
)

print(
    f"Camera 2 distance from ceiling plane: "
    f"{abs(C2[2, 0]):.3f} m"
)


# Camera projection matrices
P1 = K @ np.hstack((R1, tvec1))
P2 = K @ np.hstack((R2, tvec2))


# Select corresponding room points
room_labels = [
    "Room point A",
    "Room point B",
    "Room point C",
    "Room point D"
]

room1 = select_points(
    frame1,
    "Frame 1 - Room Points",
    room_labels
)

room2 = select_points(
    frame2,
    "Frame 2 - Room Points",
    room_labels
)


# Triangulate room points
points4D = cv2.triangulatePoints(
    P1,
    P2,
    room1.T,
    room2.T
)

if np.any(np.abs(points4D[3]) < 1e-10):
    raise RuntimeError("Unstable triangulation.")

points3D = (
    points4D[:3] / points4D[3]
).T

print("\nReconstructed 3D room points:")

for i, point in enumerate(points3D):
    print(f"Point {chr(65+i)}: {point}")


# Calculate distances
distance_AB = np.linalg.norm(
    points3D[1] - points3D[0]
)

distance_BC = np.linalg.norm(
    points3D[2] - points3D[1]
)

distance_CD = np.linalg.norm(
    points3D[3] - points3D[2]
)

distance_DA = np.linalg.norm(
    points3D[0] - points3D[3]
)

print("\nESTIMATED ROOM MEASUREMENTS")
print("=" * 50)

print(f"Distance AB: {distance_AB:.3f} m")
print(f"Distance BC: {distance_BC:.3f} m")
print(f"Distance CD: {distance_CD:.3f} m")
print(f"Distance DA: {distance_DA:.3f} m")

print("\nDistances in feet:")

print(f"AB: {distance_AB / 0.3048:.2f} ft")
print(f"BC: {distance_BC / 0.3048:.2f} ft")
print(f"CD: {distance_CD / 0.3048:.2f} ft")
print(f"DA: {distance_DA / 0.3048:.2f} ft")


# Draw results
def save_result(image, tile, room, filename):

    result = image.copy()

    cv2.polylines(
        result,
        [tile.astype(np.int32)],
        True,
        (0, 255, 0),
        5
    )

    cv2.polylines(
        result,
        [room.astype(np.int32)],
        True,
        (255, 0, 0),
        5
    )

    for i, point in enumerate(room):

        x, y = point.astype(int)

        cv2.circle(
            result, (x, y), 10, (0, 0, 255), -1
        )

        cv2.putText(
            result,
            chr(65 + i),
            (x + 15, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3
        )

    cv2.imwrite(
        os.path.join(OUTPUT, filename),
        result
    )


save_result(
    frame1,
    tile1,
    room1,
    "room_frame1_result.jpg"
)

save_result(
    frame2,
    tile2,
    room2,
    "room_frame2_result.jpg"
)

print("\nRoom measurement images saved.")
print("Results folder:", OUTPUT)
print("Processing completed successfully.")