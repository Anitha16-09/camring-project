import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# 1. Load Image
# -----------------------------
image = cv2.imread("cam.jpg")

if image is None:
    print("Error: cam.jpg not found in folder")
    exit()

original = image.copy()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Blur to reduce noise
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# -----------------------------
# 2. Edge Detection
# -----------------------------
edges = cv2.Canny(blur, 50, 150)

cv2.imwrite("1_edges.png", edges)

# -----------------------------
# 3. Detect Circle Center
# -----------------------------
circles = cv2.HoughCircles(
    gray,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=100,
    param1=50,
    param2=30,
    minRadius=100,
    maxRadius=500
)

if circles is not None:
    circles = np.uint16(np.around(circles))
    x_center, y_center, r = circles[0][0]
else:
    # fallback: use image center
    y_center, x_center = gray.shape[0]//2, gray.shape[1]//2
    print("Hough failed, using image center")

print("Detected Center:", x_center, y_center)

# Draw detected center
cv2.circle(original, (x_center, y_center), 5, (255, 0, 0), -1)
cv2.imwrite("2_center_detected.png", original)

# -----------------------------
# 4. Extract Edge Coordinates
# -----------------------------
edge_points = np.column_stack(np.where(edges > 0))

radii_data = []

for point in edge_points:
    y, x = point

    dx = x - x_center
    dy = y - y_center

    radius = np.sqrt(dx**2 + dy**2)
    angle = np.degrees(np.arctan2(dy, dx))

    if angle < 0:
        angle += 360

    radii_data.append([angle, radius])

radii_data = np.array(radii_data)

# -----------------------------
# 5. Analyze Radius per Degree
# -----------------------------
angles = np.arange(0, 360, 1)

inner_radius = []
outer_radius = []

for ang in angles:
    mask = (radii_data[:,0] >= ang) & (radii_data[:,0] < ang + 1)
    selected = radii_data[mask]

    if len(selected) > 0:
        radii = selected[:,1]
        inner_radius.append(np.min(radii))
        outer_radius.append(np.max(radii))
    else:
        inner_radius.append(np.nan)
        outer_radius.append(np.nan)

inner_radius = np.array(inner_radius)
outer_radius = np.array(outer_radius)

distance = outer_radius - inner_radius

# -----------------------------
# 6. Draw Inner & Outer Edges
# -----------------------------
output = image.copy()

for ang, r_in, r_out in zip(angles, inner_radius, outer_radius):

    if not np.isnan(r_in):

        # Inner edge point (green)
        x_in = int(x_center + r_in * np.cos(np.radians(ang)))
        y_in = int(y_center + r_in * np.sin(np.radians(ang)))

        # Outer edge point (red)
        x_out = int(x_center + r_out * np.cos(np.radians(ang)))
        y_out = int(y_center + r_out * np.sin(np.radians(ang)))

        cv2.circle(output, (x_in, y_in), 1, (0,255,0), -1)
        cv2.circle(output, (x_out, y_out), 1, (0,0,255), -1)

cv2.imwrite("3_inner_outer_edges.png", output)

# -----------------------------
# 7. Plot Distance vs Angle
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(angles, distance)
plt.xlabel("Angle (Degrees)")
plt.ylabel("Radial Distance (Pixels)")
plt.title("Distance Between Inner and Outer Edge")
plt.grid()
plt.savefig("4_distance_plot.png")
plt.close()

# -----------------------------
# 8. Save Data to CSV
# -----------------------------
df = pd.DataFrame({
    "Angle (deg)": angles,
    "Inner Radius (px)": inner_radius,
    "Outer Radius (px)": outer_radius,
    "Distance (px)": distance
})

df.to_csv("5_cam_ring_measurements.csv", index=False)

print("=================================")
print("Processing Complete ✅")
print("Check your project folder for:")
print("1_edges.png")
print("2_center_detected.png")
print("3_inner_outer_edges.png")
print("4_distance_plot.png")
print("5_cam_ring_measurements.csv")
print("=================================")