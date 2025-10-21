import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Max measurable distance of the sensor (mm)
MAX_DISTANCE = 3500

# Object classes with realistic distance ranges (mm)
OBJECT_TYPES = {
    "person": (400, 2000),  # closer min distance
    "chair": (800, 2800),
    "table": (1000, 3000)
}

def mock_get_yolo_detections(num_objects=2, overlap=False, frame_width=1080, frame_height=720):
    """
    Generates mock YOLO detection results with realistic object distances.
    """
    mock_results = []
    object_names = list(OBJECT_TYPES.keys())

    for i in range(num_objects):
        obj_class = random.choice(object_names)
        dist_range = OBJECT_TYPES[obj_class]
        distance = random.randint(dist_range[0], dist_range[1])  # random realistic distance

        # Create random bounding boxes
        if overlap and i > 0:
            base = mock_results[0]["bbox"]
            x1 = base[0] + random.randint(-50, 50)
            y1 = base[1] + random.randint(-50, 50)
            x2 = base[2] + random.randint(-50, 50)
            y2 = base[3] + random.randint(-50, 50)
        else:
            x1 = random.randint(50, frame_width - 300)
            y1 = random.randint(50, frame_height - 300)
            w = random.randint(150, 300)
            h = random.randint(150, 300)
            x2 = min(frame_width - 1, x1 + w)
            y2 = min(frame_height - 1, y1 + h)

        mock_results.append({
            "class": obj_class,
            "confidence": round(random.uniform(0.7, 0.95), 2),
            "bbox": [x1, y1, x2, y2],
            "distance": distance
        })
    
    return mock_results


def generate_depth_map_from_yolo(detections, frame_width=1080, frame_height=720, grid_size=8):
    """
    Generates an 8x8 depth map corresponding to YOLO detections.
    The background has realistic "far" distance values (simulating the environment).
    """
    # Background distances vary between 3.0 and 3.5 m
    depth_map = np.random.randint(3000, MAX_DISTANCE + 1, size=(grid_size, grid_size))
    cell_w = frame_width / grid_size
    cell_h = frame_height / grid_size

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        distance = det["distance"]

        # Map bounding box coordinates to grid indices
        grid_x1 = int(x1 // cell_w)
        grid_y1 = int(y1 // cell_h)
        grid_x2 = int(x2 // cell_w)
        grid_y2 = int(y2 // cell_h)

        # Clamp indices
        grid_x1 = max(0, min(grid_size - 1, grid_x1))
        grid_y1 = max(0, min(grid_size - 1, grid_y1))
        grid_x2 = max(0, min(grid_size - 1, grid_x2))
        grid_y2 = max(0, min(grid_size - 1, grid_y2))

        # Update region for detected object
        for i in range(grid_y1, grid_y2 + 1):
            for j in range(grid_x1, grid_x2 + 1):
                new_depth = distance + np.random.randint(-70, 70)
                depth_map[i][j] = min(depth_map[i][j], new_depth)

    return depth_map


def visualize_combined(detections, depth_map, frame_width=1080, frame_height=720, grid_size=8):
    """Displays YOLO bounding boxes and a wider 8x8 depth map."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))  # wider figure

    # --- Left: YOLO bounding boxes ---
    ax = axes[0]
    ax.set_xlim(0, frame_width)
    ax.set_ylim(0, frame_height)
    ax.set_title("YOLO Bounding Boxes on 8x8 Grid")
    ax.invert_yaxis()

    for i in range(1, grid_size):
        ax.axvline(i * frame_width / grid_size, color='gray', linestyle='--', linewidth=0.8)
        ax.axhline(i * frame_height / grid_size, color='gray', linestyle='--', linewidth=0.8)

    colors = {"person": "blue", "chair": "green", "table": "orange"}
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=colors.get(det["class"], "red"),
                                 facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 10,
                f"{det['class']} ({det['distance']} mm)",
                color=colors.get(det["class"], "red"),
                fontsize=10, weight='bold')

    # --- Right: Depth map (wider & stretched) ---
    ax2 = axes[1]
    im = ax2.imshow(depth_map, cmap="plasma", origin="upper", 
                    vmin=800, vmax=MAX_DISTANCE, 
                    extent=[0, frame_width, frame_height, 0], 
                    aspect='auto')  # stretch width to match frame

    ax2.set_title("Generated Depth Map (8x8, Wider View)")
    ax2.set_xlabel("X zones (scaled to frame width)")
    ax2.set_ylabel("Y zones (scaled to frame height)")
    fig.colorbar(im, ax=ax2, label="Distance (mm)", shrink=0.9)

    plt.tight_layout()
    plt.show()


def analyze_objects_with_depth(detections, depth_map, frame_width=1080, frame_height=720, grid_size=8, warning_threshold=1000):
    """
    Combines YOLO detections and depth map to estimate object distance, determine relative position,
    and assess proximity warnings.

    Returns:
        list of dicts: Each dict contains class, confidence, estimated_distance, position_label, and warning flag
    """
    results = []

    #Allow us to determine the  cell with and height from the depth map given a certain image w and h (resolution)
    cell_w = frame_width / grid_size
    cell_h = frame_height / grid_size

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]

        # Map bounding box to grid coordinates
        grid_x1 = int(x1 // cell_w)
        grid_y1 = int(y1 // cell_h)
        grid_x2 = int(x2 // cell_w)
        grid_y2 = int(y2 // cell_h)

        # Clamp within bounds
        grid_x1 = max(0, min(grid_size - 1, grid_x1))
        grid_y1 = max(0, min(grid_size - 1, grid_y1))
        grid_x2 = max(0, min(grid_size - 1, grid_x2))
        grid_y2 = max(0, min(grid_size - 1, grid_y2))

        # Extract the depth values in that region
        region = depth_map[grid_y1:grid_y2+1, grid_x1:grid_x2+1]
        if region.size > 0:
            est_distance = np.mean(region)
        else:
            est_distance = MAX_DISTANCE  # fallback if region empty

        # --- Determine position label (top/bottom + left/right) ---
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # Horizontal zones
        if cx < frame_width / 3:
            horiz = "left"
        elif cx < (2 * frame_width / 3):
            horiz = "center"
        else:
            horiz = "right"

        # Vertical zones
        if cy < frame_height / 3:
            vert = "top"
        elif cy < (2 * frame_height / 3):
            vert = "middle"
        else:
            vert = "bottom"

        position_label = f"{vert} {horiz}"

        # Determine if object is too close
        warning = est_distance < warning_threshold

        results.append({
            "class": det["class"],
            "confidence": det["confidence"],
            "estimated_distance_mm": round(float(est_distance), 2),
            "position": position_label,
            "warning": warning
        })

    return results



# =====================
# MAIN SIMULATION TEST
# =====================
num_objects = 3
overlap = False

yoloMock = mock_get_yolo_detections(num_objects=num_objects, overlap=overlap)
depth_map = generate_depth_map_from_yolo(yoloMock)

#mock values and
print("Mock YOLO Detections:")
for det in yoloMock:
    print(det)

print("\nGenerated Depth Map (8x8):")
print(depth_map)

#analyzed objects
analyzed_objects = analyze_objects_with_depth(yoloMock, depth_map)
print("\nAnalyzed Objects with Depth Info:")
for obj in analyzed_objects:
    print(obj)

visualize_combined(yoloMock, depth_map)