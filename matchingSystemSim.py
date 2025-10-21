import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Mock YOLO detections
def mock_get_yolo_detections(frame_width=1080, frame_height=720):
    """Generates mock YOLO detection results."""
    mock_results = []
    
    # Mock "person"
    mock_results.append({
        "class": "person",
        "confidence": 0.85,
        "bbox": [
            random.randint(100, 300),   # x1
            random.randint(200, 400),   # y1
            random.randint(350, 500),   # x2
            random.randint(500, 650)    # y2
        ]
    })
    
    # Mock "chair"
    mock_results.append({
        "class": "chair",
        "confidence": 0.75,
        "bbox": [
            random.randint(600, 800),
            random.randint(300, 500),
            random.randint(850, 1000),
            random.randint(550, 700)
        ]
    })
    
    return mock_results


def generate_depth_map_from_yolo(detections, frame_width=1080, frame_height=720, grid_size=8):
    """Generates an 8x8 depth map corresponding to YOLO detections."""
    depth_map = np.full((grid_size, grid_size), 4000)  # Default: 4m away
    cell_w = frame_width / grid_size
    cell_h = frame_height / grid_size

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        obj_class = det["class"]

        # Map bounding box coordinates to grid indices
        grid_x1 = int(x1 // cell_w)
        grid_y1 = int(y1 // cell_h)
        grid_x2 = int(x2 // cell_w)
        grid_y2 = int(y2 // cell_h)

        # Clamp indices to grid size
        grid_x1 = max(0, min(grid_size - 1, grid_x1))
        grid_y1 = max(0, min(grid_size - 1, grid_y1))
        grid_x2 = max(0, min(grid_size - 1, grid_x2))
        grid_y2 = max(0, min(grid_size - 1, grid_y2))

        # Assign a simulated distance based on object type
        if obj_class == "person":
            distance = 1500
        elif obj_class == "chair":
            distance = 1800
        else:
            distance = 2500

        # Fill corresponding region in the depth map
        for i in range(grid_y1, grid_y2 + 1):
            for j in range(grid_x1, grid_x2 + 1):
                depth_map[i][j] = distance + np.random.randint(-100, 100)

    return depth_map


def visualize_combined(detections, depth_map, frame_width=1080, frame_height=720, grid_size=8):
    """Shows YOLO bounding boxes and 8x8 heatmap side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left: YOLO bounding boxes on image grid ---
    ax = axes[0]
    ax.set_xlim(0, frame_width)
    ax.set_ylim(0, frame_height)
    ax.set_title("YOLO Bounding Boxes on 8x8 Grid")
    ax.invert_yaxis()

    # Draw grid lines
    for i in range(1, grid_size):
        ax.axvline(i * frame_width / grid_size, color='gray', linestyle='--', linewidth=0.8)
        ax.axhline(i * frame_height / grid_size, color='gray', linestyle='--', linewidth=0.8)

    colors = {"person": "blue", "chair": "green"}
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=colors.get(det["class"], "red"),
                                 facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 10, det["class"], color=colors.get(det["class"], "red"),
                fontsize=10, weight='bold')

    # --- Right: Depth map heatmap ---
    ax2 = axes[1]
    im = ax2.imshow(depth_map, cmap="plasma", origin="upper")
    ax2.set_title("Generated Depth Map (8x8)")
    ax2.set_xlabel("X zones")
    ax2.set_ylabel("Y zones")
    fig.colorbar(im, ax=ax2, label="Distance (mm)")

    plt.tight_layout()
    plt.show()


# Run everything
yoloMock = mock_get_yolo_detections()
depth_map = generate_depth_map_from_yolo(yoloMock)
visualize_combined(yoloMock, depth_map)

print("Mock YOLO Detections:")
for det in yoloMock:
    print(det)

print("\nGenerated Depth Map (8x8):")
print(depth_map)