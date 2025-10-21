import random
import numpy as np

# A mock function that simulates a frame's worth of YOLO detections
def mock_get_yolo_detections(frame_width=640, frame_height=480):
    """Generates a list of mock YOLO detection results."""
    # Simulate a scenario with a person and a chair
    mock_results = []
    
    # Mock a "person" detection
    mock_results.append({
        "class": "person",
        "confidence": 0.85,
        # Bounding box coordinates (x1, y1, x2, y2)
        "bbox": [
            random.randint(100, 200),  # x1
            random.randint(100, 300),  # y1
            random.randint(250, 400),  # x2
            random.randint(350, 450)   # y2
        ]
    })
    
    # Mock a "chair" detection
    mock_results.append({
        "class": "chair",
        "confidence": 0.75,
        "bbox": [
            random.randint(400, 500),  # x1
            random.randint(250, 350),  # y1
            random.randint(550, 600),  # x2
            random.randint(380, 450)   # y2
        ]
    })
    
    return mock_results

def mock_get_depth_map(person_detected=True):
    """Generates a mock 8x8 depth map with a nearby object."""
    depth_map = np.full((8, 8), 4000)  # Fill with 4-meter (far away) default
    
    # Simulate a "person" at 1.5 meters away in the center-left zones
    if person_detected:
        for i in range(2, 6):
            for j in range(1, 4):
                depth_map[i][j] = 1500  # 1.5 meters
    
    # Add some variability for realism
    depth_map += np.random.randint(-100, 100, size=(8, 8))
    
    # Set zones near the chair to a shorter distance
    for i in range(3, 7):
        for j in range(5, 7):
            depth_map[i][j] = 1800  # 1.8 meters
            
    return depth_map


yoloMock = mock_get_yolo_detections()
depth_map = mock_get_depth_map()

print(yoloMock )
print("\n")
print(depth_map)