# ==========================================
# Project: Object Detection using YOLO
# Step 1: Import Libraries
# ==========================================

from ultralytics import YOLO
import cv2
import os

print("Libraries imported successfully!")

# ==========================================
# Step 2: Load YOLO Model
# ==========================================

model = YOLO("yolo11n.pt")

print("YOLO Model loaded successfully!")

# ==========================================
# Step 3: Set Image Path
# ==========================================

image_path = "input/test.jpg"

print("Image path:", image_path)
print("Image exists:", os.path.exists(image_path))

# ==========================================
# Step 4: Perform Object Detection
# ==========================================

results = model.predict(
    source=image_path,
    conf=0.25
)

print("Object Detection completed!")
# ==========================================
# Step 5: Display Detection Results
# ==========================================

print("\nDetected Objects:")

for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        print(f"{class_name} - Confidence: {confidence:.2f}")

        # Step 6 & 7: Display and Save Detection Output

os.makedirs("outputs", exist_ok=True)

for result in results:

    annotated_image = result.plot()

    output_path = os.path.join("outputs", "detected.jpg")

    cv2.imwrite(output_path, annotated_image)

    print("Image saved:", os.path.exists(output_path))

       