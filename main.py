from ultralytics import YOLO
import cv2
import os

# Step 1: Load YOLO Model
print("Loading YOLO Model...")

model = YOLO("yolo11n.pt")

print("YOLO Model loaded successfully!")

# Step 2: Get Input Images
input_folder = "input"

image_files = [
    file for file in os.listdir(input_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Number of images:", len(image_files))

# Step 3: Create Output Folder
os.makedirs("outputs", exist_ok=True)

# Step 4: Initialize Overall Counters
overall_counts = {}
overall_total = 0

# Step 5: Process Each Image
for image_file in image_files:

    image_path = os.path.join(input_folder, image_file)

    print("\n================================")
    print("Processing:", image_file)

    results = model.predict(
        source=image_path,
        conf=0.25
    )

    # Initialize counters for current image
    object_counts = {}
    total_objects = 0

    print("\nDetected Objects:")

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            print(f"{class_name} - Confidence: {confidence:.2f}")

            # Per-image counting
            total_objects += 1
            object_counts[class_name] = object_counts.get(class_name, 0) + 1

            # Overall counting
            overall_total += 1
            overall_counts[class_name] = overall_counts.get(class_name, 0) + 1

        # Save annotated image
        annotated_image = result.plot()

        output_path = os.path.join("outputs", image_file)

        cv2.imwrite(output_path, annotated_image)

    print("\nObject Counting Summary:")
    print("Total Objects:", total_objects)

    for class_name, count in object_counts.items():
        print(f"{class_name}: {count}")

    print("Image saved:", os.path.exists(output_path))


# Step 6: Overall Detection Statistics
print("\n========== Overall Detection Statistics ==========")

print("Total Images Processed:", len(image_files))
print("Total Objects Detected:", overall_total)

print("\nObjects by Class:")

for class_name, count in overall_counts.items():
    print(f"{class_name}: {count}")