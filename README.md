Object Detection using YOLO

A Computer Vision project that uses the YOLO model to detect and classify objects in multiple images, calculate object counts, and save annotated detection results.

Project Features

* Object Detection using YOLO.
* Multiple Image Processing.
* Confidence Score for each detected object.
* Per-Image Object Counting.
* Class-wise Object Statistics.
* Overall Detection Statistics across all images.
* Saving Annotated Images.

Technologies Used

* Python
* Ultralytics YOLO
* OpenCV
* OS Module

Project Structure

OBJECT-DETECTION-USING-YOLO/
│
├── input/
│   ├── test.jpg
│   ├── bus.jpg
│   └── zidane.jpg
│
├── outputs/
│   └── Annotated Detection Images
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

Installation

1. Clone the repository:

git clone https://github.com/doniaayman99/Object-Detection-using-YOLO.git

2. Navigate to the project folder:

cd Object-Detection-using-YOLO

3. Install the required libraries:

pip install -r requirements.txt

Run the Project

python main.py

The model processes all supported images inside the input folder and saves the annotated results in the outputs folder.

Detection Results

The project displays:

* Detected object names.
* Confidence scores.
* Total objects detected in each image.
* Number of objects per class.
* Overall detection statistics across all processed images.

Future Improvements

* Video Object Detection.
* Adjustable Confidence Threshold.
* Real-Time Object Detection.

Author

Donia Ayman

Computer and Communication Engineering Student

GitHub Profile
### Sample Detection Results

**Bus Detection**

![Bus Detection](screenshots/bus.jpg)

**Test Image Detection**

![Test Image Detection](screenshots/test.jpg)

**Zidane Detection**

![Zidane Detection](screenshots/zidane.jpg)