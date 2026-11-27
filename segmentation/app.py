import cv2
from ultralytics import YOLO

# 1. Load your model
model = YOLO('seg.pt')

# 2. Set the path to your new test image
image_path = r'D:\Computer Vision\Segmentation\p1.jpg' # Change this for each test

# 3. Run prediction and get the annotated image
results = model(image_path)
annotated_frame = results[0].plot()

# 4. Display the result
cv2.imshow("Model Test", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()