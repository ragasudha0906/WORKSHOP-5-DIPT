# WORKSHOP-5-License Plate Detection using OpenCV and Haar Cascade Classifier
## NAME: RAGASUDHA R
## REG NO: 212224230215

## AIM

To detect vehicle number plates using OpenCV and Haar Cascade Classifier, highlight the detected number plate with a rectangle, and blur the number plate region.

## PROCEDURE

Step 1: Import the required libraries such as OpenCV, Matplotlib, urllib.request, and os.

Step 2: Download and load the Haar Cascade XML file for number plate detection.

Step 3: Read the input car image using OpenCV.

Step 4: Convert the input image into grayscale.

Step 5: Detect the number plate using the Haar Cascade Classifier.

Step 6: Draw a green rectangle around the detected number plate.

Step 7: Apply Gaussian Blur to the detected number plate region.

Step 8: Display the original image, detected number plate image, and blurred image.

Step 9: Save the detected and blurred images.

## CODE

```python
import cv2
import matplotlib.pyplot as plt
import urllib.request
import os

xml_path = "haarcascade_russian_plate_number.xml"
url = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_russian_plate_number.xml"

if not os.path.exists(xml_path):
    urllib.request.urlretrieve(url, xml_path)

img = cv2.imread("car_plate.jpg")

if img is None:
    raise FileNotFoundError("car_plate.jpg not found.")

plate_cascade = cv2.CascadeClassifier(xml_path)

if plate_cascade.empty():
    raise FileNotFoundError("Cascade XML file not loaded.")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

plates = plate_cascade.detectMultiScale(
    gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
)

detected_img = img.copy()
blurred_img = img.copy()

for (x, y, w, h) in plates:
    cv2.rectangle(detected_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    roi = blurred_img[y:y+h, x:x+w]
    blurred_img[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 0)

print("Total number plates detected:", len(plates))

plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("1. Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(detected_img, cv2.COLOR_BGR2RGB))
plt.title("2. Detected Number Plate")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(blurred_img, cv2.COLOR_BGR2RGB))
plt.title("3. Blurred Number Plate")
plt.axis("off")

plt.tight_layout()
plt.show()

cv2.imwrite("detected_image.jpg", detected_img)
cv2.imwrite("blurred_image.jpg", blurred_img)

print("All output images saved successfully.")
```
## OUTPUT

<img width="672" height="547" alt="image" src="https://github.com/user-attachments/assets/364a0cdf-3472-4618-8453-69579aafc1e8" />

<img width="671" height="567" alt="image" src="https://github.com/user-attachments/assets/c7901ede-39c2-4735-897f-9f378f9afa4d" />

<img width="682" height="562" alt="image" src="https://github.com/user-attachments/assets/3d08980d-0fe0-45b6-860e-c765d8462d44" />

## RESULT

Thus, the vehicle number plate was detected using OpenCV and Haar Cascade Classifier. The detected number plate was highlighted with a green rectangle and successfully blurred.
