import cv2
import numpy as np
import os

# ==== Step 1: Load Images ====
master_path = "images/master.jpg"
test_path = "images/test.jpg"

if not os.path.exists(master_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Make sure both master and test images exist in 'images/' folder.")

master = cv2.imread(master_path)
test = cv2.imread(test_path)

# ==== Step 2: Resize test image to match master ====
test = cv2.resize(test, (master.shape[1], master.shape[0]))

# ==== Step 3: Convert to grayscale ====
gray_master = cv2.cvtColor(master, cv2.COLOR_BGR2GRAY)
gray_test = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

# ==== Step 4: Apply Gaussian Blur (reduce noise & lighting issues) ====
gray_master = cv2.GaussianBlur(gray_master, (5, 5), 0)
gray_test = cv2.GaussianBlur(gray_test, (5, 5), 0)

# ==== Step 5: Find absolute difference ====
diff = cv2.absdiff(gray_master, gray_test)

# ==== Step 6: Threshold the difference (adjust sensitivity here) ====
sensitivity = 50  # lower = more sensitive, higher = less sensitive
_, thresh = cv2.threshold(diff, sensitivity, 255, cv2.THRESH_BINARY)

# ==== Step 7: Find contours (regions of difference) ====
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for c in contours:
    (x, y, w, h) = cv2.boundingRect(c)
    cv2.rectangle(test, (x, y), (x + w, y + h), (0, 0, 255), 2)  # red box

# ==== Step 8: Display Results ====
cv2.imshow("Master Image", master)
cv2.imshow("Test Image with Differences", test)
cv2.imshow("Difference Mask", thresh)

print("Comparison complete. Close the image windows or press any key to exit.")

cv2.waitKey(0)
cv2.destroyAllWindows()

# ==== Step 9: Save Output (optional) ====
if not os.path.exists("output"):
    os.makedirs("output")

cv2.imwrite("output/test_with_differences.jpg", test)
cv2.imwrite("output/difference_mask.jpg", thresh)
