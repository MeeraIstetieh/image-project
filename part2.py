import cv2
import numpy as np

# Global variables
mode = 0
levels = 8  # Default for quantization

# Trackbar callback
def on_mode_change(val):
    global mode
    mode = val

def on_levels_change(val):
    global levels
    if val > 1:
        levels = val

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

cv2.namedWindow("Webcam - Press 'q' to quit")

# Create trackbars
cv2.createTrackbar("Mode", "Webcam - Press 'q' to quit", 0, 6, on_mode_change)
cv2.createTrackbar("Quant Levels", "Webcam - Press 'q' to quit", 8, 256, on_levels_change)

labels = {
    0: "Original",
    1: "Edge Detection (Sobel)",
    2: "Grayscale Quantization",
    3: "Contrast Enhancement (CLAHE)",
    4: "Soft & Polished",
    5: "Cartoon Filter"
}

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    display = frame.copy()

    if mode == 1:
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = cv2.magnitude(sobelx, sobely)
        display = np.uint8(np.clip(sobel, 0, 255))

    elif mode == 2:
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        step = max(1, 256 // levels)
        quantized = np.floor(gray / step) * step
        display = np.uint8(quantized)

    elif mode == 3:
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=40.0, tileGridSize=(8, 8))
        display = clahe.apply(gray)

    elif mode == 4:
        kernel = np.array([[1, 2, 1],
                           [2, 4, 2],
                           [1, 2, 1]], dtype=np.float32) / 16
        display = cv2.filter2D(display, -1, kernel)

    elif mode == 5:
        color = cv2.bilateralFilter(display, d=9, sigmaColor=300, sigmaSpace=300)
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        laplacian = cv2.Laplacian(gray, cv2.CV_8U, ksize=5)
        _, edges = cv2.threshold(laplacian, 120, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
        step = 64
        quantized = np.uint8((color // step) * step)
        display = cv2.bitwise_and(quantized, quantized, mask=edges)

    # Label overlay
    label = labels.get(mode, "Original")
    cv2.putText(display, f"Mode: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Show result
    cv2.imshow("Webcam - Press 'q' to quit", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
