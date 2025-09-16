import cv2
import matplotlib.pyplot as plt
import numpy as np
import random

img = cv2.imread("image1.jpg")

if img is None:
    print("Image not found! Check the file path.")
else:
    print("Image loaded successfully.")


cv2.putText(
    img,                     
    "Bisan&Meera - 12217007&12217095",             
    (100, 100),              
    cv2.FONT_HERSHEY_SIMPLEX,
    1,                       
    (255, 255, 255),        
    2                        
)
cv2.imwrite("watermarked.jpg", img)  # Save the new image with watermark

#task1:

# Load the image in grayscale mode
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)



if gray is None:
    print("Failed to load the image.")
else:
    print("Grayscale image created.")

# Save the grayscale image
cv2.imwrite("gray_image.jpg", gray)


#task2:

# Split channels: BGR
b, g, r = cv2.split(img)

# Function to print stats
def print_stats(channel, name):
    print(f"{name} Channel:")
    print(f"   ▸ Min      : {np.min(channel)}")
    print(f"   ▸ Max      : {np.max(channel)}")
    print(f"   ▸ Mean     : {np.mean(channel):.2f}")
    print(f"   ▸ Median   : {np.median(channel)}")
    print(f"   ▸ Std Dev  : {np.std(channel):.2f}")
    print(f"   ▸ Variance : {np.var(channel):.2f}")

# Print stats for each channel
print_stats(b, "Blue")
print_stats(g, "Green")
print_stats(r, "Red")

# Image dimensions
height, width, channels = img.shape
print(f"Image dimensions: {width} x {height}")
print(f"Number of channels: {channels}")

#task3:


# Generate a random brightness scaling factor
c = random.uniform(0.4, 2.0)
print(f"Brightness scale factor for grayscale (c): {c:.2f}")

# Apply brightness modification to grayscale: s = c * r
bright_gray = np.clip(c * gray, 0, 255).astype(np.uint8)

# Save the modified grayscale image
cv2.imwrite("brightness_modified_gray.jpg", bright_gray)
print("Brightness-modified grayscale image saved as 'brightness_modified_gray.jpg'")




#task5: Brightness Correction using Histogram Equalization

# Apply histogram equalization to the dark grayscale image
corrected = cv2.equalizeHist(bright_gray)

#Apply Gamma Correction after Equalization
gamma = 1.5  
corrected_gamma = np.clip((corrected / 255.0) ** (1/gamma) * 255, 0, 255).astype(np.uint8)

cv2.imwrite("brightness_corrected_gamma.jpg", corrected_gamma)
print("Gamma-corrected image saved as 'brightness_corrected_gamma.jpg'")


# Save the corrected image
cv2.imwrite("brightness_corrected.jpg", corrected)
print("Brightness-corrected image saved as 'brightness_corrected.jpg'")


# Apply CLAHE to gamma-corrected image
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
clahe_img = clahe.apply(corrected_gamma)

# Save the CLAHE-corrected image
cv2.imwrite("clahe_corrected.jpg", clahe_img)
print("CLAHE-corrected image saved as 'clahe_corrected.jpg'")


#Compare All Histograms 
plt.figure(figsize=(20, 4))

plt.subplot(1, 4, 1)
plt.hist(bright_gray.ravel(), bins=256, range=(0, 256), color='gray')
plt.title("Original (Darkened)")

plt.subplot(1, 4, 2)
plt.hist(corrected.ravel(), bins=256, range=(0, 256), color='green')
plt.title("After Histogram Equalization")

plt.subplot(1, 4, 3)
plt.hist(corrected_gamma.ravel(), bins=256, range=(0, 256), color='orange')
plt.title("After Gamma Correction")

plt.subplot(1, 4, 4)
plt.hist(clahe_img.ravel(), bins=256, range=(0, 256), color='purple')
plt.title("After CLAHE")

plt.tight_layout()
plt.savefig("histogram_comparison_all_with_CLAHE.png")
plt.show()




#task6
def add_salt_and_pepper_noise(image, salt_ratio=0.03, pepper_ratio=0.03):
    noisy_image = image.copy()
    row, col = image.shape
    num_salt = int(salt_ratio * row * col)
    num_pepper = int(pepper_ratio * row * col)

    # Salt (white)
    coords = [np.random.randint(0, i, num_salt) for i in image.shape]
    noisy_image[coords[0], coords[1]] = 255

    # Pepper (black)
    coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
    noisy_image[coords[0], coords[1]] = 0

    return noisy_image

original = gray.copy()
noisy = add_salt_and_pepper_noise(original)
cv2.imwrite("noisy_image.jpg", noisy)


#task7

# Mean filter (blurs edges more)
mean_filtered = cv2.blur(noisy, (3, 3))
cv2.imwrite("mean_filtered.jpg", mean_filtered)

# Median filter (better for salt & pepper)
median_filtered = cv2.medianBlur(noisy, 3)
cv2.imwrite("median_filtered.jpg", median_filtered)

# Sharpening kernel
sharpen_kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])

sharpened = cv2.filter2D(median_filtered, -1, sharpen_kernel)
cv2.imwrite("sharpened.jpg", sharpened)


# Visual comparison of noise reduction and sharpening
plt.figure(figsize=(15, 5))
titles = ['Noisy', 'Mean Filtered', 'Median Filtered', 'Sharpened']
images = [noisy, mean_filtered, median_filtered, sharpened]

for i in range(4):
    plt.subplot(1, 4, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.savefig("filter_comparison.png")
plt.show()



