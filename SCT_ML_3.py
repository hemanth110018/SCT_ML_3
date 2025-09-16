import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# -----------------------------
# 1. Correct Path
# -----------------------------
base_path = "/Users/khemanth/Documents/Internship/Dataset/archive/PetImages"
categories = ["Cat", "Dog"]

# -----------------------------
# 2. Load and preprocess images
# -----------------------------
def load_images(path, limit=1000):
    data = []
    labels = []
    original_images = []  # Store resized images for display

    for idx, category in enumerate(categories):
        folder = os.path.join(path, category)
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue
        for img_name in os.listdir(folder)[:limit]:
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img_resized = cv2.resize(img, (64, 64))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

                data.append(img_resized.flatten())  # For training
                original_images.append(img_rgb)     # For display
                labels.append(idx)

    return np.array(data), np.array(labels), np.array(original_images)

# Load images
X, y, original_images = load_images(base_path)

# Check if images loaded
if X.size == 0 or y.size == 0:
    raise ValueError("No images found. Check folder paths and image files.")

# -----------------------------
# 3. Split into train/test
# -----------------------------
X_train, X_test, y_train, y_test, orig_train, orig_test = train_test_split(
    X, y, original_images, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train SVM
# -----------------------------
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# -----------------------------
# 5. Evaluate
# -----------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc*100:.2f}%")

# -----------------------------
# 6. Show sample test images with predictions
# -----------------------------
plt.figure(figsize=(12, 8))

for i in range(min(9, len(orig_test))):  # Safely handle <9 images
    plt.subplot(3, 3, i + 1)
    plt.imshow(orig_test[i])
    true_label = categories[y_test[i]]
    pred_label = categories[y_pred[i]]
    color = "green" if y_test[i] == y_pred[i] else "red"
    plt.title(f"True: {true_label}\nPred: {pred_label}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.show()
