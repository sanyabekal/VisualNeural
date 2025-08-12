import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from fft_preprocessing import apply_fft

# Load dataset
def load_data(data_dir):
    X, y = [], []
    for label, folder in enumerate(sorted(os.listdir(data_dir))):
        folder_path = os.path.join(data_dir, folder)
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (28, 28))
            img = apply_fft(img)
            X.append(img)
            y.append(label)
    X = np.array(X).reshape(-1, 28, 28, 1) / 255.0
    y = to_categorical(y)
    return X, y

print("[INFO] Loading training data...")
X_train, y_train = load_data("data/train")
print("[INFO] Loading test data...")
X_test, y_test = load_data("data/test")

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(y_train.shape[1], activation='softmax')
])

model.compile(optimizer=Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
print("[INFO] Training model...")
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=15, batch_size=32)
model.save("model/visionary_neuralnet.h5")
print("[INFO] Model saved to model/visionary_neuralnet.h5")
