import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Image size
IMG_SIZE = 224

# Dummy data (just to initialize weights)
X_dummy = np.random.rand(10, IMG_SIZE, IMG_SIZE, 3)
y_dummy = tf.keras.utils.to_categorical(np.random.randint(3, size=10), num_classes=3)

# Build CNN Model
model = models.Sequential([
    layers.Conv2D(16, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(3, activation='softmax')  # 3 classes
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train briefly (just to initialize properly)
model.fit(X_dummy, y_dummy, epochs=1)

# Save model
model.save("model.h5")

print("✅ model.h5 created successfully and is NOT empty!")