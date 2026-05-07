import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("pcb_defect_model.h5")

# Image path
img_path = "test_pcb.webp.webp.webp"

# Load image
img = image.load_img(img_path, target_size=(180, 180))

# Convert image
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# Prediction
prediction = model.predict(img_array)

score = tf.nn.softmax(prediction[0])

classes = ["defect", "good"]

result = classes[np.argmax(score)]

print("\nPrediction:", result)

# Show image
plt.imshow(img)
plt.title(f"Prediction: {result}")
plt.axis("off")
plt.show()