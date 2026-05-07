import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load trained model
model = tf.keras.models.load_model("pcb_defect_model.h5")

# Create window
root = tk.Tk()
root.title("AI PCB Defect Detection")
root.geometry("500x500")

# Label
label = tk.Label(root, text="Upload PCB Image", font=("Arial", 16))
label.pack(pady=10)

# Image display
image_label = tk.Label(root)
image_label.pack()

# Result label
result_label = tk.Label(root, text="", font=("Arial", 16))
result_label.pack(pady=10)

def upload_image():
    file_path = filedialog.askopenfilename()

    if file_path:
        # Load and display image
        img = Image.open(file_path)
        img = img.resize((250, 250))
        img_display = ImageTk.PhotoImage(img)

        image_label.config(image=img_display)
        image_label.image = img_display

        # Prepare image for AI model
        img = image.load_img(file_path, target_size=(180, 180))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array)

        score = tf.nn.softmax(prediction[0])

        classes = ["defect", "good"]

        result = classes[np.argmax(score)]
        confidence = 100 * np.max(score)
        result_text= f"prediction:{result}\nConfidence:{confidence:.2f}%"

        result_label.config(text=result_text)

# Upload button
upload_button = tk.Button(root, text="Upload Image", command=upload_image)
upload_button.pack(pady=20)

# Run GUI
root.mainloop()