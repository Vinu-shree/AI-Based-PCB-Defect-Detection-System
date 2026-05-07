# AI-Based PCB Defect Detection System

## Project Overview
This project is an AI-based PCB (Printed Circuit Board) defect detection system developed using Python, TensorFlow, and Tkinter GUI.

The model can classify PCB images into:
- Good PCB
- Defective PCB

The system allows users to upload a PCB image and predicts whether the PCB is defective or not with confidence percentage.

---

## Features
- Deep Learning based PCB classification
- GUI interface using Tkinter
- Upload PCB image
- Predict PCB condition
- Confidence score display
- Trained CNN model

---

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Tkinter
- PIL (Pillow)

---

## Project Structure

AI_PCB_Defect_Detection_System/
│
├── dataset/
│   ├── defect/
│   └── good/
│
├── main.py
├── test.py
├── gui.py
├── pcb_defect_model.h5
├── requirements.txt
└── README.md

---

## Model Training

The CNN model is trained using PCB image datasets.

Training Parameters:
- Epochs: 20
- Optimizer: Adam
- Loss Function: SparseCategoricalCrossentropy

---

## How to Run

### Step 1: Install Requirements

pip install -r requirements.txt

### Step 2: Train Model

python main.py

### Step 3: Test Model

python test.py

### Step 4: Run GUI

python gui.py

---

## Output
The system displays:
- Uploaded PCB image
- Prediction result
- Confidence percentage

Example:
- Prediction: Good
- Confidence: 99.98%

---

## Future Improvements
- Real-time PCB defect detection
- Webcam support
- Multiple defect categories
- Advanced CNN architectures

---

## Author
Developed by:
Vinushree A A