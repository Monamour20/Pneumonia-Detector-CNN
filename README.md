# 🫁 Pneumonia Detection using Deep Learning (CNN)

## 📌 Project Overview
This project is a deep learning-based medical imaging system that detects Pneumonia from chest X-ray images using a Convolutional Neural Network (CNN).  

The model is trained on a publicly available chest X-ray dataset and can classify images into:
- NORMAL 🩺
- PNEUMONIA 🫁

The project includes training, evaluation, and a Gradio-based web interface for real-time predictions.

---

## 🧠 Model Architecture
- Image Rescaling (1/255 normalization)
- 3 Convolutional Layers (ReLU activation)
- MaxPooling Layers
- Fully Connected Dense Layer
- Dropout (0.5) for regularization
- Sigmoid output layer for binary classification

---

## 📊 Dataset
Chest X-ray dataset from Kaggle:  
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Dataset structure expected:

data/
├── train/
├── val/
└── test/

---

## 📈 Results
- Binary Classification: NORMAL vs PNEUMONIA
- Test Accuracy: ~90% (depending on training)

---

## 🚀 Features
✔ CNN trained on medical dataset  
✔ Model saving & loading  
✔ Modular project structure  
✔ Gradio web interface for predictions  
✔ Clean GitHub-ready code  

---

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- NumPy
- Gradio
- PIL

---

## 📂 Project Structure
