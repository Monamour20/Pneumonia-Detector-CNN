import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model once when file runs
model = tf.keras.models.load_model("models/pneumonia_cnn.h5")

def predict_pneumonia(img):
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img.astype('uint8'))

    img = img.resize((224,224))
    img_array = np.expand_dims(np.array(img)/255.0, axis=0)

    pred = model.predict(img_array)

    return "PNEUMONIA Detected 🫁" if pred[0][0] > 0.5 else "NORMAL 🩺"