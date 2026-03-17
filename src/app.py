from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

import os
from flask import Flask

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), '..', 'templates')
)
model = tf.keras.models.load_model("model/coral_model.h5")
classes = ['bleached', 'damaged', 'healthy']

def prepare_image(image):
    image = image.resize((128, 128))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']
    if file.filename == '':
        return "No selected file"

    image = Image.open(file)

    img = prepare_image(image)
    pred = model.predict(img)

    class_index = np.argmax(pred)
    confidence = np.max(pred)

    return render_template(
        "index.html",
        prediction=classes[class_index],
        confidence=round(confidence * 100, 2)
    )
if __name__ == "__main__":
    app.run(debug=True)