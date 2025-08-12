import os
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from fft_preprocessing import apply_fft

app = Flask(__name__)
model = load_model("model/visionary_neuralnet.h5")


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        file = request.files['file']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (28, 28))
        img = apply_fft(img)
        img = img.reshape(1, 28, 28, 1) / 255.0
        prediction = np.argmax(model.predict(img))
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
