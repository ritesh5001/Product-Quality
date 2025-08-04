from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import joblib
import os

app = Flask(__name__)

IMG_SIZE = 64
MODEL_PATH = 'model/sk_model.pkl'
model = joblib.load(MODEL_PATH)
class_names = ['High', 'Medium', 'Low']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    if file:
        try:
            image = Image.open(file).resize((IMG_SIZE, IMG_SIZE)).convert('L')
            img_array = np.array(image).flatten().reshape(1, -1)
            prediction = model.predict(img_array)[0]
            proba = model.predict_proba(img_array)[0]
            confidence = round(proba[prediction] * 100, 2)
            return jsonify({
                'quality': class_names[prediction],
                'confidence': f"{confidence}%"
            })
        except Exception as e:
            return jsonify({'error': str(e)})
    return jsonify({'error': 'No image uploaded'}), 400

if __name__ == '__main__':
    app.run(debug=True)
