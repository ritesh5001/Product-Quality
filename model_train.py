import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
from PIL import Image

dataset_dir = 'dataset/'
model_file = 'model/sk_model.pkl'
image_size = 64

X, y = [], []
labels = {'High': 0, 'Medium': 1, 'Low': 2}

for quality in labels:
    folder_path = os.path.join(dataset_dir, quality)
    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)
        try:
            img = Image.open(img_path).resize((image_size, image_size)).convert('L')
            X.append(np.array(img).flatten())
            y.append(labels[quality])
        except:
            continue

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

os.makedirs('model', exist_ok=True)
joblib.dump(model, model_file)

predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
