# predict.py
import tensorflow as tf
import numpy as np
from PIL import Image
import sys

# Charger le modèle
model = tf.keras.models.load_model("ai_detector.keras")

def predict_image(image_path):
    # Charger et préparer l'image
    img = Image.open(image_path).convert("RGB").resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prédiction
    score = model.predict(img_array)[0][0]

    if score < 0.5:
        label = "🤖 IMAGE AI (FAKE)"
        confidence = (1 - score) * 100
    else:
        label = "📷 IMAGE RÉELLE"
        confidence = score * 100

    print(f"\n{'='*40}")
    print(f"Image    : {image_path}")
    print(f"Résultat : {label}")
    print(f"Confiance: {confidence:.1f}%")
    print(f"{'='*40}\n")

# Lancer avec le chemin de l'image en argument
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python predict.py chemin_image.jpg")
    else:
        predict_image(sys.argv[1])