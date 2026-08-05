# save_model.py
import tensorflow as tf

# Recharger et re-sauvegarder au bon format
model = tf.keras.models.load_model("ai_detector.h5", compile=False)
model.save("ai_detector.keras")
print("Modèle re-sauvegardé : ai_detector.keras")