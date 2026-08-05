# train.py
#
# Entrainement du detecteur d'images generees par IA (dataset CIFAKE, classification binaire).
#
# Backend Keras force sur PyTorch (pas TensorFlow) car TensorFlow n'a pas de wheel
# disponible pour la version de Python de ce projet. keras.utils.image_dataset_from_directory
# et ImageDataGenerator dependent tous les deux de tf.data en interne -> inutilisables ici.
# Le chargement des donnees passe donc par un keras.utils.PyDataset custom (PIL + numpy),
# l'equivalent multi-backend de tf.keras.utils.Sequence.
import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import random

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

import keras
from keras import layers, models, callbacks, applications

# ── Configuration ────────────────────────────────────────────────────────────
DATASET_PATH = r"C:\Users\chadd\.cache\kagglehub\datasets\birdy654\cifake-real-and-ai-generated-synthetic-images\versions\3"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 40
SEED = 42

# Sous-echantillonnage stratifie du train (dataset complet = 50000 par classe).
# Remonter a 50000 pour un entrainement complet une fois l'architecture validee.
TRAIN_SAMPLES_PER_CLASS = 10000
VAL_SPLIT = 0.2

# Option transfer learning (desactivee par defaut). MobileNetV2 recommande sur
# CPU (convolutions separables en profondeur, nettement plus rapides que les
# blocs squeeze-excite + activation Swish d'EfficientNetB0).
USE_TRANSFER_LEARNING = False
BACKBONE = "mobilenetv2"  # "mobilenetv2" ou "efficientnetb0"
FINE_TUNE_LAYERS = 30  # nb de couches finales du backbone a degeler en phase 2

OUT_DIR = os.path.dirname(__file__)
BEST_CHECKPOINT_PATH = os.path.join(OUT_DIR, "ai_detector_best.keras")
FINAL_MODEL_PATH = os.path.join(OUT_DIR, "ai_detector_retrained.keras")

# Reprise apres interruption (ex: reboot machine) : recharge les poids du
# meilleur checkpoint et reprend a partir de l'epoch indiquee au lieu de
# repartir de zero. Le split train/val reste identique car SEED est fixe.
RESUME_FROM_CHECKPOINT = False
RESUME_INITIAL_EPOCH = 0

# Convention de labels : FAKE=0, REAL=1 (identique a l'ordre alphabetique utilise
# par l'ancien flow_from_directory, et coherente avec le seuil 0.5 de predict.py :
# score < 0.5 -> IA, score >= 0.5 -> reelle).
CLASS_TO_LABEL = {"FAKE": 0, "REAL": 1}


# ── Chargement des chemins d'images ──────────────────────────────────────────
def list_images(folder, label, limit=None, seed=SEED):
    files = sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if limit is not None and limit < len(files):
        rng = random.Random(seed)
        files = files[:]
        rng.shuffle(files)
        files = files[:limit]
    paths = [os.path.join(folder, f) for f in files]
    return paths, [label] * len(paths)


def load_split(split, limit_per_class=None):
    paths, labels = [], []
    for cls, label in CLASS_TO_LABEL.items():
        p, l = list_images(os.path.join(DATASET_PATH, split, cls), label, limit=limit_per_class)
        paths += p
        labels += l
    return paths, labels


# ── Data pipeline (PyDataset, backend-agnostic, sans TensorFlow) ────────────
class ImageSequence(keras.utils.PyDataset):
    """Charge les images par batch via PIL/numpy et applique l'augmentation
    (RandomFlip/Rotation/Zoom/Brightness/Contrast) uniquement sur le train."""

    def __init__(self, paths, labels, batch_size=BATCH_SIZE, img_size=IMG_SIZE,
                 augment=False, shuffle=True, preprocess=None, **kwargs):
        super().__init__(**kwargs)
        self.paths = np.array(paths)
        self.labels = np.array(labels, dtype="float32")
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.preprocess = preprocess  # rescaling additionnel pour transfer learning
        self.indices = np.arange(len(self.paths))
        if self.shuffle:
            np.random.default_rng(SEED).shuffle(self.indices)

        self.augmenter = None
        if augment:
            self.augmenter = models.Sequential([
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.04),
                layers.RandomZoom(0.1),
                # value_range=(0,1) car nos images sont deja normalisees /255.0
                # (le defaut de RandomBrightness est (0,255) : sans ce parametre,
                # le delta de luminosite explose des pixels en [0,1] jusqu'a ~10+,
                # ce qui fait diverger l'entrainement).
                layers.RandomBrightness(0.1, value_range=(0, 1)),
                layers.RandomContrast(0.1),
            ])

    def __len__(self):
        return int(np.ceil(len(self.paths) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_x = np.zeros((len(batch_idx), *self.img_size, 3), dtype="float32")
        for i, data_idx in enumerate(batch_idx):
            img = Image.open(self.paths[data_idx]).convert("RGB").resize(self.img_size)
            batch_x[i] = np.array(img, dtype="float32") / 255.0
        batch_y = self.labels[batch_idx].reshape(-1, 1)

        if self.augmenter is not None:
            batch_x = keras.ops.convert_to_numpy(self.augmenter(batch_x, training=True))
            batch_x = np.clip(batch_x, 0.0, 1.0)
        if self.preprocess is not None:
            batch_x = self.preprocess(batch_x)

        return batch_x, batch_y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.default_rng(SEED).shuffle(self.indices)


# ── Architectures ─────────────────────────────────────────────────────────────
def build_cnn_model():
    model = models.Sequential([
        layers.Input((*IMG_SIZE, 3)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model, None


def build_transfer_model(backbone_name=BACKBONE):
    """Transfer learning avec base ImageNet gelee. IMG_SIZE reste (128,128) donc
    predict.py n'a pas besoin de changer. Les images arrivent normalisees en
    [0,1] (comme predict.py) -> on applique le rescaling attendu par chaque
    backbone a l'INTERIEUR du modele sauvegarde, pour que predict.py reste
    universel quel que soit le modele charge.
    """
    input_shape = (*IMG_SIZE, 3)

    if backbone_name == "mobilenetv2":
        base = applications.MobileNetV2(input_shape=input_shape, include_top=False,
                                         weights="imagenet", pooling="avg")
        # MobileNetV2 attend du [-1, 1] (preprocess_input = x/127.5 - 1).
        # Nos images sont deja en [0,1] -> equivalent a x*2 - 1.
        rescale = layers.Rescaling(scale=2.0, offset=-1.0)
    elif backbone_name == "efficientnetb0":
        base = applications.EfficientNetB0(input_shape=input_shape, include_top=False,
                                            weights="imagenet", pooling="avg")
        # EfficientNet normalise en interne a partir de pixels [0,255].
        rescale = layers.Rescaling(scale=255.0)
    else:
        raise ValueError(f"Backbone inconnu: {backbone_name}")

    base.trainable = False

    inputs = layers.Input(input_shape)
    x = rescale(inputs)
    x = base(x, training=False)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model, base


# ── Entrainement ──────────────────────────────────────────────────────────────
def build_callbacks(checkpoint_path):
    return [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        callbacks.ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True),
    ]


def evaluate_on_test(model, test_seq):
    y_true, y_pred_proba = [], []
    for i in range(len(test_seq)):
        x, y = test_seq[i]
        proba = model.predict(x, verbose=0).ravel()
        y_true.extend(y.ravel().tolist())
        y_pred_proba.extend(proba.tolist())

    y_true = np.array(y_true, dtype=int)
    y_pred = (np.array(y_pred_proba) >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print("\nMatrice de confusion (lignes=vrai, colonnes=predit) [FAKE, REAL] :")
    print(cm)

    print("\nRapport de classification :")
    print(classification_report(y_true, y_pred, target_names=["FAKE", "REAL"]))

    real_classee_ia = cm[1][0]   # vrai REAL predit FAKE
    ia_classee_reelle = cm[0][1]  # vrai FAKE predit REAL

    print(f"Images reelles classees comme IA (faux positifs) : {real_classee_ia}")
    print(f"Images IA classees comme reelles (faux negatifs)  : {ia_classee_reelle}")
    if real_classee_ia > ia_classee_reelle:
        print("-> Le modele penche vers plus de FAUX POSITIFS (il est trop suspicieux envers les images reelles).")
    elif ia_classee_reelle > real_classee_ia:
        print("-> Le modele penche vers plus de FAUX NEGATIFS (il laisse passer des images generees par IA).")
    else:
        print("-> Faux positifs et faux negatifs sont equilibres.")

    return cm


def main():
    print(f"Backend Keras: {keras.backend.backend()}")
    print(f"Transfer learning: {USE_TRANSFER_LEARNING} ({BACKBONE if USE_TRANSFER_LEARNING else 'CNN from scratch'})")

    # Sous-echantillonnage stratifie du train + split train/val
    all_paths, all_labels = load_split("train", limit_per_class=TRAIN_SAMPLES_PER_CLASS)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths, all_labels, test_size=VAL_SPLIT, random_state=SEED, stratify=all_labels
    )
    # Test set complet, jamais vu pendant train/val -> evaluation finale honnete
    test_paths, test_labels = load_split("test")

    print(f"Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

    train_seq = ImageSequence(train_paths, train_labels, augment=True, shuffle=True)
    val_seq = ImageSequence(val_paths, val_labels, augment=False, shuffle=False)
    test_seq = ImageSequence(test_paths, test_labels, augment=False, shuffle=False)

    base = None
    if RESUME_FROM_CHECKPOINT and os.path.exists(BEST_CHECKPOINT_PATH):
        print(f"\nReprise depuis le checkpoint : {BEST_CHECKPOINT_PATH} (epoch initiale {RESUME_INITIAL_EPOCH})")
        model = keras.models.load_model(BEST_CHECKPOINT_PATH)
        if USE_TRANSFER_LEARNING:
            # necessaire pour retrouver la reference au backbone pour la phase 2
            base = model.get_layer(index=2)
    elif USE_TRANSFER_LEARNING:
        model, base = build_transfer_model(BACKBONE)
    else:
        model, base = build_cnn_model()

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()

    print("\nEntrainement en cours (phase 1)...")
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=EPOCHS,
        initial_epoch=RESUME_INITIAL_EPOCH if RESUME_FROM_CHECKPOINT else 0,
        callbacks=build_callbacks(BEST_CHECKPOINT_PATH),
    )

    # Phase 2 : fine-tuning des dernieres couches du backbone (transfer learning uniquement)
    if USE_TRANSFER_LEARNING and base is not None:
        print(f"\nDegel des {FINE_TUNE_LAYERS} dernieres couches de {BACKBONE} pour fine-tuning...")
        base.trainable = True
        for layer in base.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False

        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5),
                       loss="binary_crossentropy", metrics=["accuracy"])

        history_ft = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=EPOCHS,
            callbacks=build_callbacks(BEST_CHECKPOINT_PATH),
        )
        for k in history.history:
            history.history[k] += history_ft.history[k]

    model.save(FINAL_MODEL_PATH)
    print(f"\nModele sauvegarde : {FINAL_MODEL_PATH}")
    print("(le modele de production ai_detector.keras n'est PAS ecrase automatiquement "
          "-- verifie les metriques ci-dessous avant de le remplacer)")

    # ── Evaluation finale sur le test set complet ────────────────────────────
    print("\n" + "=" * 60)
    print("EVALUATION FINALE SUR LE TEST SET")
    print("=" * 60)
    evaluate_on_test(model, test_seq)

    # ── Courbe accuracy ───────────────────────────────────────────────────────
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("Accuracy par epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(OUT_DIR, "training_curve.png"))
    print("Courbe sauvegardee : training_curve.png")


if __name__ == "__main__":
    main()
