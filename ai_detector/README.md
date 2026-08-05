# Détecteur d'images générées par IA

Ce module fournit le modèle utilisé par la fonctionnalité **"Détecter IA"** de SteganographIA : un CNN qui classe une image comme **réelle** ou **générée par IA**, intégré à la route `/detect-ai` de l'app Flask.

## Sommaire

- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Architecture du modèle](#architecture-du-modèle)
- [Entraînement](#entraînement)
- [Bugs rencontrés et corrigés](#bugs-rencontrés-et-corrigés)
- [Résultats](#résultats)
- [Intégration dans l'app Flask](#intégration-dans-lapp-flask)
- [Fichiers du dossier](#fichiers-du-dossier)
- [Comment ré-entraîner](#comment-ré-entraîner)
- [Limites connues et pistes d'amélioration](#limites-connues-et-pistes-damélioration)

## Dataset

**CIFAKE** (Real and AI-Generated Synthetic Images), dataset public sur Kaggle :
https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

- Images réelles issues de **CIFAR-10** (32×32 px), images IA générées par **Stable Diffusion** à partir des mêmes classes/catégories.
- Structure : `train/{FAKE,REAL}` et `test/{FAKE,REAL}`.
- Parfaitement équilibré : 50 000 REAL + 50 000 FAKE en train, 10 000 + 10 000 en test.
- Téléchargé via `download_dataset.py` (librairie `kagglehub`, pas besoin de compte/API key Kaggle pour ce dataset public).
- Convention de labels : **FAKE = 0**, **REAL = 1** (ordre alphabétique des dossiers), cohérente avec le seuil de `predict.py`.

## Preprocessing

Identique dans `predict.py` (inférence) et `train.py` (entraînement), pour garantir que le modèle voit en production exactement ce qu'il a vu à l'entraînement :

1. Charger l'image, convertir en RGB
2. Resize en 128×128
3. Normaliser : `img_array = np.array(img) / 255.0` (donc en `[0, 1]`, pas `[0, 255]`)
4. Ajouter une dimension batch : `np.expand_dims(img_array, axis=0)`
5. `model.predict(img_array)[0][0]` → un score sigmoid unique
   - `score < 0.5` → **Image générée par IA**, confiance = `(1 - score) * 100`
   - `score >= 0.5` → **Image réelle**, confiance = `score * 100`

## Architecture du modèle

CNN "from scratch" (pas de transfer learning en production) :

```
Input (128, 128, 3)
Conv2D(32, 3x3, relu) → BatchNormalization → MaxPooling2D(2,2)
Conv2D(64, 3x3, relu) → BatchNormalization → MaxPooling2D(2,2)
Conv2D(128, 3x3, relu) → BatchNormalization → MaxPooling2D(2,2)
Flatten
Dense(256, relu) → Dropout(0.5)
Dense(1, sigmoid)
```

~6.5M paramètres. Le `BatchNormalization` après chaque `Conv2D` a été ajouté (absent de la version initiale) pour stabiliser les activations entre couches et accélérer la convergence.

Une architecture alternative par **transfer learning** (MobileNetV2 ou EfficientNetB0, base ImageNet gelée + fine-tuning) est disponible dans `train.py`, désactivée par défaut (`USE_TRANSFER_LEARNING = False`) — voir plus bas.

## Entraînement

### Contrainte d'environnement : pas de TensorFlow

Le venv du projet tourne en **Python 3.14**, pour lequel TensorFlow ne publie aucun wheel. `train.py` et `predict.py`/`app.py` utilisent donc **Keras 3 en standalone avec le backend PyTorch** (`KERAS_BACKEND=torch`) plutôt que `tf.keras`. Le format `.keras` étant backend-agnostic, le modèle s'entraîne et s'utilise normalement.

Conséquence pratique : `tf.keras.utils.image_dataset_from_directory` et `ImageDataGenerator` dépendent tous les deux de `tf.data` en interne et sont donc **inutilisables** dans cet environnement. Le chargement des données passe par une classe `ImageSequence(keras.utils.PyDataset)` custom (lecture PIL + numpy par batch), l'équivalent multi-backend de `tf.keras.utils.Sequence`.

### Sous-échantillonnage (contrainte CPU)

Pas de GPU disponible en local (carte graphique intégrée AMD, pas de CUDA) → torch tourne en CPU pur. Benchmark réel : ~1 seconde/step sur l'architecture ci-dessus, soit **~1h/epoch** sur le dataset complet (100 000 images).

Pour rendre l'itération possible, l'entraînement local se fait sur un **sous-échantillon stratifié équilibré** : `TRAIN_SAMPLES_PER_CLASS = 10000` (donc 20 000 images → 16 000 train / 4 000 validation après split 80/20), configurable dans `train.py`. Réduit le temps à ~14-15 min/epoch.

L'**évaluation finale**, elle, tourne toujours sur le **test set complet** (20 000 images, jamais vues pendant train/val) — un simple passage forward, donc rapide, qui donne des métriques finales statistiquement solides indépendamment de la taille du sous-échantillon d'entraînement.

### Data augmentation

Appliquée uniquement sur le train, volontairement douce (les artefacts de génération IA sont subtils et une augmentation agressive les détruirait) :

- `RandomFlip("horizontal")` — pas de flip vertical (peu réaliste pour une photo)
- `RandomRotation(0.04)` — environ ±14°
- `RandomZoom(0.1)` — ±10%
- `RandomBrightness(0.1, value_range=(0,1))` — voir [bug ci-dessous](#bugs-rencontrés-et-corrigés)
- `RandomContrast(0.1)`
- clip final `[0, 1]` par sécurité

### Callbacks

| Callback | Config | Rôle |
|---|---|---|
| `EarlyStopping` | `monitor='val_loss', patience=5, restore_best_weights=True` | Arrête l'entraînement si `val_loss` ne s'améliore plus pendant 5 epochs consécutives, et restaure les poids du meilleur epoch — évite de garder un modèle qui a commencé à surapprendre |
| `ReduceLROnPlateau` | `monitor='val_loss', factor=0.5, patience=2` | Divise le learning rate par 2 si `val_loss` stagne 2 epochs — affine la convergence sans intervention manuelle |
| `ModelCheckpoint` | `filepath='ai_detector_best.keras', monitor='val_loss', save_best_only=True` | Sauvegarde le meilleur modèle au fil de l'entraînement — filet de sécurité si le process est interrompu |

`EPOCHS = 40` (plafond, `EarlyStopping` coupe généralement bien avant).

### Reprise après interruption

`train.py` supporte la reprise depuis un checkpoint (`RESUME_FROM_CHECKPOINT` / `RESUME_INITIAL_EPOCH`) — utile car l'entraînement complet prend plusieurs heures et une mise à jour Windows (ou tout autre redémarrage) peut interrompre le process en cours de route sans tout perdre.

## Bugs rencontrés et corrigés

**`RandomBrightness` a par défaut `value_range=(0, 255)`.** Nos images sont déjà normalisées en `[0, 1]` (`/255.0` fait *avant* l'augmentation, pour rester cohérent avec `predict.py`). Sans forcer `value_range=(0, 1)`, le delta de luminosité est calculé pour une image `[0, 255]`, ce qui fait exploser nos pixels `[0, 1]` jusqu'à des valeurs de 10+.

Symptôme observé : `loss` bloquée en plateau à ~7.8-7.9 sur des centaines de steps, `accuracy` figée à ~50% (niveau hasard) — le modèle ne convergeait pas du tout. Diagnostiqué en isolant chaque couche d'augmentation, corrigé en passant `value_range=(0, 1)` explicitement + un `np.clip` de sécurité après l'augmentation (couvre aussi le léger dépassement de `RandomContrast`, ~1.02 au lieu de 1.0).

## Résultats

Comparaison sur le **test set complet** (20 000 images), jamais vu pendant l'entraînement :

| | Ancien modèle (placeholder OpenCV puis 1er `.keras`) | Nouveau modèle (CNN + BatchNorm, ré-entraîné) |
|---|---|---|
| Accuracy globale | — | **87%** |
| Recall classe FAKE (détection IA) | **37%** | **90%** |
| Recall classe REAL | — | 84% |

Rapport de classification complet du nouveau modèle :

```
              precision    recall  f1-score   support
        FAKE       0.85      0.90      0.87     10000
        REAL       0.89      0.84      0.86     10000
    accuracy                           0.87     20000
```

Matrice de confusion (lignes = vrai, colonnes = prédit, ordre [FAKE, REAL]) :

```
[[8991 1009]
 [1637 8363]]
```

- Réelles classées IA (faux positifs) : 1637 (16%)
- IA classées réelles (faux négatifs) : 1009 (10%)
- Le modèle penche légèrement vers la suspicion (inverse de l'ancien modèle, qui pêchait par excès de confiance envers "réelle")

Courbe d'accuracy train/val par epoch : [`training_curve.png`](training_curve.png).

Le modèle en production a été entraîné en deux temps (interruption par une mise à jour Windows au milieu, reprise depuis le checkpoint de l'epoch 3) — voir la section reprise ci-dessus.

## Intégration dans l'app Flask

- Le modèle (`ai_detector.keras`) est chargé **une seule fois au démarrage** de `app.py` (`keras.models.load_model`, backend PyTorch), pas à chaque requête.
- `detect_ai_image_bytes()` applique le preprocessing exact décrit plus haut et retourne un dict `{ok, label, confidence, is_ai}` (ou `{ok: False, message}` en cas d'erreur : image invalide, modèle non chargé, erreur d'inférence).
- La route `/detect-ai` (login requis) et le template `templates/detect-ai.html` affichent le label, le pourcentage de confiance et une barre de progression colorée (rouge = IA, vert = réelle), dans le thème dark/Tailwind existant.
- Aucun impact sur les autres fonctionnalités (inscription/RSA, signature LSB, vérification, contribution).

## Fichiers du dossier

| Fichier | Rôle |
|---|---|
| `ai_detector.keras` | **Modèle en production**, chargé par `app.py` |
| `ai_detector.keras.bak` | Backup de l'ancien modèle (avant le ré-entraînement) |
| `ai_detector_best.keras` | Dernier meilleur checkpoint sauvegardé pendant l'entraînement (`ModelCheckpoint`) |
| `ai_detector_retrained.keras` | Sortie brute du dernier run de `train.py`, promue en production après validation des métriques |
| `ai_detector.h5` | Ancien format Keras (legacy), non utilisé — préférer le `.keras` |
| `predict.py` | Script de référence pour tester une image en ligne de commande (`python predict.py chemin_image.jpg`) |
| `train.py` | Script d'entraînement complet (local, backend PyTorch, sous-échantillonné) |
| `train_colab.ipynb` | Notebook équivalent pour Google Colab (vrai TensorFlow + GPU gratuit, dataset complet possible) |
| `download_dataset.py` | Télécharge CIFAKE via `kagglehub` |
| `training_curve.png` | Courbe accuracy train/val du dernier entraînement |
| `save_model.py` | Utilitaire de conversion/sauvegarde de modèle (legacy) |

## Comment ré-entraîner

**En local (CPU, lent, sous-échantillonné) :**
```bash
python ai_detector/download_dataset.py   # si pas deja fait
python ai_detector/train.py
```
Ajuster `TRAIN_SAMPLES_PER_CLASS`, `EPOCHS`, `USE_TRANSFER_LEARNING`/`BACKBONE` en haut du fichier selon le besoin.

**Sur Google Colab (GPU gratuit, dataset complet, beaucoup plus rapide) :**
1. Importer `train_colab.ipynb` sur https://colab.research.google.com
2. `Exécution > Modifier le type d'exécution > GPU`
3. `Exécution > Tout exécuter`
4. Télécharger le `.keras` généré, le renommer `ai_detector.keras` et remplacer le fichier local (après avoir vérifié les métriques affichées en fin de notebook)

Dans les deux cas, `IMG_SIZE = (128, 128)` reste inchangé et `predict.py` n'a **pas besoin d'être modifié**, y compris avec l'option transfer learning (le rescaling spécifique au backbone est intégré directement dans le modèle sauvegardé).

## Limites connues et pistes d'amélioration

- Entraîné sur un sous-ensemble (20 000/100 000 images) pour des raisons de temps CPU — un ré-entraînement sur le dataset complet (local avec plus de patience, ou via Colab) devrait encore améliorer les résultats.
- CIFAKE est composé d'images 32×32 upscalées à 128×128 : le modèle est bon sur ce type de distribution mais sa généralisation à des images IA haute résolution (Midjourney, DALL-E, Stable Diffusion XL en 1024×1024, etc.) n'est pas garantie et mériterait d'être testée.
- Option transfer learning (MobileNetV2/EfficientNetB0) implémentée dans `train.py` mais pas encore comparée en production — pourrait apporter un gain supplémentaire avec moins d'epochs.
- Léger biais vers les faux positifs (images réelles jugées IA) — un dataset d'entraînement plus large ou un ajustement du seuil de décision (actuellement fixe à 0.5) pourrait rééquilibrer selon la priorité voulue (éviter de black-lister des images réelles vs. laisser passer des IA).
