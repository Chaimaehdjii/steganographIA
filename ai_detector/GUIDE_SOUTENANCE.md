# Détecteur d'images IA — Guide pour la soutenance

Version simple et orale de ce module. Pour tous les détails techniques, voir [README.md](README.md).

## En une phrase

On a remplacé un faux détecteur (une heuristique OpenCV qui ne détectait presque rien) par un **vrai réseau de neurones (CNN)** entraîné sur des vraies données, capable de dire si une image est réelle ou générée par IA avec **87% de précision**.

## Le problème de départ

La plateforme avait un bouton "Détecter IA" qui ne faisait rien de sérieux : il mesurait juste le flou d'une image (variance du Laplacien, une technique OpenCV basique) et devinait au hasard. Ce n'était qu'un placeholder posé en attendant un vrai modèle.

## Ce qu'on a fait — vue d'ensemble

```
  Image uploadée
        │
        ▼
  Preprocessing (RGB, resize 128x128, normalisation 0-1)
        │
        ▼
  Modèle CNN entraîné (Keras)
        │
        ▼
  Score entre 0 et 1
   < 0.5 → "Image générée par IA"
  >= 0.5 → "Image réelle"
```

1. **Dataset** : CIFAKE (Kaggle), 100 000 images réelles + IA équilibrées, déjà classées dans des dossiers `REAL`/`FAKE`.
2. **Modèle** : un CNN "from scratch" — 3 blocs Convolution + BatchNormalization + Pooling, puis une couche dense, puis une sortie sigmoïde (réel ou IA).
3. **Entraînement** : avec de la data augmentation légère (rotation, flip, zoom, luminosité), et 3 mécanismes automatiques pour bien entraîner sans surveillance :
   - **EarlyStopping** : arrête tout seul quand le modèle arrête de progresser
   - **ReduceLROnPlateau** : ralentit l'apprentissage progressivement pour affiner
   - **ModelCheckpoint** : sauvegarde le meilleur modèle en continu (utile si ça plante)
4. **Évaluation** : testé sur 20 000 images jamais vues pendant l'entraînement, pour avoir un score honnête.
5. **Intégration** : le modèle est chargé une seule fois au démarrage du serveur (pas à chaque clic), et branché sur le bouton "Détecter IA" existant.

## Les chiffres clés (à retenir)

| | Avant (placeholder) | Après (notre modèle) |
|---|---|---|
| Détection des images IA | ~37% | **~90%** |
| Précision globale | non mesurable (heuristique) | **87%** |

En clair : avant, le système ratait 2 images IA sur 3. Maintenant il en détecte 9 sur 10.

## Les défis rencontrés (bon à raconter en soutenance)

Un jury apprécie toujours de voir la démarche, pas juste le résultat final. Trois obstacles concrets rencontrés :

1. **Environnement technique** : impossible d'installer TensorFlow (version de Python trop récente). Solution : utiliser Keras 3 avec un autre moteur de calcul (PyTorch) en dessous — même résultat, sans changer le code du modèle.
2. **Un bug qui bloquait l'apprentissage** : au premier essai, le modèle n'apprenait rien (bloqué à 50% de précision, comme s'il devinait au hasard). Diagnostic : un des filtres d'augmentation d'image (variation de luminosité) était mal calibré et "cassait" les images avant qu'elles n'entrent dans le modèle. Une fois corrigé, l'apprentissage a démarré normalement.
3. **Interruption pendant l'entraînement** : une mise à jour Windows a redémarré l'ordinateur en pleine nuit, en plein milieu de l'entraînement (qui dure plusieurs heures sur un ordinateur sans carte graphique dédiée). Grâce à la sauvegarde automatique (`ModelCheckpoint`), on a pu reprendre exactement où on s'était arrêté plutôt que tout recommencer.

## Questions probables du jury (et réponses courtes)

**"Pourquoi ce dataset ?"**
CIFAKE est public, déjà annoté et équilibré (autant d'images réelles que d'IA), ce qui évite un travail de collecte/étiquetage manuel et garantit un entraînement sans biais de classe.

**"Pourquoi un CNN et pas un modèle pré-entraîné (transfer learning) ?"**
Les deux options existent dans le code (`train.py`). On a commencé par un CNN simple pour avoir un modèle rapide à entraîner et facile à expliquer ; l'option transfer learning (MobileNetV2/EfficientNetB0) est prête mais pas encore comparée en production.

**"Comment le modèle est-il utilisé dans l'application ?"**
Il est chargé une seule fois au démarrage du serveur Flask (pas à chaque requête, pour ne pas ralentir l'app), et appelé par la route `/detect-ai` qui applique le même prétraitement qu'à l'entraînement avant de lui donner l'image.

**"Quelles sont les limites ?"**
- Entraîné sur un sous-ensemble du dataset (contrainte de temps/puissance de calcul locale)
- Le dataset est en petite résolution (32×32 agrandi) — la généralisation à des images IA très haute résolution (Midjourney, DALL-E récents) n'est pas garantie
- Le modèle a un léger biais : il est un peu trop méfiant envers les vraies images (plus de faux positifs que de faux négatifs)

**"Comment améliorer encore ?"**
Entraîner sur le dataset complet (avec un GPU, via Google Colab par exemple — un notebook est déjà prêt : `train_colab.ipynb`), ou tester l'option transfer learning.

## Pour la démo live

1. Se connecter sur la plateforme, aller sur "Détecter IA"
2. Uploader une image clairement réelle (photo perso) → doit ressortir "Image réelle" avec un bon pourcentage de confiance
3. Uploader une image générée par IA (ex: trouvée sur internet, style "photo IA trop parfaite") → doit ressortir "Image générée par IA"
4. Bonus : expliquer que le pourcentage affiché est directement le score de sortie du modèle, pas une valeur inventée
