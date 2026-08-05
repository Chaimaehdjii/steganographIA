import kagglehub
import os

path = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")
print("Dataset téléchargé ici :", path)

# Vérifier la structure
for root, dirs, files in os.walk(path):
    level = root.replace(path, '').count(os.sep)
    if level < 3:
        indent = '  ' * level
        print(f"{indent}{os.path.basename(root)}/")