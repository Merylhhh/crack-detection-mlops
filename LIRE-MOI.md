# Détection des fissures • étape 18
Copier app, tests, models/model_card.json et les deux fichiers requirements-*.txt à la racine du dépôt. Fusionner les dossiers, remplacer uniquement les fichiers vides. Garder les poids, .gitignore et .venv existants. Dans PowerShell, depuis le projet avec .venv actif, exécuter chaque ligne séparément.

    python -m pip install -r requirements-app.txt
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    python -m uvicorn app.main:app --reload

Placer les deux fichiers de confiance models/best_resnet18.pth et models/best_unet.pth avant le démarrage. Relancer le serveur après remplacement des poids. Les versions sont les 16 premiers caractères du SHA-256 des fichiers. Le JSON décrit les architectures, les versions sont ajoutées au chargement. Ajouter les références MLflow et DVC au JSON après les expériences.
Sans les poids ou PyTorch, le serveur démarre en mode dégradé avec un message dans le terminal. /health et /model-card renvoient 503. L’interface et la validation des entrées restent disponibles. L’image de sortie est limitée à 1 200 px sur son grand côté. Le masque et la superposition sont des PNG en base64.

## Vérifier
http://127.0.0.1:8000/ui pour les figures 5.1 à 5.3. Importer une photo, cliquer sur Analyser, puis essayer un PDF. http://127.0.0.1:8000/docs pour tester les trois routes. Vérifier HTTP 200 sur /health avant une vraie prédiction.

## Tests dans un deuxième terminal
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-tests.txt
    python -m pytest tests/unit tests/integration -v --cov=app --cov-report=html --cov-report=term-missing
    python -m playwright install chromium
    python -m pytest tests/e2e -v --headed

Un test ignoré (skipped) indique une validation incomplète. Le test navigateur couvre le rejet de PDF et la réinitialisation. Le test avec modèles vérifie la réponse sur une image synthétique, pas la précision. Avant la CI, prévoir les poids et rendre obligatoire leur présence.
