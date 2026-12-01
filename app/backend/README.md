# Backend Django — BBC News Classifier

API locale utilisant les modèles déjà entraînés et sauvegardés dans `../../notebook/results`.

## Installation

Depuis `app/backend` :

```bash
python3 -m pip install --user -r requirements.txt
python3 -m pip install --user ipykernel
```

Le backend utilise le Python local, sans virtual environment. Java 17 doit être accessible à PySpark.

Installer les ressources nécessaires à la lemmatisation une fois :

```bash
python3 - <<'PY'
import nltk
for package in [
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
]:
    nltk.download(package, quiet=True)
PY
```

## Lancement

Depuis la racine du dossier `app/backend` :

```bash
python3 manage.py runserver 127.0.0.1:8000
```

Le premier appel `/api/predict/` charge Spark et les artefacts en mémoire, il peut donc prendre quelques secondes. Garder ce terminal actif pendant les tests.

## API

- `GET /api/health/` — état du backend et présence des artefacts
- `GET /api/models/` — modèles persistés disponibles et métriques de test du notebook
- `POST /api/predict/` — prédiction d’un article

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"tfidf_nb","title":"Example headline","content":"Article body text"}'
```

Réponse : catégorie prédite, score estimé et scores par classe. Ces scores ne sont pas des probabilités calibrées.

Les classificateurs LDA ne sont pas exposés car la notebook ne sauvegardait pas le `CountVectorizer` entraîné pour LDA; reconstruire un vocabulaire différent donnerait des prédictions incorrectes.
