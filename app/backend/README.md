# Backend Django — BBC News Classifier

API de prédiction qui charge les modèles entraînés dans `notebook/results`. Le backend utilise Spark MLlib pour Naive Bayes et BucketedRandomProjectionLSH + vote majoritaire distribué pour les trois modèles KNN TF-IDF. Java 17 est requis.

## Développement local

Depuis `app/backend` :

```bash
python3 -m pip install --user -r requirements.txt
python3 manage.py check
python3 manage.py runserver 127.0.0.1:8000
```

Le premier appel `/api/predict/` initialise Spark et peut prendre quelques secondes.

## Hébergement de l’API

Le backend peut être exécuté localement ou déployé comme service conteneurisé. Construisez le conteneur avec `app/backend` comme contexte :

```bash
docker build -f app/backend/Dockerfile -t bbc-news-api app/backend
```

Variables d’environnement requises en production :

- `DJANGO_DEBUG=false`
- `DJANGO_SECRET_KEY` : secret généré et configuré dans l’hébergeur, jamais committé
- `DJANGO_ALLOWED_HOSTS` : noms d’hôtes de l’API, séparés par des virgules
- `CORS_ALLOWED_ORIGINS` : origines exactes du frontend, séparées par des virgules
- `PORT` : port fourni par le service

Le conteneur inclut Java 17, les ressources NLTK et les artefacts sous `notebook/results`. Pour Vercel, `vercel.json` route `/api/*` vers ce service. Voir [`../README.md`](../README.md) pour la configuration complète.

## API

- `GET /api/health/` — état du backend et présence des artefacts
- `GET /api/models/` — modèles persistés disponibles et métriques de test
- `POST /api/predict/` — prédiction d’un article en anglais

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"tfidf_nb","title":"Example headline","content":"Article body text"}'
```

La réponse contient une catégorie, un score estimé et les scores par classe; ces scores ne sont pas calibrés comme des probabilités.

L’API de démonstration n’a pas d’authentification ni de limite de débit intégrée. CORS n’est pas un contrôle d’accès contre les appels directs : ajoutez une limite de requêtes ou une protection anti-abus au niveau de l’hébergeur avant une exposition publique.

Les modèles KNN-LSH nécessitent `tfidf_*_lsh_model`, `tfidf_*_lsh_reference` et `tfidf_*_lsh_config.json`. Le notebook les exporte dans ce dossier lors de sa dernière étape; relancez-le après toute modification des résultats. Les classificateurs LDA ne sont pas exposés : le `CountVectorizer` LDA ajusté n’a pas été sauvegardé, et réajuster un autre vocabulaire donnerait des caractéristiques incompatibles.
