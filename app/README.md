# Application BBC News Classifier

**Auteur : Yahya Bouchak**

Application de démonstration composée d’une interface React/Vite et d’une API de prédiction. La page principale permet de tester un article avec six classificateurs TF-IDF sauvegardés. La page `/performance` présente les mesures enregistrées pour huit expériences, y compris les expériences LDA non servies par l’API.

## Architecture de déploiement

```mermaid
flowchart LR
    Browser["Navigateur"] --> Vercel["Vercel<br/>React + Vite"]
    Vercel -->|"même origine /api/*"| Functions["Fonctions Python"]
    Functions --> Portable["vercel_backend/artifacts<br/>TF-IDF + six modèles"]
    Local["Développement local"] --> Django["Django + Spark<br/>Java 17"]
    Django --> Artifacts["notebook/results<br/>artefacts Spark"]
    Static["src/data/performance.js<br/>métriques + matrices"] --> Vercel
```

En production, Vercel héberge à la fois l’interface et les routes API Python. L’exporteur [`../notebook/export_vercel_artifacts.py`](../notebook/export_vercel_artifacts.py) convertit les poids Spark sauvegardés en données portables et conserve les modèles KNN scikit-learn. L’inférence applique le vocabulaire TF-IDF, les sélecteurs et les paramètres appris; elle ne réentraîne pas les modèles. Le runtime Spark/Java reste utilisé par Django en développement local ou via Docker.

### Flux d’une prédiction

1. React envoie `model_id`, `title` et `content` en JSON à `POST /api/predict`.
2. La fonction Python valide la requête et prépare le texte anglais : retrait des balises HTML et URL, normalisation, stopwords et lemmatisation.
3. Le vocabulaire et les poids TF-IDF exportés appliquent les caractéristiques apprises durant l’entraînement.
4. L’API applique si nécessaire le sélecteur de caractéristiques, puis l’un des six classificateurs.
5. L’API renvoie la catégorie, les scores par classe et le nombre de termes traités.

Ne remplacez pas le pipeline TF-IDF enregistré par un vectoriseur réajusté sur l’article reçu : les indices de caractéristiques seraient incompatibles avec les modèles.

## Modèles

| Représentation | Sélection | Classificateur | Disponible dans l’API |
|---|---|---|---|
| TF-IDF | Aucune | Naive Bayes | Oui |
| TF-IDF | Variance Threshold | Naive Bayes | Oui |
| TF-IDF | Chi-square | Naive Bayes | Oui |
| TF-IDF | Aucune | KNN | Oui |
| TF-IDF | Variance Threshold | KNN | Oui |
| TF-IDF | Chi-square | KNN | Oui |
| LDA | Aucune | KNN | Non |
| LDA | Aucune | Naive Bayes | Non |

Le meilleur modèle dans le jeu de test est TF-IDF + Naive Bayes (accuracy 97,19 %, F1 macro 97,09 %). Le notebook n’a pas sauvegardé le CountVectorizer LDA ajusté. Réajuster un vectoriseur LDA indépendant produirait des indices différents; ces deux modèles ne peuvent donc pas faire une inférence LDA cohérente à partir des artefacts actuels.

La page Performances est un rapport statique compilé dans le frontend depuis `src/data/performance.js`, accompagné des graphiques PNG exportés depuis `notebook/results/`. Les tableaux et matrices restent visibles si le backend est indisponible.

## Déployer l’application complète sur Vercel avec CLI

Le projet Vercel fourni est lié à la racine du dépôt (`./`). Les artefacts portables doivent être présents dans `vercel_backend/artifacts/` avant le déploiement. Depuis la racine du dépôt, réexportez-les si nécessaire puis déployez :

```bash
python3 -m pip install -r notebook/requirements-vercel-export.txt
python3 notebook/export_vercel_artifacts.py
vercel
vercel --prod
```

`vercel` crée un déploiement Preview; `vercel --prod` publie le frontend et les fonctions API sur le domaine de production. Gardez le **Root Directory** du projet Vercel à `./`. La configuration racine utilise :

- Installation : `npm ci --prefix app/frontend`
- Build : `npm --prefix app/frontend run build`
- Dossier publié : `app/frontend/dist`
- Fonctions Python : `api/*.py`, avec les fichiers de `vercel_backend/`
- Réécriture SPA vers `index.html` pour la navigation directe sur `/performance`

L’API est de même origine que le frontend : aucune variable `VITE_API_BASE_URL` ni configuration CORS n’est requise. Si cette ancienne variable est encore configurée dans le projet Vercel, supprimez-la de tous les environnements :

```bash
vercel env remove VITE_API_BASE_URL --confirm-name VITE_API_BASE_URL
```

Vérifiez ensuite le déploiement :

```bash
curl -fsS https://mega-data.vercel.app/api/health
curl -fsS https://mega-data.vercel.app/api/models
```

Le plan gratuit Vercel comporte des quotas et limites d’exécution; l’hébergement est gratuit dans ces limites, pas illimité.

Le fichier [`app/frontend/vercel.json`](./frontend/vercel.json) reste disponible si vous créez un projet Vercel séparé dont le Root Directory est uniquement `app/frontend`. Pour le projet `mega-data` créé depuis la racine, utilisez le `vercel.json` racine.

Les graphiques de comparaison, les huit images de matrice de confusion et les illustrations EDA sont copiés sous `app/frontend/public/performance/` et servis avec le frontend; ils ne nécessitent pas l’API d’inférence.

## Déployer le backend sur un hôte compatible Docker

Le Dockerfile doit être construit depuis la racine du dépôt, afin d’inclure les artefacts versionnés `notebook/results/` :

```bash
docker build -f app/backend/Dockerfile -t bbc-news-api .
```

Pour un essai local du conteneur, fournissez une clé Django secrète et l’origine frontend :

```bash
docker run --rm -p 8000:8000 \
  -e DJANGO_DEBUG=false \
  -e DJANGO_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')" \
  -e DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1 \
  -e CORS_ALLOWED_ORIGINS=http://localhost:5173 \
  bbc-news-api
```

Pour l’hôte public, configurez ses variables d’environnement :

| Variable | Configuration |
|---|---|
| `DJANGO_DEBUG` | `false` |
| `DJANGO_SECRET_KEY` | Secret aléatoire propre à l’environnement, fourni par l’hôte; ne pas committer |
| `DJANGO_ALLOWED_HOSTS` | Noms d’hôte de l’API, séparés par des virgules, sans `https://` |
| `CORS_ALLOWED_ORIGINS` | Origine(s) frontend autorisée(s), avec protocole HTTPS, séparées par des virgules |
| `PORT` | Port fourni par la plateforme; le conteneur utilise `8000` par défaut |

Le conteneur installe Java 17, télécharge les ressources NLTK nécessaires et embarque `notebook/results`. L’API est exposée sur `/api/health/`, `/api/models/` et `/api/predict/`. La première inférence peut être lente en raison du démarrage du contexte Spark.

Prévoyez au moins 2 Go de mémoire disponible pour le processus Spark et davantage de marge pour le système; le démarrage initial et le chargement du modèle entraînent un délai à froid.

## Exécution locale

Terminal backend :

```bash
cd app/backend
python3 -m pip install --user -r requirements.txt
python3 manage.py check
python3 manage.py runserver 127.0.0.1:8000
```

Terminal frontend :

```bash
cd app/frontend
npm install
npm run dev
```

En local, Vite transmet `/api` à `http://127.0.0.1:8000`; les fonctions API Vercel ne sont pas nécessaires pour ce flux.

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/api/health` | État du service et artefacts présents |
| GET | `/api/models` | Modèles disponibles et métriques sauvegardées |
| POST | `/api/predict` | Prédiction; JSON avec `model_id`, `title` et `content` |

Exemple JSON : `{"model_id":"tfidf_nb","title":"Example headline","content":"Article body in English."}`.

Les scores de classe sont les scores retournés par les classificateurs et ne sont pas calibrés comme probabilités de certitude. Les modèles attendent de l’anglais, la langue du corpus.

## Limites de l’API publique

L’API Vercel est une démonstration sans authentification ni limitation de débit applicative. Les quotas du plan Vercel limitent l’usage global, mais ne remplacent pas une protection contre les abus. La variante Django locale ou conteneurisée démarre Spark à la première prédiction et consomme davantage de ressources.
