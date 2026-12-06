# Application BBC News Classifier

**Auteur : Yahya Bouchak**

Application de démonstration composée d’une interface React/Vite et d’une API de prédiction. La page principale permet de tester un article avec six modèles TF-IDF sauvegardés (dont trois KNN-LSH Spark). La page `/performance` présente les mesures enregistrées pour huit expériences, y compris les expériences LDA non servies par l’API.

## Architecture de déploiement

```mermaid
flowchart LR
    Browser["Navigateur"] --> Vercel["Vercel Services"]
    Vercel -->|"/api/*"| Django["app/backend<br/>Django + Spark"]
    Vercel -->|"autres routes"| React["app/frontend<br/>React + Vite"]
    Django --> Artifacts["app/backend/notebook/results<br/>artefacts Spark"]
    Static["src/data/performance.js<br/>métriques + matrices"] --> Vercel
```

En production, Vercel héberge le frontend et le backend Django comme deux services du même projet. Le backend tourne dans un conteneur avec Java 17 et Spark, et charge les modèles copiés sous `app/backend/notebook/results`.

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
| TF-IDF | Aucune | KNN-LSH Spark | Oui après export du notebook |
| TF-IDF | Variance Threshold | KNN-LSH Spark | Oui après export du notebook |
| TF-IDF | Chi-square | KNN-LSH Spark | Oui après export du notebook |
| LDA | Aucune | KNN | Non |
| LDA | Aucune | Naive Bayes | Non |

Le meilleur modèle dans la dernière exécution enregistrée est TF-IDF + Naive Bayes (accuracy 97,19 %, F1 macro 97,09 %). Les trois KNN servis par l’API utilisent Spark MLlib BucketedRandomProjectionLSH et un vote majoritaire; ils sont approximatifs et s’appuient sur les références LSH exportées par le notebook. Les artefacts LSH des KNN et leurs références doivent être générés par une exécution du notebook modifié; la page Performance montre déjà les résultats LSH, mais les options KNN restent indisponibles dans le formulaire tant que ces artefacts ne sont pas présents. Le notebook n’a pas sauvegardé le CountVectorizer LDA ajusté. Réajuster un vectoriseur LDA indépendant produirait des indices différents; ces deux modèles ne peuvent donc pas faire une inférence LDA cohérente à partir des artefacts actuels.

La page Performances est un rapport statique compilé dans le frontend depuis `src/data/performance.js`, accompagné des graphiques PNG exportés depuis `notebook/results/`. Les tableaux et matrices restent visibles si le backend est indisponible.

## Déployer l’application complète sur Vercel

Le `vercel.json` racine déclare deux services : `app/frontend` et `app/backend`. Réglez le framework du projet Vercel sur **Services**. Configurez en production `DJANGO_DEBUG=false`, un `DJANGO_SECRET_KEY` aléatoire, `DJANGO_ALLOWED_HOSTS=.vercel.app` et `CORS_ALLOWED_ORIGINS=https://mega-data-pi.vercel.app`, puis lancez `vercel --prod` depuis la racine du dépôt.

Vercel route `/api/*` vers Django et les autres chemins vers le frontend. L’API et le frontend sont de même origine; aucune URL d’API Vite séparée n’est nécessaire. Les services partagent un seul domaine et sont déployés ensemble.

Les graphiques de comparaison, les huit images de matrice de confusion et les illustrations EDA sont copiés sous `app/frontend/public/performance/` et servis avec le frontend; ils ne nécessitent pas l’API d’inférence.

## Déployer le backend sur un hôte compatible Docker

Le Dockerfile utilise `app/backend` comme contexte et y trouve ses propres artefacts :

```bash
docker build -f app/backend/Dockerfile -t bbc-news-api app/backend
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
| `DJANGO_ALLOWED_HOSTS` | `.vercel.app` sur Vercel, ou les noms d’hôte de l’API séparés par des virgules |
| `CORS_ALLOWED_ORIGINS` | Origine(s) frontend autorisée(s), avec protocole HTTPS, séparées par des virgules |
| `PORT` | Port fourni par la plateforme; le conteneur utilise `8000` par défaut |

Le conteneur installe Java 17, télécharge les ressources NLTK nécessaires et embarque `app/backend/notebook/results`. L’API est exposée sur `/api/health/`, `/api/models/` et `/api/predict/`. La première inférence peut être lente en raison du démarrage du contexte Spark.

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

L’API de démonstration n’a pas d’authentification ni de limitation de débit applicative. Les quotas du plan Vercel limitent l’usage global, mais ne remplacent pas une protection contre les abus.
