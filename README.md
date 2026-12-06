# BBC News Classifier — Groupe 29

**Auteur : Yahya Bouchak**

## Objectif

Ce projet compare des modèles de classification de textes sur les archives BBC et propose une interface web pour tester les modèles TF-IDF entraînés. Un article en anglais est classé dans une des cinq catégories : `business`, `entertainment`, `politics`, `sport` ou `tech`.

## Données et architecture

Le dataset fourni est un TSV stocké sous `notebook/dataset/bbc-news-data.csv`. Il contient 2 225 articles bruts (`category`, `filename`, `title`, `content`). Après prétraitement, l’expérience utilise 2 127 articles, séparés en 1 700 pour l’entraînement et 427 pour le test.

```mermaid
flowchart LR
    D["BBC News TSV<br/>2 225 articles"] --> N["Notebook<br/>préparation, EDA, entraînement"]
    N --> R["notebook/results<br/>modèles et résultats"]
    R --> API["API Django + Spark<br/>hébergement conteneur séparé"]
    UI["React + Vite<br/>hébergé sur Vercel"] --> API
    API --> UI
```

Le meilleur score sauvegardé est TF-IDF + Naive Bayes : **97,19 % accuracy** et **97,09 % F1 macro** sur le jeu de test. La page **Performances** de l’application présente les huit expériences et leurs matrices de confusion. Voir [notebook/README.md](./notebook/README.md) pour les résultats et les détails des données.

## Déploiement gratuit sur Vercel

Le projet Vercel sert le frontend React/Vite et trois fonctions Python (`/api/health`, `/api/models`, `/api/predict`) sur le même domaine. L’API serverless utilise des artefacts portables exportés depuis les modèles entraînés; elle n’installe ni Spark ni Java. Le backend Django/Spark et son Dockerfile restent disponibles pour un déploiement local ou sur un hôte compatible.

1. Vérifiez que `vercel_backend/artifacts/` contient les modèles exportés. Depuis la racine, réexportez-les si nécessaire après avoir entraîné les modèles :

   ```bash
   python3 -m pip install -r notebook/requirements-vercel-export.txt
   python3 notebook/export_vercel_artifacts.py
   ```

2. Le projet Vercel doit utiliser la racine du dépôt (`./`). Depuis cette racine, déployez avec :

   ```bash
   vercel
   vercel --prod
   ```

   `vercel` crée un déploiement Preview; `vercel --prod` publie sur le domaine de production. Aucun `VITE_API_BASE_URL`, CORS ni hébergement backend séparé n’est nécessaire.
3. Vérifiez le service puis testez une prédiction depuis le site :

   ```bash
   curl -fsS https://mega-data.vercel.app/api/health
   curl -fsS https://mega-data.vercel.app/api/models
   ```

Le fichier racine [`vercel.json`](./vercel.json) compile l’interface, inclut les artefacts des fonctions Python et conserve le fallback SPA pour `/performance`. Les quotas gratuits Vercel sont soumis aux limites du plan Hobby; ils ne constituent pas une garantie de trafic illimité.

Documentation officielle : [Vite sur Vercel](https://vercel.com/docs/frameworks/frontend/vite) · [Vercel CLI deploy](https://vercel.com/docs/cli/deploy).

## Développement local

Terminal 1 :

```bash
cd app/backend
python3 -m pip install --user -r requirements.txt
python3 manage.py runserver 127.0.0.1:8000
```

Terminal 2 :

```bash
cd app/frontend
npm install
npm run dev
```

Ouvrir http://127.0.0.1:5173. En développement, Vite transmet `/api` à Django localement (qui doit avoir ses artefacts Spark et Java 17 configurés).

## Notebook

Java 17 et les dépendances décrites dans `notebook/requirements.txt` sont nécessaires pour exécuter l’analyse et l’entraînement :

```bash
cd notebook
python3 -m pip install --user -r requirements.txt
python3 -m jupyter lab
```

Le notebook sauvegarde ses modèles et ses mesures sous `notebook/results/`. Les modèles LDA sont documentés et évalués dans le notebook, mais non proposés par l’API, car le CountVectorizer LDA ajusté n’a pas été sauvegardé.

**Auteur : Yahya Bouchak · Groupe 29**
