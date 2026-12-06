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

## Déploiement sur Vercel

Le projet utilise deux services définis dans [`vercel.json`](./vercel.json) : React/Vite depuis `app/frontend` et le backend Django/Spark depuis `app/backend`. Le service backend tourne dans le conteneur du Dockerfile, avec Java 17 et les artefacts sous `app/backend/notebook/results`. Les deux services partagent le domaine; `/api/*` va vers Django et les autres chemins vont vers le frontend.

Configurez le projet Vercel avec le framework **Services**, puis les variables de production suivantes : `DJANGO_DEBUG=false`, `DJANGO_SECRET_KEY` (secret aléatoire), `DJANGO_ALLOWED_HOSTS=.vercel.app` et `CORS_ALLOWED_ORIGINS=https://mega-data-pi.vercel.app`. Depuis la racine du dépôt :

```bash
vercel --prod
```

L’API utilise Java et démarre Spark lors de la première prédiction; le démarrage à froid prend plus de ressources qu’une fonction Python légère. Les quotas Vercel dépendent du plan et ne garantissent pas un trafic illimité.

Documentation : [Vercel Services](https://vercel.com/docs/services) · [Vercel CLI deploy](https://vercel.com/docs/cli/deploy).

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
