# BBC News Classifier — Groupe 29

**Auteur : Yahya Bouchak**

## Objectif

Ce projet entraîne et compare des modèles de classification de textes sur les archives BBC, puis expose plusieurs modèles entraînés dans une application web. L’utilisateur saisit un titre et le contenu d’un article en anglais; l’application prédit une catégorie parmi `business`, `entertainment`, `politics`, `sport` et `tech`.

Le projet comprend :

- [`notebook/`](./notebook/) : données, analyse, entraînement, mesures de performance et artefacts sauvegardés.
- [`app/`](./app/) : interface React et API Django qui chargent les modèles sauvegardés.

## Données et flux du projet

Le fichier `notebook/dataset/bbc-news-data.csv` est un TSV contenant 2 225 articles bruts et les colonnes `category`, `filename`, `title` et `content`. Après prétraitement et retrait des documents vides, l’analyse utilise 2 127 articles : 1 700 pour l’entraînement et 427 pour le test.

```mermaid
flowchart LR
    D["BBC News TSV<br/>2 225 articles"] --> N["Notebook<br/>nettoyage, EDA, séparation stratifiée"]
    N --> T["Entraînement et comparaison<br/>TF-IDF, sélection, LDA"]
    T --> R["notebook/results<br/>modèles + métriques"]
    R --> B["API Django<br/>prétraitement + inférence"]
    U["Interface React<br/>titre et article"] --> B
    B --> U
```

Le meilleur résultat sauvegardé est TF-IDF + Naive Bayes : **97,19 % d’accuracy** et **97,09 % de F1 macro** sur le jeu de test. Les autres métriques et la matrice de confusion sont détaillées dans [notebook/README.md](./notebook/README.md).

## Lancer l’application

Depuis la racine du projet, ouvrez deux terminaux.

Terminal 1 — backend :

```bash
cd app/backend
python3 -m pip install --user -r requirements.txt
python3 manage.py runserver 127.0.0.1:8000
```

Terminal 2 — frontend :

```bash
cd app/frontend
npm install
npm run dev
```

Ouvrez http://127.0.0.1:5173. Le backend charge les artefacts existants dans `notebook/results`; il ne réentraîne pas les modèles.

## Ouvrir le notebook

Depuis la racine du projet :

```bash
cd notebook
python3 -m pip install --user -r requirements.txt
python3 -m ipykernel install --user --name bbc-news-g29 --display-name "Python (BBC G29)"
python3 -m jupyter lab
```

Ouvrez `BBC_News_Groupe29.ipynb` et exécutez les cellules dans l’ordre. Le notebook requiert Java 17 pour PySpark; les prérequis et instructions détaillées figurent dans [notebook/README.md](./notebook/README.md).

## Structure

```text
.
├── app/
│   ├── backend/       # API Django et chargement des modèles
│   └── frontend/      # Interface React + Vite
├── notebook/
│   ├── dataset/       # BBC News TSV
│   ├── results/       # modèles entraînés, métriques, matrices et graphiques
│   └── BBC_News_Groupe29.ipynb
├── .gitignore
└── README.md
```

Les classificateurs LDA sont évalués dans le notebook, mais ne sont pas proposés par l’application : leur vectoriseur ajusté n’a pas été sauvegardé avec les artefacts existants.
