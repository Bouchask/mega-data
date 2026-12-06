# Notebook de classification BBC — Groupe 29

**Auteur : Yahya Bouchak**

Le notebook [`BBC_News_Groupe29.ipynb`](./BBC_News_Groupe29.ipynb) analyse les articles BBC, prépare les textes, entraîne et compare des modèles multiclasses. Les modèles et résultats sont ensuite consommés par l’application décrite dans [`../app/README.md`](../app/README.md).

## Architecture du projet et flux des données

```mermaid
flowchart TD
    D["dataset/bbc-news-data.csv<br/>TSV fourni"] --> I["Lecture et vérification<br/>catégorie, titre, contenu"]
    I --> E["EDA<br/>classes, doublons, valeurs manquantes,<br/>longueurs et termes fréquents"]
    E --> C["Prétraitement<br/>nettoyage, stopwords, lemmatisation"]
    C --> SP["Séparation stratifiée<br/>80 % entraînement / 20 % test"]
    SP --> F["Représentations<br/>TF-IDF et LDA"]
    F --> X["Sélection de variables<br/>Variance Threshold et Chi-square"]
    X --> M["Comparaison<br/>Naive Bayes et KNN"]
    M --> Q["Évaluation<br/>accuracy, précision/rappel/F1 macro,<br/>matrices de confusion"]
    M --> R["results/<br/>modèles Spark et joblib"]
    Q --> R
    R --> A["Export portable<br/>Vercel Functions"]
    A --> V["vercel_backend/artifacts<br/>6 modèles TF-IDF"]
    R --> D["app/backend<br/>Django + Spark local"]
```

## Données

Le fichier `dataset/bbc-news-data.csv` porte une extension CSV mais son séparateur est une tabulation; le notebook le lit avec `sep="\t"`.

| Élément | Détail |
|---|---|
| Articles bruts | 2 225 |
| Colonnes | `category`, `filename`, `title`, `content` |
| Catégories | `business`, `entertainment`, `politics`, `sport`, `tech` |
| Articles après prétraitement | 2 127 |
| Entraînement | 1 700 articles |
| Test final | 427 articles |

Le prétraitement utilise la catégorie comme cible, combine titre et contenu, normalise le texte et retire les documents vides. Les longueurs et répartitions exploratoires sont visibles dans le notebook et ses graphiques sous `results/`.

La séparation est stratifiée par catégorie, avec une graine fixe et environ 80 % des articles pour l’entraînement. Les transformations apprises (dont le vocabulaire TF-IDF) sont ajustées sur les données d’entraînement, sans utiliser le jeu de test pour entraîner les modèles.

## Modèles et résultats sur le jeu de test

Les valeurs ci-dessous proviennent de `results/final_results.csv`. Les métriques sont exprimées en pourcentage; le **F1 macro** accorde le même poids à chacune des cinq catégories.

| Expérience | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|
| TF-IDF + Naive Bayes | 97,19 % | 97,02 % | 97,20 % | **97,09 %** |
| TF-IDF + Variance Threshold + Naive Bayes | 97,19 % | 97,02 % | 97,20 % | **97,09 %** |
| TF-IDF + Chi-square + Naive Bayes | 96,72 % | 96,49 % | 96,85 % | 96,62 % |
| TF-IDF + Chi-square + KNN | 69,56 % | 82,52 % | 66,58 % | 68,91 % |
| TF-IDF + KNN | 67,92 % | 81,33 % | 63,99 % | 64,80 % |
| TF-IDF + Variance Threshold + KNN | 67,92 % | 81,33 % | 63,99 % | 64,80 % |
| LDA + KNN | 59,95 % | 58,41 % | 58,22 % | 58,16 % |
| LDA + Naive Bayes | 56,67 % | 64,49 % | 53,60 % | 51,43 % |

### Matrice de confusion — TF-IDF + Naive Bayes

Fichier source : `results/cm_tf-idf__naive_bayes.csv`. Les lignes sont les catégories réelles et les colonnes les catégories prédites. L’ordre est identique sur les deux axes.

| Réel ↓ / Prédit → | Business | Entertainment | Politics | Sport | Tech |
|---|---:|---:|---:|---:|---:|
| Business | **100** | 1 | 0 | 0 | 0 |
| Entertainment | 0 | **97** | 1 | 0 | 3 |
| Politics | 0 | 2 | **77** | 1 | 1 |
| Sport | 0 | 0 | 1 | **72** | 1 |
| Tech | 0 | 0 | 1 | 0 | **69** |

La diagonale représente les prédictions correctes : **415 articles sur 427**. Les valeurs hors diagonale sont les confusions. La matrice fournit un détail par classe que l’accuracy seule ne montre pas.

Les métriques mesurent les performances sur le jeu de test retenu dans cette expérience. Elles ne garantissent pas le résultat pour tout nouvel article. De même, les scores individuels affichés par l’application sont des sorties estimatives des modèles, pas des probabilités calibrées.

## Artefacts utilisés par l’application

`results/` contient les modèles Spark, les objets scikit-learn/joblib, les résultats CSV, les matrices de confusion et les graphiques. Le backend charge notamment le pipeline TF-IDF, le modèle d’indexation des catégories, le sélecteur Chi-square, le sélecteur de variance et les six classificateurs TF-IDF.

Les résultats LDA sont inclus dans le rapport, mais les modèles LDA ne sont pas proposés par l’application : le CountVectorizer LDA ajusté n’a pas été sauvegardé. Un nouveau vectoriseur ne produirait pas les mêmes indices de caractéristiques que ceux attendus par ces modèles.

### Export des modèles pour Vercel

Les fonctions Python Vercel n’embarquent pas Java/Spark. Le script `export_vercel_artifacts.py` lit les artefacts Spark sauvegardés et produit des données d’inférence portables dans `../vercel_backend/artifacts/` : vocabulaire et poids TF-IDF, index des classes, sélecteur Chi-square, paramètres Naive Bayes, catalogue et fichiers joblib KNN. Les ressources NLTK nécessaires sont également incluses à cet emplacement. Ces artefacts représentent les transformations apprises; l’export ne réentraîne pas les modèles.

Depuis la racine du dépôt, exécutez l’export lorsque les artefacts Spark source ont été créés ou mis à jour :

```bash
python3 -m pip install -r notebook/requirements-vercel-export.txt
python3 notebook/export_vercel_artifacts.py
```

Le déploiement Vercel nécessite que `vercel_backend/artifacts/` et `vercel_backend/nltk_data/` soient présents et inclus dans le projet déployé. Les fonctions sont dans `api/`; `requirements.txt` à la racine déclare leurs dépendances légères.

La page `/performance` de l’application présente les huit expériences et leurs matrices de confusion à partir des résultats enregistrés. Une anomalie est signalée pour les matrices LDA : leurs totaux par classe diffèrent de ceux des autres expériences et doivent être revérifiés avant une interprétation par catégorie.

## Exécuter le notebook

Prérequis : Python compatible avec `requirements.txt` et Java 17 pour PySpark. Depuis la racine du projet :

```bash
cd notebook
python3 -m pip install --user -r requirements.txt
python3 -m ipykernel install --user --name bbc-news-g29 --display-name "Python (BBC G29)"
python3 -m jupyter lab
```

Ouvrez `BBC_News_Groupe29.ipynb` et exécutez les cellules dans l’ordre. Les modèles, matrices et graphiques sont enregistrés dans `results/`.

Sur macOS avec Homebrew, si Spark ne trouve pas Java :

```bash
brew install openjdk@17
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"
```
