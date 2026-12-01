# Application BBC News Classifier

**Auteur : Yahya Bouchak**

Cette application permet de tester les modèles TF-IDF déjà entraînés sur le jeu BBC. Elle est composée d’une interface React/Vite et d’une API Django. Elle charge les modèles de `../notebook/results` et ne les réentraîne pas.

## Architecture et prédiction

```mermaid
flowchart LR
    U["Navigateur<br/>React + Vite"] -->|"POST /api/predict/<br/>model_id, title, content"| A["API Django"]
    A --> P["Prétraitement du texte<br/>HTML, nettoyage, stopwords, lemmatisation"]
    P --> V["Pipeline Spark sauvegardé<br/>tokenizer, TF-IDF"]
    V --> S{"Sélection de variables"}
    S -->|Aucune| M["Classificateur sauvegardé"]
    S -->|Variance Threshold| M
    S -->|Chi-square| M
    M --> L["Index des catégories<br/>et scores du modèle"]
    L -->|"JSON : catégorie + scores"| U
    R["notebook/results"] --> A
```

1. React envoie l’identifiant du modèle, le titre et le contenu à Django.
2. Django valide la requête et prépare le texte : suppression des balises HTML et URL, normalisation, mots vides anglais et lemmatisation NLTK.
3. Le pipeline Spark TF-IDF sauvegardé transforme le texte en vecteur avec le même vocabulaire que pendant l’entraînement.
4. Le backend applique, si nécessaire, le sélecteur correspondant et exécute le classificateur sauvegardé.
5. L’indexeur de labels reconvertit la classe prédite en catégorie. L’API retourne la catégorie, les scores par classe et le nombre de termes traités.

La préparation et les transformations doivent rester cohérentes avec celles du notebook. Ne remplacez pas le pipeline entraîné par un nouveau vectoriseur ajusté sur un seul article : les indices des caractéristiques ne correspondraient plus au modèle.

## Modèles disponibles

L’application expose les six expériences TF-IDF dont les modèles et sélecteurs sont présents sur disque :

| Représentation | Sélection de caractéristiques | Classificateur |
|---|---|---|
| TF-IDF | Aucune | Naive Bayes, KNN |
| TF-IDF | Variance Threshold | Naive Bayes, KNN |
| TF-IDF | Chi-square | Naive Bayes, KNN |

Les métriques de test montrées par l’interface proviennent de `notebook/results/final_results.csv`. Le modèle TF-IDF + Naive Bayes est le meilleur modèle enregistré : F1 macro **97,09 %**. Les scores affichés pour un nouvel article sont des scores du modèle et ne sont **pas calibrés** comme des probabilités de certitude.

Les expériences LDA restent consultables dans le notebook et ses résultats, mais ne sont pas sélectionnables ici : le CountVectorizer LDA ajusté n’a pas été sauvegardé. Recréer un vectoriseur indépendant donnerait des caractéristiques incompatibles avec les modèles LDA enregistrés.

## Installation et lancement

Prérequis : Python compatible avec les dépendances, Java 17, Node.js et npm.

Depuis la racine du projet, lancez le backend dans le premier terminal :

```bash
cd app/backend
python3 -m pip install --user -r requirements.txt
python3 manage.py check
python3 manage.py runserver 127.0.0.1:8000
```

Lancez l’interface dans un deuxième terminal :

```bash
cd app/frontend
npm install
npm run dev
```

Ouvrez http://127.0.0.1:5173 et gardez les deux terminaux ouverts. La première prédiction peut être plus lente, car elle initialise Spark localement.

## API locale

| Méthode | Route | Fonction |
|---|---|---|
| GET | `/api/health/` | Vérifie que l’API répond et que les artefacts sont présents. |
| GET | `/api/models/` | Liste les modèles disponibles et leurs métriques de test. |
| POST | `/api/predict/` | Prédit une catégorie pour un titre et un article. |

Exemple de requête :

```json
{
  "model_id": "tfidf_nb",
  "title": "Researchers develop a new water monitoring system",
  "content": "A university research team developed a digital system that helps communities monitor water quality."
}
```

Les identifiants disponibles sont `tfidf_nb`, `tfidf_variance_nb`, `tfidf_chi2_nb`, `tfidf_knn`, `tfidf_variance_knn` et `tfidf_chi2_knn`. Le contenu doit être en anglais pour correspondre aux données d’entraînement.

## Ressources NLTK

Si l’API signale des ressources NLTK manquantes, installez-les avec l’interpréteur Python utilisé pour Django :

```bash
python3 - <<'PY'
import nltk
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("averaged_perceptron_tagger_eng")
PY
```
