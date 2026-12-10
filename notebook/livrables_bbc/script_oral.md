# Script oral — classification BBC News

**Yahya BOUCHAK · Master SIIA · 15 minutes · 20 diapositives**

| Diapo | Durée | Sujet |
|---:|:---:|---|
| 1 | 0:25 | Ouverture |
| 2 | 0:35 | Question et plan |
| 3 | 0:45 | Besoin et objectifs |
| 4 | 0:50 | Corpus et classes |
| 5 | 0:40 | EDA |
| 6 | 0:40 | Ingestion et qualité |
| 7 | 0:50 | Architecture de bout en bout |
| 8 | 0:50 | Prétraitement NLP |
| 9 | 0:45 | Architecture Spark exécutée |
| 10 | 0:50 | TF-IDF |
| 11 | 0:40 | LDA |
| 12 | 0:45 | Sélection de variables |
| 13 | 0:45 | KNN |
| 14 | 0:55 | LSH |
| 15 | 0:40 | Naive Bayes |
| 16 | 0:55 | Protocole expérimental |
| 17 | 1:15 | Tableau complet |
| 18 | 0:45 | Comparaison des scores |
| 19 | 0:35 | Matrices de confusion |
| 20 | 0:35 | Conclusion |
| **Total** | **15:00** | |

## Texte de présentation

### 1 — Ouverture · 0:25
Bonjour. Je suis Yahya Bouchak, étudiant en Master SIIA. Je présente un projet de classification d’articles BBC News à l’aide de méthodes de traitement automatique du langage et d’Apache Spark. Le résultat attendu est une rubrique parmi cinq catégories éditoriales.

### 2 — Question et plan · 0:35
La question est simple : quelle représentation et quel classifieur prédisent le mieux la rubrique d’un article jamais vu ? Je vais partir du corpus, suivre le traitement et les modèles, puis présenter les résultats et leurs limites. Le fil est celui d’une chaîne de données complète, de l’ingestion jusqu’à l’évaluation.

### 3 — Besoin et objectifs · 0:45
Une rédaction peut utiliser une classification automatique pour suggérer une rubrique, faciliter le tri de dépêches ou organiser ses archives. L’entrée du modèle est le titre et le contenu, la cible est l’une des rubriques business, entertainment, politics, sport ou tech. Le projet compare plusieurs représentations et classifieurs; il ne vérifie pas la véracité des informations.

### 4 — Corpus et classes · 0:50
Le jeu BBC contient au départ 2 225 articles datant de 2004–2005. Le notebook retire 98 doublons en comparant le triplet titre, contenu et catégorie. Il reste 2 127 articles pour l’analyse. Le graphique montre les effectifs des cinq rubriques après déduplication. Plus tard, le split conserve leurs proportions dans les ensembles train et test.

### 5 — EDA · 0:40
Les graphiques proviennent des résultats du notebook. Les longueurs d’articles varient fortement; les méthodes de représentation doivent donc traiter des textes de tailles différentes. Les mots les plus fréquents décrivent le vocabulaire du corpus, mais une fréquence brute ne dit pas si un terme distingue une rubrique. C’est notamment le rôle de la pondération TF-IDF.

### 6 — Ingestion et qualité · 0:40
Le fichier porte l’extension CSV mais le séparateur est une tabulation. Pandas le lit puis transfère les données dans un DataFrame Spark. Le notebook contrôle le schéma, compte les valeurs manquantes et les doublons. Il retire les 98 répétitions du triplet titre–contenu–catégorie. Le nom de fichier sert de métadonnée, pas de caractéristique prédictive.

### 7 — Architecture logique · 0:50
La chaîne part du TSV, passe par l’ingestion et les contrôles Spark SQL, puis prépare le texte. TF-IDF ou LDA transforme chaque document en caractéristiques; les modèles produisent ensuite une catégorie. Enfin, les prédictions sont comparées aux étiquettes du jeu test. Les transformations apprenantes — vocabulaire, IDF, sélecteurs et modèles — viennent du train et sont réutilisées pour le test.

### 8 — Prétraitement NLP · 0:50
Le code combine le titre et le contenu, décode les entités HTML, retire les balises et URL, normalise en minuscules et garde les caractères alphabétiques. Il filtre les tokens de moins de deux lettres et les stopwords anglais. NLTK étiquette ensuite les tokens grammaticalement et WordNet les lemmatise selon leur catégorie. Le traitement des 2 127 textes dédupliqués est fait côté Pandas pour éviter un problème de sérialisation dans un UDF; les modèles sont entraînés ensuite avec Spark.

### 9 — Architecture Spark exécutée · 0:45
Le projet emploie Spark DataFrames et Spark SQL pour les agrégations, jointures et fenêtres; Spark MLlib fournit les étapes de transformation et plusieurs modèles. Python et NLTK réalisent le prétraitement, et certaines métriques utilisent scikit-learn. La configuration réelle est Spark 4.0.5 avec Java 17 en mode local[2], avec 4 Go configurés pour le pilote. C’est une exécution locale, pas un benchmark sur cluster.

### 10 — TF-IDF · 0:50
Le pipeline comprend RegexTokenizer, StopWordsRemover, CountVectorizer puis IDF. CountVectorizer limite le vocabulaire à 10 000 termes, avec une fréquence documentaire minimale de deux. TF augmente si le terme apparaît dans l’article; IDF réduit le poids des termes présents dans beaucoup d’articles. Le résultat est un vecteur creux qui conserve les signaux lexicaux précis. Vocabulaire et IDF sont ajustés sur train.

### 11 — LDA · 0:40
LDA apprend des thèmes à partir des comptes de mots. La configuration observée utilise jusqu’à 5 000 termes, cinq thèmes, 30 itérations et la graine 42. Chaque article est représenté par cinq proportions de thèmes. Les mots dominants montrent des thèmes plausibles, mais aucune correspondance entre thèmes et rubriques n’est imposée. C’est une représentation compacte, qui peut toutefois perdre des termes discriminants.

### 12 — Sélection de variables · 0:45
Variance Threshold utilise le seuil zéro et ne consulte pas les étiquettes. Dans les dimensions sauvegardées, il conserve les 10 000 caractéristiques initiales. Chi-square tient compte des classes et conserve 3 000 termes. Les mesures montrent que Chi-square aide KNN, mais diminue légèrement le F1 de Naive Bayes. La sélection peut donc aider un modèle et pénaliser un autre.

### 13 — KNN · 0:45
KNN cherche les articles les plus proches selon la distance euclidienne, garde les K voisins et attribue la classe majoritaire. Dans ce projet, KNN n’est pas une classe toute faite de MLlib : la logique de recherche et de vote est assemblée avec LSH et Spark SQL. Les égalités de vote sont départagées selon la distance puis l’indice de classe.

### 14 — LSH · 0:55
BucketedRandomProjectionLSH produit des hachages à partir de projections aléatoires. La jointure Spark récupère les documents qui partagent un bucket avec l’article requête. Le code recalcule ensuite exactement les distances pour ces candidats et vote sur les K plus proches. La recherche teste K égal à 3, 5, 7 ou 9 et deux couples longueur de bucket/nombre de tables. LSH est approximatif : un voisin réel peut être absent des candidats. Sans candidat, le code retombe sur la classe majoritaire du train.

### 15 — Naive Bayes · 0:40
Naive Bayes multinomial estime la probabilité de chaque classe à partir des caractéristiques textuelles et choisit la classe la plus probable. L’hypothèse d’indépendance des termes est simplificatrice, mais le modèle est rapide et adapté aux signaux lexicaux. Dans les sorties, TF-IDF avec Naive Bayes obtient les meilleurs résultats.

### 16 — Protocole expérimental · 0:55
Le split stratifié sépare 1 700 articles d’entraînement et 427 de test, avec la graine 42. KNN-LSH est réglé avec trois plis stratifiés; les transformations et sélecteurs y sont réajustés par pli. Naive Bayes utilise cinq plis pour régler le lissage, mais certaines caractéristiques sont apprises sur le train complet avant cette CV interne. C’est une limite à déclarer. Le test externe reste réservé à la mesure finale.

### 17 — Tableau des huit résultats · 1:15
Le tableau présente les huit expériences et cinq mesures. Le meilleur résultat est TF-IDF + Naive Bayes : 97,19 % d’accuracy et 0,9709 de F1 macro. Variance Threshold ne change pas ses scores. Le meilleur KNN est TF-IDF + Chi-square + KNN, avec 0,7148 de F1 macro. Les temps viennent d’une exécution locale et ne constituent pas une comparaison contrôlée de performances matérielles.

### 18 — Lecture des scores · 0:45
Le graphique classe les expériences selon leur F1 macro. TF-IDF + Naive Bayes domine. Chi-square améliore KNN de 0,7011 à 0,7148, tandis que le F1 NB baisse de 0,9709 à 0,9662. LDA est moins performante ici, car les proportions thématiques semblent moins discriminantes pour cette tâche supervisée que les termes précis.

### 19 — Matrices de confusion · 0:35
Les lignes sont les catégories réelles et les colonnes les prédictions. Naive Bayes classe correctement 415 articles sur 427. Pour KNN-LSH avec Chi-square, on voit de nombreuses prédictions vers business, même lorsque la vraie rubrique est différente. Les matrices complètent les métriques globales en montrant la nature des erreurs.

### 20 — Conclusion · 0:35
En conclusion, TF-IDF + Naive Bayes est le meilleur des huit modèles comparés sur ce jeu de test. La portée reste limitée à un corpus BBC anglais ancien et à une seule partition de test. Les suites naturelles sont une validation répétée ou temporelle, des n-grammes et une mesure du rappel de voisins LSH face à une recherche exacte. Merci, je réponds à vos questions.

## Questions probables du jury

**Pourquoi Spark si le corpus ne contient que 2 225 articles ?**  
Le projet met en œuvre une chaîne basée sur Spark SQL et MLlib, dont les opérations sont distribuables. L’expérience mesurée ici tourne toutefois en local[2]; elle ne démontre pas un gain de performance sur cluster. Le corpus sert à valider la méthode et les sorties, pas à prouver un passage à l’échelle.

**Le modèle détecte-t-il les fausses nouvelles ?**  
Non. Il prédit l’une des cinq rubriques éditoriales. Il ne mesure ni la véracité ni la fiabilité d’un article.

**Pourquoi le F1 macro ?**  
Il calcule un F1 par classe et leur donne le même poids dans la moyenne. Il complète l’accuracy et rend visibles des performances différentes selon les catégories.

**Est-ce un KNN exact ?**  
Le vote et les distances exactes sont calculés parmi les candidats trouvés. La génération des candidats par LSH est approximative; des voisins réels peuvent être manqués.

**Pourquoi Chi-square améliore KNN mais pas Naive Bayes ?**  
La réduction peut enlever du bruit pour la distance KNN, tandis que Naive Bayes bénéficie ici de certains termes supprimés. C’est l’effet observé sur ces données et ces configurations.

**Quelle est la principale limite de validation ?**  
Les caractéristiques et sélecteurs Naive Bayes sont calculés sur le train complet avant la CV interne du lissage. Le test externe demeure indépendant, mais le réglage NB est moins strict que KNN.

**Le modèle peut-il être déployé sur les nouvelles actuelles ?**  
Le score ne suffit pas à l’affirmer. Il faut évaluer des articles récents, suivre les performances par classe et mesurer la dérive avant tout usage opérationnel. Le modèle doit rester une aide au tri avec contrôle humain.
