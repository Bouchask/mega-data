# Livrables — projet BBC News, sujet 29

Auteur : Yahya Bouchak, Master SIIA (Systèmes d'information et intelligence artificielle).
Encadrants : Pr. Youness Khourdifi et Pr. Noutaila Benzala.

## Fichiers

- `BBC_News_Groupe29_MLlib_LSH.ipynb` : notebook Jupyter Python complet.
- `rapport.tex` + `references.bib` : rapport LaTeX; cible de 8 à 10 pages hors annexes éventuelles.
- `rapport.pdf` : rapport compilé.
- `presentation.tex` : source Beamer pour un oral d'environ 10 minutes; les notes orateur et le minutage sont masqués dans le PDF.
- `presentation.pdf` : diaporama compilé.
- `figures/` : figures issues de l'exécution notebook.

## Compilation locale

Avec Tectonic :

```bash
tectonic -X compile rapport.tex --outdir .
tectonic -X compile presentation.tex --outdir .
```

Les sources `.tex`, le `.bib` et les images peuvent aussi être importés dans Overleaf. Dans Overleaf, sélectionner `rapport.tex` comme document principal du rapport et `presentation.tex` pour le diaporama.

Les mesures du rapport proviennent des fichiers `results/final_results.csv` et `results/knn_k_selection_cv.csv` du projet. Le KNN est un classifieur construit à partir de Spark MLlib LSH et du vote majoritaire; LSH est approximatif. Les limites de la validation croisée NB et du corpus sont explicitées dans le rapport.
