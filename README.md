# NLP Preprocessing Lab

Ce projet implémente un pipeline simple de **prétraitement de texte en NLP** à l’aide de **Python** et **NLTK**.

## Objectif
Transformer un texte brut en une représentation exploitable en appliquant :
- segmentation en phrases
- tokenisation en mots
- suppression des stop words
- suppression de la ponctuation
- normalisation en minuscules (avec exceptions)
- réduction morphologique (stemming et lemmatisation)

## Arborescence
`nlp-preprocessing-lab1/
├─ nlp_preprocess.py
├─ data/
│ ├─ corpus_en.txt
│ ├─ tokens_stem.txt
│ └─ tokens_lemma.txt
└─ Lab-NLP.ipynb (optionnel)`

## Prérequis
- Python ≥ 3.10
- Bibliothèques :
  - nltk

Installation :
```bash
pip install nltk
Lors du premier lancement, les ressources NLTK suivantes sont téléchargées automatiquement :

punkt

stopwords

wordnet

Utilisation

Depuis le dossier du projet :

python nlp_preprocess.py
Le script :

Charge le corpus (data/corpus_en.txt)

Applique le pipeline NLP

Affiche les vocabulaires (stemming vs lemmatisation)

Génère les fichiers :

data/tokens_stem.txt

data/tokens_lemma.txt

Résultats

tokens_lemma.txt : tokens finaux lemmatisés (résultat principal)

tokens_stem.txt : tokens issus du stemming (comparaison)

Remarques

Les mots NLP et DATA sont conservés en majuscules

La lemmatisation produit un vocabulaire plus propre que le stemming

Le pipeline est volontairement simple et modulaire

Auteur

Soukaina Imaghri
