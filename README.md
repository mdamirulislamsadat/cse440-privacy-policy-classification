# Privacy-policy classification (CSE440 NLP project)

Classifying segments of website privacy policies into eight privacy-practice categories, using the [OPP-115 corpus](https://usableprivacy.org/data) (115 annotated privacy policies). Course project for CSE440 (Natural Language Processing), BRAC University.

**Task:** given a clause from a privacy policy, predict its category: First Party Collection/Use, Third Party Sharing/Collection, User Choice/Control, Data Security, User Access/Edit/Deletion, International and Specific Audiences, Policy Change or Data Retention.

## What's in the notebook

- Exploratory data analysis, including the strong class imbalance (about 24x between the largest and smallest class)
- Two split schemes: a random split, and a **policy-disjoint** split where no policy appears in both train and test, which avoids leakage between clauses of the same document
- Classical baselines (Random Forest, Logistic Regression, Naive Bayes) with hyperparameter comparison, plus neural and transformer-based models
- Per-class evaluation with confusion matrices

<p align="center">
  <img src="docs/class-imbalance.png" alt="Class distribution across the eight categories" width="780">
</p>

| Hyperparameter sensitivity (macro-F1) | Random Forest confusion matrix (policy-disjoint) |
|---|---|
| ![Hyperparameter sensitivity](docs/hyperparameter-sensitivity.png) | ![Confusion matrix](docs/confusion-matrix-random-forest.png) |

## Files

| Path | What it is |
|---|---|
| `copy_of_project_440.ipynb`, `Group_Project_Notebook.ipynb` | The project notebooks |
| `Lab1` – `Lab4` notebooks | Course labs: NLTK and ML basics, neural networks for NLP, embeddings and sequence models, transformers and LLMs |
| `data_preprocessing.py` | Builds the clause-level dataset from the raw OPP-115 annotations |
| `OPP-115/` | The corpus (annotations, sanitized policies, documentation) |
| `OPP-115_Folder_Explanations.md` | A guide to the corpus layout |

## Stack

Python, scikit-learn, TensorFlow, PyTorch, Hugging Face Transformers, NLTK, Gensim, pandas, Matplotlib and Seaborn.

## Data

OPP-115 was created by Wilson et al. (2016), "The Creation and Analysis of a Website Privacy Policy Corpus", ACL. Please cite them if you reuse the data.
