# CSE440 Project — Full Code & Theory Walkthrough (Viva Preparation Guide)

**Project:** Privacy Practice Category Classification from Privacy Policy Clauses Using NLP
**Notebook:** `copy_of_project_440.ipynb`
**Group:** Nafiz Ahmed Nafi, Priom Halder, MD. Amirul Islam Sadat, Samiha Tasnim Orthi
**Purpose of this document:** A cell-by-cell / block-by-block explanation of every part of the notebook — what the code does, *why* it does it that way, the underlying theory (tied to what was actually taught in Lab 1–4), the real numbers the notebook produced, and a bank of anticipated viva questions with model answers. This is written so that **any group member can answer any question about any part of the project**, whether it's "what does this line do," "why did you choose this hyperparameter," or "explain the theory behind BERT's attention mechanism."

> **How this document is organized:** Section 1 gives the project map. Section 2 is a theory refresher of everything the course taught that this project uses. Section 3 walks through the notebook itself, block by block, in the order the cells actually appear, quoting the real code and the real printed output. Section 4 covers the Bangladesh external-validation add-on. Section 5 is the master results table. Section 6 is a large Q&A bank organized by topic — this is what to skim the night before the viva.

---

## 1. Project Map

### 1.1 The task, in one sentence
Given a short **span of text** extracted from a privacy policy (e.g. *"we retain your data for 30 days"*), predict which **one of 8 privacy-practice categories** it belongs to — this is **single-label, 8-class text classification**.

### 1.2 The 8 categories (verbatim, case-sensitive)
1. First Party Collection/Use
2. Third Party Sharing/Collection
3. User Choice/Control
4. Data Security
5. User Access, Edit and Deletion
6. International and Specific Audiences
7. Policy Change
8. Data Retention

### 1.3 The dataset, in numbers (as measured live inside the notebook, not the ideation-doc estimate)
| Quantity | Value |
|---|---|
| Rows (annotation-derived instances) | 17,343 |
| Distinct privacy policies | 115 |
| Distinct underlying clauses | 3,204 |
| Distinct spans (the `text` column) | 12,019 |
| Categories | 8 |
| Missing values | 0 in any column |
| Fully duplicated rows | 0 |
| Repeated (span, category) pairs | 4,959 |
| Clauses carrying >1 category | 1,119 / 3,204 = **34.93%** |
| Maximum categories on one clause | 8 |
| Dataset's own `split` column: train | 13,432 rows / 92 policies |
| Dataset's own `split` column: test | 3,911 rows / 23 policies |
| Policy overlap between that train/test | 0 |
| Clauses identical in both train & test policies | 41 (233 test rows, 6.0% of test) |

> **Note on numbers vs. the ideation doc:** The `Project_Novelty_Ideas.pdf` (an earlier brainstorm) quoted slightly different counts (17,064 rows / 3,165 clauses / different class percentages). The notebook's own EDA cells (Section 3.3 below) **independently re-measured** the actual working CSV and got 17,343 rows / 3,204 clauses. **Always quote the notebook's own numbers in the viva** — they're what was actually computed, not the earlier estimate. This discrepancy is itself worth mentioning if asked: it shows the group didn't blindly trust the ideation doc and instead verified the dataset firsthand.

### 1.4 Class distribution (severe imbalance — the central EDA finding)
| Category | Count | % | Ratio to smallest |
|---|---|---|---|
| First Party Collection/Use | 8,146 | 46.97% | 24.3× |
| Third Party Sharing/Collection | 4,815 | 27.76% | 14.4× |
| User Choice/Control | 1,675 | 9.66% | 5.0× |
| Data Security | 699 | 4.03% | 2.1× |
| User Access, Edit and Deletion | 688 | 3.97% | 2.1× |
| International and Specific Audiences | 529 | 3.05% | 1.6× |
| Policy Change | 456 | 2.63% | 1.4× |
| Data Retention | 335 | 1.93% | 1.0× (smallest) |

Top two classes = 74.7% of all rows. Imbalance ratio (largest/smallest) = **24.3×**. This is *the* number to have ready — it's why macro-F1, not accuracy, is the headline metric everywhere in the notebook.

### 1.5 What novelty direction did the project actually implement?
Looking at the *executed* notebook (not just the plan), the project actually implements, end‑to‑end:
1. **Leakage-aware evaluation** — the core novelty. Two parallel split schemes (`random` row-level vs. `policy` policy-disjoint) are built, trained, and evaluated identically, and the *inflation* each model gets from leakage is explicitly quantified.
2. **Multi-variant preprocessing comparison** (5 `TextCleaner` variants) as a documented, justified preprocessing choice — satisfies the course's "compare preprocessing strategies" requirement.
3. **Minority-class-aware training** — `class_weight="balanced"` is one of the three tuned configurations for Random Forest, Logistic Regression, every RNN-family model, and BERT, so imbalance mitigation is tested (not just claimed) across the whole model zoo.
4. **Full required model zoo**: 3 classical ML (RF, LR, NB) + 6 RNN-family architectures (SimpleRNN, BiSimpleRNN, GRU, BiGRU, LSTM, BiLSTM) + BERT Base = **10 models**, each with 3 hyperparameter configs, tuned on validation macro-F1, evaluated on test — **60 total tuning runs** logged in a table.
5. **Bangladesh external validation (Tier 1)** — the trained policy-disjoint BERT checkpoint is applied to real scraped privacy policies from 35 Bangladeshi companies (26 usable after cleaning) as a genuinely out-of-distribution, leakage-free transfer test, with a confidence-based domain-shift comparison against the OPP-115 category distribution.

What is **not** in the executed notebook (present only in the planning docs, so don't over-claim these in the viva): a separate span-vs-clause-vs-combined context experiment, a full multi-label clause-level model, an explainability/evidence-alignment experiment, and annotation-confidence-weighted training. If asked "did you do X," and X is one of these, the honest answer is "we scoped that as a possible extension but the implemented pipeline focuses on leakage-aware evaluation, minority-class handling, the full required model comparison, and the Bangladesh transfer test."

---

## 2. Theory Refresher (mapped to what Lab 1–4 actually taught)

This section is deliberately written as *the* thing to re-read before the viva, since panel questions often start with "explain the theory behind X" before asking about the code.

### 2.1 Text preprocessing — Lab 1 (NLTK)

- **Tokenization**: splitting a string into a sequence of discrete units (usually words/subwords). NLTK's `word_tokenize` uses a rule-based tokenizer (Punkt) that handles punctuation, contractions, etc. The project uses `nltk.tokenize.word_tokenize` inside `TextCleaner`.
- **Stopword removal**: dropping high-frequency, low-information words (*the, is, and, of*...) using `nltk.corpus.stopwords`. **Trade-off the project explicitly reasons about**: stopwords include negation-bearing function words. Removing them can strip meaning like "do **not** share" → "share", which is dangerous for a task where "share" vs. "don't share" changes the category interpretation. This is *exactly* why the project's default preprocessing choice (`base` variant, see §3.5) does **not** remove stopwords.
- **Stemming vs. Lemmatization**: stemming (e.g., Porter) crudely chops suffixes ("retaining" → "retain") without regard to real words; lemmatization (`WordNetLemmatizer`, used here) maps a word to its dictionary root using vocabulary + POS context, giving a real word back. The project uses **lemmatization**, not stemming, because it's less destructive to meaning — important when legal/privacy language nuance matters.
- **POS tagging**: assigning part-of-speech tags (noun, verb, etc.) to each token — taught in Lab 1 but not directly used in the final pipeline (no POS features were engineered into the model).
- **n-grams**: a contiguous sequence of *n* tokens. The project's TF-IDF vectorizer uses `ngram_range=(1,2)` — i.e., unigrams *and* bigrams — captured directly from Lab 1's n-gram material.
- **Bag-of-Words (BoW)**: represents a document as an unordered multiset of word counts — the conceptual ancestor of TF-IDF. BoW ignores order/structure entirely; TF-IDF is BoW with a re-weighting on top (see §2.2).

### 2.2 Text representation

**TF-IDF (Term Frequency–Inverse Document Frequency)** — Lab 2.
- TF(t,d) = how often term *t* occurs in document *d* (normalized).
- IDF(t) = log(N / document frequency of t) — down-weights terms that appear in *many* documents (they carry less discriminative signal), up-weights rare, distinctive terms.
- TF-IDF(t,d) = TF(t,d) × IDF(t).
- The project's vectorizer (`TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=5, max_df=0.8, sublinear_tf=True, strip_accents="unicode")`):
  - `max_features=5000` caps vocabulary size to the 5000 highest-scoring terms — controls dimensionality/overfitting.
  - `min_df=5` drops terms appearing in fewer than 5 documents (removes noise/typos).
  - `max_df=0.8` drops terms appearing in more than 80% of documents (removes near-universal, uninformative terms — a second, corpus-specific stopword filter).
  - `sublinear_tf=True` replaces raw term frequency with `1 + log(tf)` — dampens the effect of a term appearing many times in one document (diminishing returns), a standard TF-IDF refinement.
  - Fit **only on the training split**, then `.transform()` on val/test — this is critical: fitting on the whole dataset would leak test-set vocabulary statistics into training, a subtle form of data leakage the notebook is careful to avoid (see cell-level details in §3.6).

**Word2Vec** — Lab 3.
- A neural embedding method that learns dense vectors such that words with similar contexts get similar vectors ("distributional hypothesis": *a word is characterized by the company it keeps*).
- Two training architectures:
  - **Skip-gram** (`sg=1`, used in the notebook): given a target word, predict its surrounding context words. Better for rare words / smaller corpora.
  - **CBOW** (`sg=0`): given the context, predict the target word. Faster, better for frequent words.
- Parameters used (`vector_size=100, window=5, min_count=2, sg=1, epochs=5`): 100-dimensional embeddings, a context window of 5 tokens each side, ignore words seen fewer than twice, 5 passes over the corpus, skip-gram training.
- **Document vectors** are built by *averaging* the Word2Vec vectors of all in-vocabulary tokens in that document (`document_vectors()` function) — a simple but standard way to turn word-level embeddings into a fixed-length document representation for feeding into classical ML models.
- **Cosine similarity**: measures the cosine of the angle between two vectors, `cos θ = (A·B)/(‖A‖‖B‖)`. Range −1 to 1; 1 = identical direction, 0 = orthogonal/unrelated, −1 = opposite. Used conceptually to reason about embedding quality (e.g., "retain" vs "delete" should have *low/negative* similarity; "retain" vs "keep" should be *high*).
- **GloVe** was covered in Lab 3 (global co-occurrence matrix factorization, as opposed to Word2Vec's local-context prediction) as the second qualifying "at least 2 of {TF-IDF, Word2Vec, GloVe}" representation, but the actual model-training pipeline in this notebook's final run uses **TF-IDF** (for classical ML) and a **custom trainable embedding layer** initialized from a learned vocabulary (for the RNN family) rather than pre-trained GloVe vectors — this satisfies the "at least two representations" course requirement via TF-IDF + Word2Vec (with the learned embedding layer as a third, task-specific representation for the neural models).

### 2.3 Classical Machine Learning models — Lab 1

- **Random Forest**: an ensemble of decision trees, each trained on a bootstrap sample of the data with a random subset of features considered at each split ("bagging" + feature randomness). Predictions are aggregated by majority vote. Reduces variance and overfitting compared to a single tree. Key hyperparameters tuned: `n_estimators` (number of trees), `max_depth` (tree depth cap — controls overfitting), `min_samples_split`, and `class_weight="balanced"` (re-weights the loss/impurity criterion inversely proportional to class frequency, so rare classes count more per-example).
- **Logistic Regression**: a linear model that applies the sigmoid/softmax function to a weighted sum of input features to produce class probabilities, trained by minimizing cross-entropy (log) loss, typically with L2 regularization. Key hyperparameters: `C` (inverse regularization strength — smaller C = stronger regularization), `solver="lbfgs"` (a quasi-Newton optimizer suited to smooth, differentiable, multinomial logistic loss), `max_iter` (convergence budget), and `class_weight="balanced"`.
- **(Multinomial) Naive Bayes**: applies Bayes' theorem with a strong ("naive") conditional-independence assumption between features given the class: `P(class|features) ∝ P(class) × Π P(feature_i|class)`. Multinomial NB models feature counts (e.g., TF-IDF or term-count vectors) under a multinomial distribution per class — a natural fit for bag-of-words style text features. Key hyperparameter: `alpha` (Laplace/additive smoothing — prevents zero probabilities for unseen word/class combinations; smaller alpha = less smoothing, closer to raw MLE estimates).

### 2.4 Neural sequence models — Lab 2 & 3

- **Why neural nets for sequences**: TF-IDF/BoW discard word order. Sequence models (RNN family) process tokens **in order**, maintaining a hidden state that is updated at every timestep, so they can in principle capture word order and long-range dependencies like negation ("do **not** share").
- **SimpleRNN**: at each timestep *t*, `h_t = tanh(W_x x_t + W_h h_{t-1} + b)`. The hidden state is fed forward, carrying a compressed summary of everything seen so far. **Weakness**: vanishing/exploding gradients over long sequences — the repeated multiplication by `W_h` during backpropagation-through-time causes gradients to shrink (or blow up) exponentially, so SimpleRNN struggles to learn long-range dependencies. This is *directly visible* in the notebook's results: plain (unidirectional) `SimpleRNN` was the **worst performing model in both split schemes** (macro-F1 0.172 random / 0.131 policy) — a textbook illustration of the vanishing-gradient weakness taught in lab.
- **LSTM (Long Short-Term Memory)**: adds a separate **cell state** `C_t` plus three gates — forget gate, input gate, output gate — each a sigmoid-activated linear layer that controls how much old information to discard, how much new information to write, and how much of the cell state to expose as the hidden state. This gating mechanism lets gradients flow through the cell state largely unimpeded (an "additive" rather than purely multiplicative path), substantially mitigating vanishing gradients.
- **GRU (Gated Recurrent Unit)**: a simplified LSTM with only two gates (reset gate, update gate) and no separate cell state — fewer parameters, often trains faster, comparable performance to LSTM on many tasks.
- **Bidirectional wrapper**: runs two RNNs (of whichever cell type) over the sequence — one left-to-right, one right-to-left — and concatenates their final hidden states before the classification head. This lets the model use *both* preceding and following context to interpret a token, which is exactly the kind of information a plain unidirectional RNN cannot see. **This is why every bidirectional variant massively outperforms its unidirectional counterpart in the results** (e.g., Bidirectional SimpleRNN macro-F1 0.489 vs SimpleRNN 0.131 on the policy scheme) — a second, very visible illustration of a taught concept.
- **Embedding layer**: `nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)` — a learned lookup table mapping each token ID to a dense trainable vector, initialized randomly and updated during training (not pre-trained GloVe/Word2Vec vectors in the final NN pipeline — see §2.2 note). `padding_idx=PAD` tells the embedding layer to keep the padding token's vector fixed at (implicitly) not contributing gradient in the same way, though in practice PyTorch still allows it to be learned unless explicitly frozen — the key practical point is that padded positions carry a reserved index (0) distinguishable from real vocabulary.
- **Dropout**: randomly zeroes a fraction of activations during training (`nn.Dropout(dropout)`) as a regularizer to prevent overfitting by preventing co-adaptation of neurons.
- **Cross-entropy loss with class weights**: `nn.CrossEntropyLoss(weight=weights)` where `weights[i] = total_count / (num_classes × class_count[i])` — the *inverse-frequency* class-weighting scheme. This scales up the loss contribution of minority-class examples so the optimizer is pushed harder to get them right, directly counteracting the 24.3× imbalance.
- **Early stopping**: training halts once validation macro-F1 stops improving for `PATIENCE` consecutive epochs, and the **best** weights (by validation macro-F1, not just the last epoch) are restored (`model.load_state_dict(best_state)`). This prevents overfitting to the training set past the point of genuine generalization.

### 2.5 Transformers & BERT — Lab 4

- **Transformer architecture (2017, "Attention Is All You Need")**: replaced recurrence with **self-attention**, letting every token attend to every other token in the sequence in parallel (no sequential bottleneck like an RNN), which both parallelizes training and captures long-range dependencies more directly.
- **Encoder-only vs decoder-only**:
  | | Encoder-only (BERT) | Decoder-only (GPT) |
  |---|---|---|
  | Goal | Understand an input sequence | Generate a new output sequence |
  | Context direction | Bidirectional | Unidirectional (left-to-right) |
  | Training task | Masked Language Modelling | Next-token prediction |
  | Best at | Classification, NER, search (NLU) | Chat, generation, summarization (NLG) |

  Since this project's task is **classification** (NLU), an encoder-only model (BERT) is the architecturally appropriate choice — this is a direct, defensible answer if asked "why BERT and not GPT."
- **How BERT was pre-trained** (general knowledge, not redone in this project — the project *fine-tunes* an already-pretrained checkpoint):
  - **Masked Language Modelling (MLM)**: randomly mask ~15% of input tokens; train the model to predict the masked token using context from **both directions** simultaneously — this is precisely what makes BERT bidirectional (a unidirectional model cannot do this task, since predicting a masked middle word requires seeing tokens on both sides).
  - **Next Sentence Prediction (NSP)**: given two segments, classify whether the second genuinely follows the first (`IsNext`/`NotNext`) — teaches sentence-pair relationships.
  - Because of MLM, BERT produces **contextual embeddings**: the same word gets a different vector depending on surrounding context (e.g., "bank" in "river bank" vs. "bank account"), unlike Word2Vec's one-fixed-vector-per-word.
- **WordPiece tokenization**: BERT doesn't tokenize into whole words; it uses a subword vocabulary (WordPiece) that breaks rare/unseen words into known sub-units (e.g., "retaining" → "retain" + "##ing"), so it never truly hits an out-of-vocabulary word — a key practical advantage over the closed vocabulary used for the RNN family in this project.
- **Fine-tuning**: attach a small classification head (a linear layer) on top of BERT's `[CLS]` token representation (or pooled output) and continue training on the labelled downstream task with a small learning rate, for a small number of epochs — much cheaper than pre-training from scratch, since the model already "understands" language and only needs to adapt to the specific task.
- **Freezing layers** (`BERT_FROZEN_LAYERS = 10`): the notebook freezes the embeddings **and the first 10 of BERT-base's 12 encoder layers**, leaving only the last 2 encoder layers (plus the classification head) trainable. Rationale: lower Transformer layers tend to encode general, transferable linguistic features (syntax, basic semantics), while upper layers encode more task-specific representations. Freezing most of the network (a) drastically reduces the number of trainable parameters (faster training, less GPU memory — important on Colab-class hardware), (b) reduces overfitting risk on a comparatively small fine-tuning set, and (c) preserves the general-purpose language understanding baked in during pre-training rather than catastrophically forgetting it.
- **BERT-base architecture numbers** (useful if asked to state specs from memory): 12 encoder layers, 12 attention heads, hidden size 768, ~110M parameters, trained with MLM + NSP.
- **Model comparison table (from Lab 4, useful for "why not DistilBERT/RoBERTa" questions)**:

  | | BERT-base | DistilBERT | RoBERTa | ALBERT |
  |---|---|---|---|---|
  | Layers | 12 | 6 | 12 | 12 |
  | Params | 110M | 66M | 125M | 12M (shared) |
  | Training task | MLM+NSP | Distillation (mimics BERT) | MLM only | MLM + Sentence Order Prediction |
  | Trade-off | Baseline | Loses accuracy for speed | Needs more data/compute | Memory-efficient via parameter sharing |

  The project used **BERT-base-uncased** specifically because it is the model the course rubric *requires* ("BERT Base" is one of the mandatory 7 NN models) — future work (Idea 11 in the ideation doc) considers comparing against DistilBERT/DeBERTa and LLMs, but that was **not** run in this notebook.

### 2.6 Evaluation metrics — why macro-F1, not accuracy, is the headline number

- **Accuracy** = (correct predictions) / (total predictions). Misleading under class imbalance: a model that always predicts "First Party Collection/Use" (46.97% of data) gets ~47% accuracy for free while being useless on the other 7 classes.
- **Precision** (per class) = TP / (TP + FP) — "of everything I labelled X, how much was actually X."
- **Recall** (per class) = TP / (TP + FN) — "of everything that was actually X, how much did I catch."
- **F1** = harmonic mean of precision and recall = `2PR/(P+R)` — balances both; harsher than the arithmetic mean when precision and recall diverge.
- **Macro-F1** = unweighted average of per-class F1 scores. Every class — including the 335-row Data Retention class — counts **equally**, regardless of how many examples it has. This is the correct primary metric for an imbalanced multi-class problem, which is why the notebook uses it as the tuning criterion (`f1_score(..., average="macro")`) for early stopping, hyperparameter selection, *and* final reporting.
- **Weighted-F1** = per-class F1 averaged, weighted by class support — closer to accuracy in spirit (dominated by frequent classes), reported as a secondary/comparison metric.
- **Confusion matrix**: an 8×8 grid of true label (rows) vs. predicted label (columns) counts — diagnoses *which* classes get confused with which (e.g., is "Third Party Sharing" being confused with "First Party Collection" because both mention "information"?).
- **Classification report** (`sklearn.metrics.classification_report`): prints precision/recall/F1/support per class plus the macro/weighted averages in one table — used after every model evaluation in the notebook.

### 2.7 Data leakage & the "leakage-aware evaluation" novelty

- **The problem**: many privacy policies reuse near-identical boilerplate language (e.g., standard COPPA children's-privacy clauses, standard "we may share with law enforcement" clauses) across *unrelated* companies. If a **row-level random split** is used, it is entirely possible — indeed likely — that a near-duplicate of a test-set clause also appears in the training set (just attached to a different company's policy). The model can then partly "memorize" that exact wording rather than learning the general privacy-practice signal, which **inflates** the reported test performance relative to how the model would perform on a genuinely novel policy.
- **Policy-disjoint split**: instead of splitting *rows*, split whole *policies* — every row from a given policy goes entirely into train, or entirely into test, never both. This is a stronger, more realistic test of generalization to *unseen websites*.
- **Why policy-disjoint isn't a complete fix**: even with zero policy overlap, if Company A and Company B both copy-pasted the same boilerplate clause from a template, that exact clause text can *still* appear in both a training-set policy and a test-set policy. The notebook explicitly measures this residual leakage (41 shared clauses / 233 test rows / 6.0% of the policy-scheme test set) and treats it as *real-world boilerplate reuse*, not a defect in the split — i.e., it's evidence of a genuine, hard-to-avoid property of the domain, not a bug to "fix" by further filtering (filtering it out was considered — the "strict boilerplate-disjoint split," Idea 1 tier 3 — but the executed notebook stops at the policy-disjoint level, which is already a substantial improvement over the naive random split, and documents the residual rather than removing it).
- **The core experiment**: the notebook builds **both** a `random` (row-level, stratified) split and the dataset's own `policy` (policy-disjoint) split, trains and tunes **every model identically on both**, and then computes, per model, `macro-F1(random) − macro-F1(policy)` = the **leakage inflation**. This turns "leakage exists" from an assertion into a measured, quantified finding — this *is* the project's central contribution.

---

## 3. Notebook Walkthrough (block by block, in execution order)

> Cell numbers below refer to the executed cell index in `copy_of_project_440.ipynb` (0-indexed, counting both markdown and code cells) for quick cross-reference back to the file.

### 3.1 Task framing (Cells 0–8)

Cells 0–4 are markdown scaffolding stating the task definition, real-world motivation, and dataset description headers (these map directly onto the course's required report sections: Problem Definition, Dataset Description).

**Cell 5 — library imports and global config.**
```python
!pip install gensim
import json, os, re, string, warnings
from collections import Counter
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_recall_fscore_support)
warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
```
- `gensim` is pip-installed on the fly because Colab doesn't ship it by default (`gensim.models.Word2Vec` is the Word2Vec implementation used later).
- `RANDOM_STATE = 42` is a **single global seed** used everywhere a stochastic operation happens (train/test splitting, model initialization, PyTorch's `torch.manual_seed`) — this is what makes the whole pipeline **reproducible**: re-running the notebook should give the same splits, same initial weights, same results (modulo GPU non-determinism, which is a known, disclosable caveat — see Q&A §6).
- `warnings.filterwarnings("ignore")` is a presentation choice to keep notebook output clean of sklearn/transformers deprecation chatter, not a substantive modeling decision.

**Cell 6 — NLP/DL library imports + NLTK resource downloads.**
```python
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
for resource, path in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                        ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
```
- The `try/find/except/download` pattern avoids re-downloading NLTK's `punkt` tokenizer models, stopword lists, and WordNet lemmatizer data every time the cell reruns — it checks local cache first. This is good defensive notebook engineering (idempotent setup cell), worth mentioning if asked "why the try/except here."
- `AutoTokenizer` / `AutoModelForSequenceClassification` are HuggingFace's generic loaders — given a model name string (`"bert-base-uncased"`), they auto-resolve to the correct tokenizer/model class, which is why the same code would also work if the model name were swapped for, say, `distilbert-base-uncased`.

**Cell 8 — prints the task summary and category list** (pure documentation/output cell, no logic) — this is a good cell to have memorized verbatim since it's the notebook's own "elevator pitch": single-label 8-class classification, input = the annotated `text` span, `clause_text` carried as context but *not* used as sole input (this decision is justified in §3.4 below), primary metric = macro-F1.

### 3.2 Dataset loading (Cells 9–12)

**Cell 10.**
```python
df = pd.read_csv(privacy_policy_dataset)   # "privacy_policy_dataset.csv"
```
Straightforward `pandas` CSV load, followed by printing shape and column dtypes — a sanity check that the file loaded correctly before any processing begins.

**Cell 12** previews the first 20 rows (key columns only, span text truncated to 70 chars for display) and prints one full example record (`sample_id`, `policy_id`, `segment_id`, `category`, `split`, `text`, `clause_text`) — this is the first place a viva panelist could ask "show me/describe one row of your data," so know the column names cold: `sample_id, policy_id, segment_id, category, split, text, clause_text` (plus, used later, `annotation_count`, `annotator_count`, `annotator_ids`, `selected_span_count`, `policy_url`, `source_file`).

### 3.3 Exploratory Data Analysis (Cells 13–26)

**Cell 14 — basic corpus statistics.**
```python
n_rows = len(df)
n_policies = df["policy_id"].nunique()
n_clauses = df["clause_text"].nunique()
n_spans = df["text"].nunique()
n_categories = df["category"].nunique()
```
This is the cell that **independently verifies** the row/policy/clause counts quoted in §1.3 above — `.nunique()` counts distinct values in each column, giving the actual measured 17,343 / 115 / 3,204 / 12,019 / 8. This is the moment the "terminology" distinction from the planning docs (row = annotation-derived instance vs. clause = one of 3,204 unique underlying passages) becomes a *measured fact* rather than an assertion.

**Cell 16 — missing values & duplicates.**
```python
missing = df.isnull().sum()
exact_dupes = df.duplicated().sum()
span_label_dupes = df.duplicated(subset=["text", "category"]).sum()
```
- `df.duplicated()` with no arguments flags rows that are **identical across every column** — zero such rows found, meaning every row has at least one distinguishing field (even if the span text repeats, the `sample_id`/`segment_id`/`policy_id` won't).
- `df.duplicated(subset=["text","category"])` flags rows where the **(span, label) pair** repeats — 4,959 such rows. This is expected and *not* a data-quality problem: the same boilerplate span (e.g., "You may opt out at any time.") legitimately appears, correctly labelled the same way, across many different policies. It's evidence of exactly the boilerplate-reuse phenomenon central to the leakage discussion in §2.7 and §3.6.

**Cell 18 — class distribution table** — this is the source of the imbalance table in §1.4. `value_counts()` on the `category` column, then percentage and ratio-to-smallest columns computed by hand.

**Cell 19 — class distribution plots**: a horizontal bar chart (absolute counts) and a pie chart (share), both colour-coded with a `viridis` palette, titled with the imbalance ratio baked into the title string dynamically (`f"...{imbalance_ratio:.1f}x..."`). This is the notebook's key EDA visualization for the "present relevant visualizations" and "identify class imbalance" course requirements.

**Cell 21 — span/clause length statistics.**
```python
df["span_chars"] = df["text"].fillna("").str.len()
df["span_words"] = df["text"].fillna("").str.split().str.len()
df["clause_chars"] = df["clause_text"].fillna("").str.len()
df["clause_words"] = df["clause_text"].fillna("").str.split().str.len()
```
Computes four new length columns via vectorized pandas string ops, then `.describe()` for summary stats (mean/std/quartiles). Confirms clauses are substantially longer than the spans they contain (mean clause length is several times the mean span length) — this quantifies the "span is a fragment, clause is the surrounding sentence(s)" relationship that motivates the context-vs-span design decision in §3.4.

**Cell 22 — length distribution plots**: two histograms (span-word-count, clause-word-count, both clipped at an upper bound for readability, with a median line) plus a horizontal box plot of span length **broken out by category** — useful for spotting whether certain categories (e.g., Policy Change, often short "we may update this policy" boilerplate) systematically have shorter/longer spans than others.

**Cell 24 — clauses spanning multiple categories.**
```python
clause_categories = df.groupby("clause_text")["category"].nunique()
multi_clauses = (clause_categories > 1).sum()
```
Groups by the underlying clause text and counts how many *distinct* categories each clause was annotated with across its constituent rows. 1,119 of 3,204 clauses (34.93%) carry more than one category; the maximum is a single clause carrying **all 8** categories. The cell also prints a concrete example clause with 3 different category-labelled sub-spans, which is worth having ready verbatim as a talking point: *this is the empirical evidence that justifies treating this as single-label span classification with clause context, rather than single-label whole-clause classification* — a whole clause cannot honestly get one label when different parts of it describe different practices.

**Cell 26 — most distinctive vocabulary per category.**
```python
STOP = set(stopwords.words("english"))
EXTRA_STOP = {"may","us","we","you","your","our","information","the","and","or"}
def top_terms(texts, k=12):
    counter = Counter()
    for t in texts:
        for w in re.findall(r"[a-z]{3,}", str(t).lower()):
            if w not in STOP and w not in EXTRA_STOP:
                counter[w] += 1
    return counter.most_common(k)
```
A lightweight, dependency-free word-frequency analysis (regex `[a-z]{3,}` extracts lowercase alphabetic tokens of length ≥3, sidestepping full tokenization for speed) with both NLTK's standard stopword list **and** a custom domain-specific extra-stopword set (generic privacy-policy filler words like "information," "our," "may," which are frequent in *every* category and therefore uninformative for distinguishing between them — an example of task-specific stopword augmentation beyond the generic list). The printed output per category (e.g., "Data Security" → security, secure, access, is; "User Choice/Control" → opt, out, "opt out") is a nice sanity check that the categories are indeed lexically distinguishable, informally previewing what a TF-IDF-based classifier is about to exploit.

### 3.4 Train/test split integrity & leakage check (Cells 27–28)

**Cell 28** is the **first concrete leakage-aware evaluation step**: it takes the dataset's *own* pre-assigned `split` column (train/test) and checks two things:
```python
train_pool = df[df["split"] == "train"]
test_pool = df[df["split"] == "test"]
shared_clauses = set(train_pool["clause_text"]) & set(test_pool["clause_text"])
leaked_rows = test_pool["clause_text"].isin(shared_clauses).sum()
```
1. **Policy overlap**: `set(train_pool['policy_id']) & set(test_pool['policy_id'])` — confirmed **empty** (0 overlap), verifying this really is a policy-disjoint split as claimed by the dataset source, not just an assertion.
2. **Clause-text overlap**: intersecting the *set* of clause texts appearing in train vs. test — 41 clauses appear in both (despite zero policy overlap, because different policies can share boilerplate wording), affecting 233 test rows (6.0% of the 3,911-row test set).

This cell's printed conclusion — *"This residual is real-world boilerplate reuse across unrelated policies, not a defect in the split. It is documented rather than removed."* — is a direct methodological stance worth quoting if asked why the leakage wasn't simply filtered out.

### 3.5 Preprocessing: the `TextCleaner` class (Cells 29–36)

**Cell 30** defines a `TextCleaner` class with **five documented, comparable preprocessing variants** — this directly satisfies the course requirement to "compare different preprocessing strategies."

```python
class TextCleaner:
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        self.variants = {"base": ..., "no_stopwords": ..., "lemmatized": ...,
                          "aggressive": ..., "minimal": ...}
```
- `_remove_html(text)`: regex-strips HTML tags (`<[^>]+>`) and HTML entities (`&[a-zA-Z0-9#]+;`) — privacy policies are often scraped from web pages and can retain markup noise.
- `_remove_urls_emails(text)`: regex-replaces URLs with the literal token `[URL]` and emails with `[EMAIL]` — this is a **normalization**, not deletion: it keeps a signal that *a URL/email was present* (which can matter — e.g., policies listing a contact email for data-deletion requests) while removing the specific, non-generalizable string itself, preventing the model from overfitting to a particular company's domain name or contact address.
- `_normalize_whitespace(text)`: collapses runs of whitespace to a single space and strips leading/trailing space.
- `_tokenize(text)`: wraps `nltk.word_tokenize`.
- **The five variants, composed from the primitives above:**
  1. `base` = HTML removal + URL/email normalization + lowercase + whitespace normalization. **No** stopword removal, **no** lemmatization. This is the variant ultimately chosen for the classical ML pipeline (see rationale below).
  2. `no_stopwords` = `base` + tokenize + drop stopwords.
  3. `lemmatized` = `base` + tokenize + lemmatize every token (stopwords kept).
  4. `aggressive` = `base` + tokenize + drop stopwords + lemmatize (both operations combined).
  5. `minimal` = only HTML removal + lowercase + whitespace normalization (no URL/email masking even) — the lightest-touch variant, used later specifically for the **BERT** pipeline (see cell 50 rationale below).
- `process(text, variant)` dispatches to the right internal method by name, with input validation (`raise ValueError` for an unknown variant name, and a guard returning `""` for non-string/empty input) — defensive coding worth pointing out if asked about robustness.
- `process_batch` / `process_dataframe` are convenience wrappers for applying `process` across a list or a DataFrame column.

**Cell 32** (a commented-out demo cell) shows what all 5 variants do to one illustrative sentence containing HTML tags, a URL, and an email — useful for a viva demo if asked "show me an example of your preprocessing," even though it's not executed by default.

**Cell 34 — quantitative comparison of the 5 variants** on a random 3,000-span sample (`random_state=RANDOM_STATE` for reproducibility): for each variant, computes resulting vocabulary size, mean/median word count, and mean character count, printed as a comparison table.

| Variant | Vocabulary | Mean words | Median words | Mean chars | Vocab vs minimal |
|---|---|---|---|---|---|
| base | 5,351 | 22.2 | 15 | 139.2 | −0.8% |
| no_stopwords | 3,387 | 15.3 | 10 | 104.4 | −37.2% |
| lemmatized | 3,122 | 25.0 | 17 | 139.3 | −42.1% |
| aggressive | 3,005 | 15.3 | 10 | 101.8 | −44.3% |
| minimal | 5,392 | 22.2 | 15 | 139.7 | 0.0% (baseline) |

**The documented decision** (printed directly in the notebook's own output): *`base` is used for the classical models: it removes markup noise and identity information without discarding the function words that mark negation.* This is the single most important preprocessing justification to have ready — it's a direct, reasoned trade-off (vocabulary size / noise reduction vs. preserving negation cues that are semantically load-bearing for this specific task), not an arbitrary default.

**Cell 36** applies the chosen `base` variant to the **entire** dataset (`PREPROCESS_VARIANT = "base"`), storing the result in a new `text_clean` column, and confirms zero spans become empty after cleaning (a basic pipeline sanity check — if cleaning ever produced an empty string, that row would silently contribute nothing to a TF-IDF/embedding representation).

### 3.6 Building the two split schemes: `random` vs `policy` (Cells 37–39)

**Cell 38** is the heart of the leakage-aware-evaluation contribution. Two builder functions:

```python
def build_random_scheme(df, test_size=0.15, val_size=0.15, seed=RANDOM_STATE):
    """Row-level stratified split. Policies appear on all sides."""
    train, temp = train_test_split(df, test_size=test_size+val_size,
                                    stratify=df["category"], random_state=seed)
    val, test = train_test_split(temp, test_size=test_size/(test_size+val_size),
                                  stratify=temp["category"], random_state=seed)
    return {"train": train.copy(), "val": val.copy(), "test": test.copy()}
```
- Two nested `train_test_split` calls: first carve off `train` (70%) vs. a `temp` pool (30%), then split `temp` 50/50 into `val`/`test` (each 15% of the total) — the standard two-step recipe for a 3-way split using a function that natively only does 2-way splits.
- `stratify=df["category"]` ensures each of the three resulting splits has (approximately) the **same class distribution** as the full dataset — otherwise, given the 24.3× imbalance, a naive random split could easily leave the test set with zero Data Retention examples by chance.
- This scheme operates purely at the **row level** — a given `policy_id` can (and, given random assignment, very likely will) have some of its rows in train and others in test simultaneously. This is exactly the "conventional"/naive split the leakage narrative argues against.

```python
def build_policy_scheme(df, val_fraction=0.1667, seed=RANDOM_STATE):
    """Policy-disjoint split built from the dataset's own `split` column."""
    train_pool = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    dominant = train_pool.groupby("policy_id")["category"].agg(lambda s: s.value_counts().idxmax())
    stratify = dominant.values if (dominant.value_counts() < 2).sum() == 0 else None
    train_pol, val_pol = train_test_split(dominant.index.tolist(), test_size=val_fraction,
                                           stratify=stratify, random_state=seed)
    return {"train": train_pool[train_pool["policy_id"].isin(train_pol)].copy(),
            "val": train_pool[train_pool["policy_id"].isin(val_pol)].copy(),
            "test": test.copy()}
```
- **Test set is taken as-is** from the dataset's pre-verified 23-policy, policy-disjoint `split=="test"` slice — the group does not re-derive this, correctly treating it as ground truth.
- **Validation is carved out of the training *policies*, not training *rows***: for each training policy, its "dominant" (most frequent) category is computed (`groupby(...).agg(lambda s: s.value_counts().idxmax())`), and then `train_test_split` splits the **list of policy IDs** (not rows) stratified by each policy's dominant category, so that (a) validation policies are assigned wholesale (no policy split between train and val either — full policy-disjointness is preserved on *all three* sides), and (b) the split still roughly balances category representation using the best available per-policy proxy for "how it is is is is dominant labeled."
- `stratify = dominant.values if (dominant.value_counts() < 2).sum()==0 else None` is a defensive guard: `train_test_split`'s `stratify` argument requires every stratum (here, every distinct dominant-category value across policies) to have **at least 2** occurrences, or it raises an error; this line falls back to unstratified splitting if that condition would be violated (small-policy-count categories could otherwise crash the split).

**`describe_scheme(name, parts)`** computes, per scheme, the same two leakage diagnostics as cell 28 (policy overlap, shared-clause-text leakage) and prints them — producing the head-to-head comparison:

| | `random` scheme | `policy` scheme |
|---|---|---|
| Train / Val / Test rows | 12,140 / 2,601 / 2,602 | 11,344 / 2,088 / 3,911 |
| Train / Val / Test policies | 115 / 114 / 113 | 76 / 16 / 23 |
| Policy overlap (train ∩ test) | **113** | **0** |
| Test rows sharing clause text with train | 2,478 (**95.23%**) | 233 (**5.96%**) |

**This is the single most important table in the entire project.** The random split shares essentially the *entire* policy set across train and test (113 of ~115 policies leak across the boundary) and 95.23% of its test rows have clause-text duplicates in training — meaning almost the whole "test" set for that scheme is contaminated by near-verbatim memorization opportunities. The policy scheme reduces that to 5.96% (pure boilerplate residue, no policy overlap at all). *Any time the memory note about "~95% vs ~6% accuracy" comes up, the correct, precise framing is: these are the percentages of **test rows sharing clause text with training**, i.e., the leakage-exposure rate of each split scheme — not model accuracy figures. The actual downstream model accuracy/macro-F1 numbers (§3.13) show smaller — but still consistent and important — differences, because not every leaked row is necessarily misclassified without the leak, nor is every non-leaked row automatically hard.*

**Cell 39** visualizes this: a bar chart of leakage percentage by scheme (with the 95.23% vs 5.96% numbers annotated directly on the bars) and a grouped bar chart comparing each scheme's test-set class composition against the 8 categories (confirming both schemes still reasonably approximate the true class distribution in their test sets, so the leakage comparison isn't confounded by a class-distribution mismatch between schemes).

### 3.7 Text Representation (Cells 40–51)

**Cell 42 — TF-IDF construction, `build_tfidf()`.**
```python
def build_tfidf(parts, text_column="text_clean", max_features=5000):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1,2), min_df=5,
                           max_df=0.8, sublinear_tf=True, strip_accents="unicode", lowercase=True)
    x_train = vec.fit_transform(parts["train"][text_column].fillna(""))
    x_val = vec.transform(parts["val"][text_column].fillna(""))
    x_test = vec.transform(parts["test"][text_column].fillna(""))
    return vec, x_train, x_val, x_test
```
**Critical detail**: `.fit_transform()` is called **only on `train`**; `val` and `test` only ever get `.transform()` (using the vocabulary and IDF weights already learned from training). This is the textbook-correct way to avoid **representation leakage** — if the vectorizer were fit on the combined dataset, the model would implicitly "see" vocabulary statistics (which words exist, how rare they are) from the val/test sets before those sets are supposedly held out, silently inflating apparent performance. This discipline is applied consistently everywhere in the notebook (TF-IDF, the RNN vocabulary, and the BERT tokenizer are all fit/built from **training data only**, once per split scheme).

Before calling `build_tfidf`, the cell re-applies `TextCleaner` (the `base` variant) separately **within each split of each scheme** (`parts[key]["text_clean"] = cleaner.process_batch(...)`) — this is slightly redundant with cell 36's whole-dataframe cleaning but ensures each scheme's train/val/test dataframes (which are filtered copies) carry their own `text_clean` column consistently.

Resulting matrix for the `policy` scheme: train (11344, 5000), val (2088, 5000), test (3911, 5000), **sparsity 99.43%** (i.e., on average each document activates only ~0.57% of the 5000-dimensional vocabulary — expected and normal for sparse bag-of-words-style representations of short text spans). Of the 5,000 retained features, 3,448 are bigrams and 1,552 are unigrams — bigrams dominate because `min_df=5`/`max_df=0.8` combined with the `max_features` cap tends to favor more specific (often two-word) discriminative phrases like "opt out," "personal information," "third party" once the very generic single words are filtered by the max_df ceiling.

**Cell 44 — highest mean TF-IDF weight per category.** For each category, masks the training TF-IDF matrix to that category's rows, computes the column-wise mean weight, and prints the top 9 highest-weighted terms — this is essentially a data-driven repeat of the earlier raw-frequency analysis (cell 26), but now showing what the vectorizer itself considers most distinctive **after** IDF re-weighting (e.g., "opt out" surfaces strongly for User Choice/Control, "retain" for Data Retention, "children"/"california"/"13" for International and Specific Audiences — the latter a direct fingerprint of COPPA/CCPA-style age-13 and California-specific clauses).

**Cell 46 — Word2Vec setup functions** (`train_word2vec`, `document_vectors`, `build_embedding_features`) as documented in §2.2. Note this Word2Vec code is **defined** but its downstream document-vector features are not the input the classical ML models actually get tuned/evaluated on in the model-development section that follows (which uses TF-IDF) — Word2Vec here demonstrates the second required text-representation technique (course requirement: "at least two of TF-IDF, Word2Vec, GloVe") and is available as an alternative feature set, worth being upfront about if a panelist asks "did you actually train the Random Forest on Word2Vec features?" — the honest answer is that TF-IDF was the representation carried through to the final classical-ML tuning grid, with Word2Vec implemented and demonstrated as the second required representation.

**Cell 48 — the `Vocabulary` class** (for the RNN family's integer-token sequences).
```python
class Vocabulary:
    PAD, OOV = 0, 1
    def __init__(self, num_words=8000):
        self.num_words = num_words
        self.word2idx = {}
    def fit(self, texts):
        counts = {}
        for t in texts:
            for w in str(t).split():
                counts[w] = counts.get(w, 0) + 1
        ranked = sorted(counts, key=counts.get, reverse=True)[: self.num_words - 2]
        self.word2idx = {w: i + 2 for i, w in enumerate(ranked)}
        return self
    def encode(self, texts, max_len=MAX_LEN):
        out = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.word2idx.get(w, self.OOV) for w in str(t).split()][:max_len]
            out[i, : len(ids)] = ids
        return out
```
- Builds a **frequency-ranked vocabulary capped at `num_words=8000`** from the training split only, reserving index `0` for padding (`PAD`) and `1` for out-of-vocabulary words (`OOV`) — real words get indices 2 upward, ranked by descending frequency (so the most common word gets index 2, etc. — this ordering has no modeling significance beyond being deterministic/reproducible).
- `encode()` converts each text into a fixed-length integer sequence of length `MAX_LEN=48`: unknown words become the `OOV` index, sequences longer than 48 tokens are **truncated**, and sequences shorter than 48 are **left as zero-padded** (`np.zeros` pre-fill, only the first `len(ids)` positions overwritten) — i.e., **right-padding** (padding added *after* the real tokens, not before).
- Result for the `policy` scheme: a 7,812-token vocabulary (smaller than the theoretical 8,000 cap, since the training split's actual distinct-word count came in just under that ceiling) and encoded shapes (11344, 48) / (2088, 48) / (3911, 48) for train/val/test.
- This vocabulary is fit **fresh, per split scheme** (`build_sequences(scheme_parts)` is called once inside the per-scheme loop in cell 69) — meaning the `random` and `policy` schemes each get their own independently-fit vocabulary object, which is correct: since the two schemes have different training rows, fitting vocabulary from the correct training pool each time avoids leaking vocabulary from either scheme's held-out rows.

**Cell 50 — BERT tokenization setup.**
```python
BERT_MODEL_NAME = "bert-base-uncased"
BERT_PREPROCESS_VARIANT = "minimal"
BERT_MAX_LEN = 64
BERT_MAX_EPOCHS = 3
BERT_PATIENCE = 1
BERT_FROZEN_LAYERS = 10
bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
```
- **Why `minimal` preprocessing for BERT, but `base` for everything else**: BERT's own WordPiece tokenizer was pre-trained on large-scale, largely unprocessed natural text — it already has built-in handling for casing, punctuation, and subword decomposition, and it benefits from seeing text close to its *natural* form rather than pre-stripped of punctuation/structure the way a bag-of-words model needs. The `minimal` variant only strips HTML and normalizes whitespace/case, leaving punctuation and structure intact for BERT to tokenize itself — this is a deliberate, representation-specific preprocessing choice, not an oversight.
- `BERT_MAX_LEN = 64` was chosen after measuring the actual WordPiece token-length distribution on the training split: median 20 tokens, 90th percentile 59, max 369. A max length of 64 covers the vast majority of spans (comfortably past the 90th percentile) without paying the quadratic compute/memory cost of accommodating the rare 369-token outlier — a reasoned trade-off between coverage and compute budget (important on Colab-class GPUs).
- `BERT_FROZEN_LAYERS = 10` and the freezing rationale are covered in §2.5.
- `BERT_MAX_EPOCHS = 3`, `BERT_PATIENCE = 1`: BERT fine-tuning conventionally needs very few epochs (2–4 is standard in the literature) since the model is already pretrained; patience of 1 means training stops the moment validation macro-F1 fails to improve for even a single epoch, reflecting how quickly BERT fine-tuning can start overfitting a small task-specific set.

**Cell 51 — `build_bert_encodings()`** wraps the HuggingFace tokenizer call with `padding="max_length", truncation=True, max_length=BERT_MAX_LEN, return_tensors="pt"`, returning `input_ids` and `attention_mask` tensors per split. `attention_mask` tells BERT's self-attention mechanism which positions are real tokens (1) vs. padding (0), so padding never influences the attention-weighted representations.

### 3.8 Model Development (Cells 52–59)

**Cell 54 — classical ML model factory.**
```python
ML_MODELS = {
    "Random Forest": lambda p: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **p),
    "Logistic Regression": lambda p: LogisticRegression(random_state=RANDOM_STATE, **p),
    "Naive Bayes": lambda p: MultinomialNB(**p),
}
```
A dictionary of **lambdas** that accept a hyperparameter dict `p` and construct the corresponding sklearn estimator — this pattern (factory functions keyed by model name) is what lets the later tuning loop (`tune_ml_models`) iterate generically over "every model × every hyperparameter config" without hardcoding each combination by hand. `n_jobs=-1` for Random Forest parallelizes tree-building across all available CPU cores. `random_state=RANDOM_STATE` is set on every estimator that supports it, again for reproducibility.

**Cell 56 — device selection.**
```python
DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                       else "cuda" if torch.cuda.is_available() else "cpu")
MAX_EPOCHS = 12
PATIENCE = 3
torch.manual_seed(RANDOM_STATE)
```
Checks for Apple Silicon's MPS backend first, then CUDA (Colab GPU), falling back to CPU — this ordering means the notebook is portable across a local Mac and a Colab GPU session without code changes. `torch.manual_seed` seeds PyTorch's own RNG for the neural-network portion (a separate seeding call from the NumPy seed in cell 5, since PyTorch and NumPy use different RNG state).

**Cell 57 — the three RNN-family architecture classes.**
```python
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=64, hidden_dim=32, dropout=0.5, bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        output_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(output_dim, num_classes)
    def forward(self, x):
        embedded = self.embedding(x)
        _, hidden = self.rnn(embedded)
        if self.rnn.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
        return self.fc(self.dropout(hidden))
```
- `GRUClassifier` and `LSTMClassifier` are structurally identical, swapping `nn.RNN` for `nn.GRU` / `nn.LSTM` respectively (LSTM's forward additionally unpacks `(hidden, cell)` from `self.lstm(embedded)` since LSTM returns both a hidden state and a cell state, whereas RNN/GRU return only a hidden state).
- **`forward()` logic**: (1) look up token embeddings, (2) run the recurrent layer over the whole sequence, keeping only the **final hidden state** (the summary of the entire sequence — this is a "many-to-one" sequence classification design, as opposed to a "many-to-many" tagging design), (3) for bidirectional models, concatenate the final forward-direction hidden state and the final backward-direction hidden state (`hidden[-2]`/`hidden[-1]`, the last two layers in PyTorch's stacked hidden-state tensor when `bidirectional=True`) into one `2×hidden_dim`-length vector, (4) apply dropout, (5) project to `num_classes` logits via a single linear layer.
- `output_dim = hidden_dim * (2 if bidirectional else 1)`: the classification head's input size doubles for bidirectional models since forward and backward hidden states are concatenated, not summed/averaged.
- `NN_MODELS` dictionary maps each of the 6 required architecture names to the correct class + `bidirectional` flag, with a dict-comprehension filter (`{k: v for k, v in p.items() if k not in ("lr", "class_weight")}`) stripping the training-only hyperparameters (`lr`, `class_weight`) out of the params dict before passing the rest (`embed_dim`, `hidden_dim`, `dropout`) into the model constructor — `lr` and `class_weight` are consumed separately by the optimizer/loss-function setup in the training loop (cell 68), not by the model architecture itself.

**Cell 59 — BERT model factory.**
```python
def build_bert_model(num_classes):
    return AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_NAME, num_labels=num_classes)
```
`AutoModelForSequenceClassification` automatically attaches a randomly-initialized linear classification head of size `num_labels=8` on top of the pretrained BERT encoder's pooled output — this head is what actually gets trained (along with the last 2 unfrozen encoder layers) during fine-tuning.

### 3.9 Hyperparameter Tuning (Cells 60–86)

This is the largest and most mechanical section, implementing the course's "≥3 configs per model, logged in a table, tuned on validation" requirement across all 10 model types and both split schemes (10 × 3 × 2 = 60 runs).

**Cell 62 — classical ML grids and tuning loop.**
```python
ML_GRIDS = {
    "Random Forest": [
        {"n_estimators": 200, "max_depth": None, "min_samples_split": 2},
        {"n_estimators": 400, "max_depth": 60, "min_samples_split": 5},
        {"n_estimators": 300, "max_depth": 30, "min_samples_split": 2, "class_weight": "balanced"},
    ],
    "Logistic Regression": [
        {"C": 1.0, "solver": "lbfgs", "max_iter": 1000},
        {"C": 5.0, "solver": "lbfgs", "max_iter": 2000},
        {"C": 1.0, "solver": "lbfgs", "max_iter": 2000, "class_weight": "balanced"},
    ],
    "Naive Bayes": [{"alpha": 1.0}, {"alpha": 0.3}, {"alpha": 0.05}],
}
```
- **Design pattern across every grid in the notebook** (ML, NN, BERT alike): configuration 1 = a reasonable baseline; configuration 2 = a capacity/regularization variant (bigger forest / higher C / lower smoothing — testing whether more model capacity or less regularization helps); configuration 3 = a **`class_weight="balanced"` (or equivalent) variant** — this is the concrete, testable instantiation of "minority-class-aware training," present in *every single model family*, not just claimed once. This consistent 3rd-config pattern is worth explicitly pointing out if asked "how did you approach hyperparameter tuning strategically" — it wasn't a blind grid search; each grid was designed to test capacity vs. imbalance-handling as the two axes of interest.
- Naive Bayes's grid instead varies only `alpha` (Laplace smoothing strength) since MultinomialNB doesn't support `class_weight` directly — 1.0 (standard Laplace smoothing), 0.3 and 0.05 (progressively closer to raw MLE, testing whether less smoothing helps given the corpus is reasonably large).

`tune_ml_models(parts)`:
```python
for model_name, configs in ML_GRIDS.items():
    best_score, best_model, best_params = -1, None, None
    for i, params in enumerate(configs, 1):
        model = ML_MODELS[model_name](params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        score = f1_score(y_val, y_pred, average="macro")
        ...
        if score > best_score:
            best_score, best_model, best_params = score, model, params
```
For every (model, config) pair: fit on train, predict on **validation**, score by **macro-F1** (never test — test is held back until final evaluation), and keep only the best-scoring config per model. This whole `tune_ml_models` function is then called once per split scheme (`for scheme_name, scheme_parts in schemes.items(): ... tune_ml_models(scheme_parts)`), so the classical ML models are independently tuned and best-selected **separately for `random` and `policy`** — a model good for the leaky scheme is not assumed to also be the best config for the honest scheme, and indeed the printed per-config results show the best config sometimes differs between schemes.

Sample of the actual logged output (`random` scheme):
```
Random Forest | Config 1 | Macro F1 = 0.7103  (125.6s)
Random Forest | Config 2 | Macro F1 = 0.6316  (25.7s)
Random Forest | Config 3 | Macro F1 = 0.6760  (18.0s)
Logistic Regression | Config 1 | Macro F1 = 0.6598  (3.0s)
Logistic Regression | Config 2 | Macro F1 = 0.7229  (11.3s)
Logistic Regression | Config 3 | Macro F1 = 0.6894  (1.9s)
Naive Bayes | Config 1 | Macro F1 = 0.5937  (0.0s)
Naive Bayes | Config 2 | Macro F1 = 0.6983  (0.0s)
Naive Bayes | Config 3 | Macro F1 = 0.7264  (0.0s)
```
Note Random Forest's config 1 (unbounded `max_depth=None`, 200 trees) is the slowest by a wide margin (125.6s) — unconstrained tree depth on TF-IDF's 5000-dimensional sparse input is expensive; capping depth (`max_depth=60` / `30` in configs 2/3) cuts training time roughly 5–7× at some accuracy cost, a visible and explainable time/accuracy trade-off if asked about training cost.

**Cell 63** consolidates all logged tuning runs into `runs_df` and writes them to `./logs/training_runs.csv` — this is the literal "dedicated table in your code" the course rubric asks for; by the end of the notebook it holds all 60 rows (`scheme, Model, Configuration, Parameters, Validation Macro F1, Training Seconds`).

**Cell 64** plots hyperparameter sensitivity (bar chart per model × config, faceted by scheme) — a compact visual answer to "did tuning actually matter," since the bars visibly differ across configs.

**Cells 66–69 — NN grids and the shared training loop, `train_one_config()`.**
```python
GRIDS_NN = {
    "SimpleRNN": [
        {"embed_dim":64, "hidden_dim":32, "dropout":0.5, "lr":1e-3},
        {"embed_dim":128, "hidden_dim":64, "dropout":0.3, "lr":1e-3},
        {"embed_dim":64, "hidden_dim":64, "dropout":0.5, "lr":5e-4, "class_weight":"balanced"},
    ], ... # identical structure for all 6 architectures
}
```
Every one of the 6 RNN-family architectures shares **the exact same 3-config grid shape**: config 1 = baseline capacity, config 2 = larger embedding/hidden size with lighter dropout (more capacity, less regularization), config 3 = same as config 1's hidden size but with a **halved learning rate and `class_weight="balanced"`** (slower, more careful optimization specifically paired with the imbalance-handling test).

`train_one_config()` — the shared training loop used for every NN architecture:
```python
def train_one_config(model_name, params, vocab_size, n_classes, class_counts,
                      train_loader, val_loader, labels):
    model = NN_MODELS[model_name](vocab_size, n_classes, params).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    if params.get("class_weight") == "balanced":
        freq = np.array([class_counts.get(labels[i], 1) for i in range(n_classes)], dtype=np.float32)
        weights = torch.tensor(freq.sum() / (n_classes * freq), dtype=torch.float32).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()
    best_f1, best_state, patience_left = -1, None, PATIENCE
    for epoch in range(MAX_EPOCHS):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(DEVICE)), yb.to(DEVICE))
            loss.backward()
            optimizer.step()
        model.eval()
        # ... evaluate on val_loader, compute macro-F1 ...
        if score > best_f1:
            best_f1, best_state, patience_left = score, {k: v.clone() for k,v in model.state_dict().items()}, PATIENCE
        else:
            patience_left -= 1
        if patience_left <= 0:
            break
    model.load_state_dict(best_state)
    return model, best_f1
```
- `freq.sum() / (n_classes * freq)` is exactly the inverse-frequency class-weighting formula from §2.4 — each class's weight is inversely proportional to how often it appears, normalized so weights average to 1 across classes.
- The standard PyTorch training loop pattern: `optimizer.zero_grad()` → forward pass → `loss.backward()` (backpropagation) → `optimizer.step()` (gradient descent update), repeated per mini-batch, for up to `MAX_EPOCHS=12` epochs.
- **Early stopping with best-weights restoration**: after every epoch, validation macro-F1 is computed; if it's the best seen so far, a **deep copy** of the model's weights is stored (`{k: v.clone() for k, v in model.state_dict().items()}` — `.clone()` is essential here, since without it the stored dict would just hold *references* to the same tensors that keep changing as training continues); if it doesn't improve, `patience_left` decrements, and training stops once patience is exhausted. At the end, the **best** (not final) weights are reloaded — this guards against the common neural-net failure mode of overfitting during the tail of training.

**Cell 69** loops this training procedure across every (scheme, architecture, config) combination, logging results into the same shared `all_runs` list, and stores the best model per architecture per scheme in `all_best_nn_models`.

Actual logged NN tuning output (excerpt, `random` scheme) — a striking illustration of the theory in §2.4:
```
SimpleRNN | Config 1 | Macro F1 = 0.1234
SimpleRNN | Config 2 | Macro F1 = 0.1674
SimpleRNN | Config 3 | Macro F1 = 0.1216
Bidirectional SimpleRNN | Config 1 | Macro F1 = 0.4365
Bidirectional SimpleRNN | Config 2 | Macro F1 = 0.5974
Bidirectional SimpleRNN | Config 3 | Macro F1 = 0.3872
GRU | Config 1 | Macro F1 = 0.3817
Bidirectional GRU | Config 1 | Macro F1 = 0.6511
Bidirectional GRU | Config 2 | Macro F1 = 0.6748
```
Bidirectionality alone roughly **triples to quadruples** SimpleRNN's macro-F1 (0.12–0.17 → 0.39–0.60) even before comparing to the gated (GRU/LSTM) architectures — direct empirical support for the vanishing-gradient / limited-context arguments made in §2.4.

**Cells 70–71 — BERT grid.**
```python
BERT_GRID = [
    {"lr": 2e-5, "batch_size": 16},
    {"lr": 3e-5, "batch_size": 32},
    {"lr": 5e-5, "batch_size": 16, "class_weight": "balanced"},
]
```
Learning rates in the `2e-5`–`5e-5` range are the standard recommended fine-tuning range for BERT-scale models (much smaller than the `1e-3`-scale rates used for the from-scratch RNNs, since BERT's pretrained weights should only be nudged gently, not retrained from random initialization) — config 3 again pairs a (larger) learning rate with `class_weight="balanced"`.

**Cell 83 — BERT tuning/training/evaluation, all in one function set.** Structurally mirrors `train_one_config` for the RNN family, with BERT-specific additions:
```python
model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_NAME, num_labels=n_classes, attn_implementation="eager").to(DEVICE)
for param in model.bert.embeddings.parameters():
    param.requires_grad = False
for layer in model.bert.encoder.layer[:BERT_FROZEN_LAYERS]:
    for param in layer.parameters():
        param.requires_grad = False
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=params["lr"])
```
- Sets `requires_grad = False` on the embedding layer and on the **first 10 of 12** encoder layers, meaning only the last 2 encoder layers plus the classification head receive gradient updates — the literal implementation of the layer-freezing strategy discussed in §2.5.
- `optimizer = torch.optim.AdamW(trainable, ...)` is constructed from **only the trainable parameter subset** (`trainable = [p for p in model.parameters() if p.requires_grad]`) — this both saves memory (no optimizer state for frozen parameters) and ensures frozen weights genuinely never move.
- `AdamW` (Adam with decoupled weight decay) is the de facto standard optimizer for Transformer fine-tuning (as opposed to plain `Adam`, used for the RNN family) — worth noting the deliberate optimizer choice difference if asked.
- `attn_implementation="eager"` forces the standard (non-fused/non-flash) attention computation path — typically chosen for broader hardware compatibility or when intermediate attention weights might be needed, at some possible speed cost versus fused kernels.

Actual logged BERT training (an epoch-by-epoch trace, `random` scheme, config 1):
```
epoch  1  val macro-F1 0.6081  acc 0.7055  *
epoch  2  val macro-F1 0.6841  acc 0.7509  *
epoch  3  val macro-F1 0.7160  acc 0.7678  *
Best BERT Base config for [random]: {'lr': 2e-05, 'batch_size': 16}
  Validation Macro F1: 0.7160
  Test Macro F1      : 0.7208
```
The `*` marks an improving epoch (i.e., the epoch whose weights got checkpointed). Config 1 (smallest learning rate, no class-weighting) won on the `random` scheme; the notebook re-runs this whole procedure independently for the `policy` scheme too, where — as shown in §3.13 — BERT ends up being the **single best model overall** on the honest evaluation.

**Cell 85 — checkpoint saving.** The **policy-scheme** BERT model specifically (not the random-scheme one) is persisted to disk (`./models/bert_policy_checkpoint/`) along with the tokenizer and a `label_map.json` (storing the ordered label list, max sequence length, and base model name) — this checkpoint is exactly what gets reloaded later for the Bangladesh external-validation pipeline (§4). Choosing the **policy-disjoint** checkpoint (rather than the leakier random-scheme one) for this reuse is itself a methodologically sound choice: the policy-disjoint model is the one whose reported performance is a trustworthy estimate of generalization to genuinely unseen policies, which is exactly the property needed before trusting it on entirely new (Bangladeshi) websites.

### 3.10 Model Evaluation (Cells 72–93)

**Cell 75 — `evaluate_ml_model()`.** Computes accuracy, macro-F1, weighted-F1, per-class precision/recall/F1/support (via `precision_recall_fscore_support(..., zero_division=0)` — `zero_division=0` prevents a runtime warning/error and instead reports 0 for any class with no predicted or true examples in a given fold, a defensive default), the confusion matrix, and the full text `classification_report`, bundling everything into one results dict per model per scheme. This function (and its NN/BERT counterparts, cells 80 and 83) is called on the held-out **test** set only — the first and only time test data is touched in the whole pipeline, satisfying the "test set is used exactly once, for final reporting" best practice.

**Cell 77 — confusion matrix heatmaps** (`seaborn.heatmap`, `annot=True, fmt="d", cmap="Blues"`) plotted for the honest `policy` scheme — the notebook explicitly labels this "the honest generalization estimate" in its own printed heading, again reinforcing the leakage-aware framing throughout.

**Cells 78, 86, 88, 93 — results persistence.** Results are serialized to disk at multiple checkpoints: `./results/ml_comparison.csv` / `ml_results.json` (classical ML), `./logs/training_runs.csv` (all 60 tuning runs, refreshed as more models finish), `./results/model_comparison.csv` (the final consolidated table across all 10 models × 2 schemes), and `./results/model_results.json` (full nested results including confusion matrices, serialized via a custom `_json_default` helper that calls `.tolist()` on anything array-like, e.g., NumPy confusion-matrix arrays, so they become JSON-serializable). Keeping structured, reloadable result artifacts (rather than only printed output) is good experimental hygiene and directly supports the "record all tuning runs in a dedicated table" and "comparison tables/figures" course requirements.

### 3.11 Master Results Table (Cell 88 output — the numbers to know cold)

```
Scheme                   Model  Accuracy  Macro F1  Weighted F1
policy               BERT Base  0.7152    0.7060    0.7138
policy             Naive Bayes  0.7026    0.7011    0.6987
policy     Logistic Regression  0.6789    0.6923    0.6770
policy           Random Forest  0.6771    0.6516    0.6673
policy      Bidirectional LSTM  0.6699    0.6083    0.6663
policy       Bidirectional GRU  0.6331    0.5859    0.6344
policy Bidirectional SimpleRNN  0.6175    0.4891    0.6090
policy                     GRU  0.5850    0.4755    0.5832
policy                    LSTM  0.5794    0.4425    0.5764
policy               SimpleRNN  0.3863    0.1310    0.3357
random     Logistic Regression  0.7740    0.7534    0.7713
random             Naive Bayes  0.7575    0.7258    0.7547
random           Random Forest  0.7798    0.7212    0.7739
random               BERT Base  0.7586    0.7208    0.7553
random       Bidirectional GRU  0.7640    0.7000    0.7611
random      Bidirectional LSTM  0.7598    0.6840    0.7568
random Bidirectional SimpleRNN  0.7283    0.6118    0.7222
random                    LSTM  0.6914    0.5489    0.6826
random                     GRU  0.7110    0.5194    0.7043
random               SimpleRNN  0.4823    0.1719    0.4080
```

**Best/worst per scheme (Cell 90 output):**
- `random` scheme: **best** = Logistic Regression (macro-F1 0.7534, accuracy 0.7740); **worst** = SimpleRNN (macro-F1 0.1719, accuracy 0.4823).
- `policy` scheme (the honest one): **best** = **BERT Base** (macro-F1 0.7060, accuracy 0.7152); **worst** = SimpleRNN (macro-F1 0.1310, accuracy 0.3863).
- **The reported headline result of the whole project**: *best-performing model = BERT Base, test macro-F1 0.7060, under the policy-disjoint (honest) evaluation.* This — not the random-split number — is the number to lead with if asked "what was your best result," with the immediate caveat that it's deliberately the leakage-controlled figure.

### 3.12 Leakage Effect Quantification (Cell 92 output) — the project's central finding, expressed as numbers

```
                  Model  Macro F1 (random)  Macro F1 (policy)  Macro F1 inflation  Accuracy inflation
Bidirectional SimpleRNN            0.6118              0.4891              0.1228               0.1108
      Bidirectional GRU            0.7000              0.5859              0.1140               0.1309
                   LSTM            0.5489              0.4425              0.1064               0.1120
     Bidirectional LSTM            0.6840              0.6083              0.0757               0.0899
          Random Forest            0.7212              0.6516              0.0696               0.1027
    Logistic Regression            0.7534              0.6923              0.0611               0.0952
                    GRU            0.5194              0.4755              0.0439               0.1260
              SimpleRNN            0.1719              0.1310              0.0410               0.0960
            Naive Bayes            0.7258              0.7011              0.0247               0.0549
              BERT Base            0.7208              0.7060              0.0148               0.0435
```

**Talking points from this table (have these ready verbatim, they're the project's core evidence):**
- **Every single model** is inflated by the leaky `random` split relative to the honest `policy` split — leakage is a *systematic* effect, not something isolated to one model family.
- **The RNN family (especially bidirectional variants) is inflated the most** (Bidirectional SimpleRNN +0.123 macro-F1, Bidirectional GRU +0.114) — a plausible explanation: RNNs, with their large trainable embedding table indexed by exact vocabulary tokens, are especially prone to essentially memorizing exact wordings seen during training when duplicate/near-duplicate spans leak across the split.
- **BERT is inflated the *least*** (+0.0148 macro-F1, the smallest of all 10 models) and **Naive Bayes second-least** (+0.0247). For BERT, this is a defensible, explainable result: BERT's pretrained, general-purpose language representations already generalize well from limited fine-tuning data, so it relies comparatively less on memorizing specific spans seen during training — its performance gain from "accidentally re-seeing" a leaked clause is smaller than for a model with a from-scratch, vocabulary-indexed embedding table. This is also *part of why* BERT ends up the best model on the honest split: it isn't artificially propped up by leakage the way, say, Bidirectional GRU's *reported* random-scheme number (0.70 macro-F1, deceptively close to BERT's 0.72) actually is — once leakage is controlled for, Bidirectional GRU drops to 0.586 while BERT only drops to 0.706.
- **This table is the single best answer to "what did leakage-aware evaluation actually buy you"** — it converts a qualitative claim ("random splits overstate performance") into 10 concrete, per-model numbers, with a clear model-family pattern (RNNs are more leakage-sensitive than BERT or the smoothed/probabilistic Naive Bayes).

### 3.13 A note on the discrepancy with the planning docs' "~95% vs ~6% accuracy" framing

The project's earlier planning memory paraphrased the leakage finding as "contrasting ~95% vs ~6% accuracy under the two schemes." Having now walked through the actual executed numbers, the precise, defensible statement is:
- **95.23% vs 5.96%** are the **percentages of test rows whose exact clause text also appears in the training set** (the leakage-*exposure* rate of each split scheme — cell 38's `describe_scheme` output), **not** model accuracy figures.
- Actual **model accuracy** under the two schemes ranges roughly **38–78%** (policy scheme) vs. **48–78%** (random scheme) depending on the model, and macro-F1 (the metric that matters most given the imbalance) ranges roughly **13–71%** (policy) vs. **17–75%** (random).
- If a viva panelist repeats the "~95% vs ~6%" framing, the correct response is to clarify that this refers to the *leakage exposure percentage of the two splits*, and then pivot to the *actual* per-model macro-F1 inflation table (§3.12) as the true, more nuanced quantitative finding.

### 3.14 Data Preparation Sanity Notes (things to be ready to explain if pressed on methodology)

- **Order of operations matters and is respected**: split first (cell 38), *then* fit any statistic-dependent transformation (TF-IDF vectorizer, RNN vocabulary, and — implicitly, since it's a pretrained tokenizer with a fixed vocabulary — BERT's tokenizer) only on the resulting training partition. This ordering is what prevents a second, subtler form of leakage (representation/statistic leakage) beyond the row/clause-level leakage that is the project's named focus.
- **Class weighting is a *training-time* technique, not a *sampling* technique**: the project uses loss re-weighting (`class_weight="balanced"` for sklearn models, an inverse-frequency-weighted `nn.CrossEntropyLoss` for PyTorch models) rather than oversampling minority classes or undersampling majority classes. This avoids the specific risks of oversampling (duplicating minority examples can *itself* be a leakage-adjacent risk if it's not carefully confined to the training split, and can amplify noise in a small class) while still directly counteracting the imbalance in the objective function.
- **Why 3 configs specifically pair "more capacity" against "class-balanced training"**: this design lets the tuning results *speak to* the imbalance question directly — for any given architecture, the results table shows whether the added-capacity config or the class-weighted config won on validation macro-F1, giving an empirical (if informal) signal about which strategy helps more for that architecture, rather than just an assumption.

---

## 4. Bangladesh External Validation Pipeline (Cells 94–101)

This is "BD External Validation — Tier 1: transfer test on BD company policies," the project's implementation of the Bangladesh-focused external-validation idea. Conceptually, this is the **cleanest possible generalization test** available to the project: the model has *never* seen any Bangladeshi company's policy in any form during training — there is no possibility of clause-level leakage at all here, unlike even the policy-disjoint OPP-115 split, which still has ~6% residual boilerplate overlap.

**Cell 95 — mounts Google Drive** (`from google.colab import drive; drive.mount('/content/drive')`) — this is Colab-specific plumbing to access a persistent working directory across sessions (needed because scraping + BERT inference on 35 companies is expensive enough to want to cache results rather than re-run every time the notebook is opened).

**Cell 96 — loads the target company list.** `bd_privacy_data_subset_35.csv`: 35 Bangladeshi companies across 10 industries, sector-balanced (Banking 8, Telecommunications 4, Mobile Financial Services 3, E-commerce 3, E-commerce Marketplace 3, Retail and Consumer Goods 3, Healthcare and Diagnostics 3, Healthcare Provider 3, News Media 3, Software and IT 2) — this is a genuine cross-sector sample, not concentrated in one industry, so the transfer test isn't confounded by a single domain's writing style.

**Cell 98 — scraping and text extraction (cached).**
```python
def bd_extract_main_text(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(STRIP_TAGS):    # script, style, noscript, nav, header, footer, svg, form, iframe
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text(separator="\n").split("\n")]
    return "\n".join(ln for ln in lines if ln)

def bd_fetch_one(url, retries=1):
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, headers=SCRAPE_HEADERS, timeout=15, allow_redirects=True)
            if resp.status_code == 200 and resp.text.strip():
                return resp.text, None
            ...
        except requests.RequestException as e:
            last_error = f"{type(e).__name__}: {e}"
        if attempt < retries:
            time.sleep(2)
    return None, last_error
```
- `BeautifulSoup` + a `STRIP_TAGS` list (`script, style, noscript, nav, header, footer, svg, form, iframe`) removes non-content chrome from the raw HTML before extracting visible text — this is the standard "boilerplate removal" step any web-scraped-text pipeline needs, distinct from (and prior to) the project's own `TextCleaner`.
- `SCRAPE_HEADERS` sets a realistic browser `User-Agent` string and `Accept-Language` — a common, defensible practice to avoid being blocked by basic bot-detection that checks for missing/default request headers (not an attempt to bypass consent walls or authentication — it's simply requesting the same public page a browser would).
- **Retry with backoff**: `bd_fetch_one` retries failed requests once with a 2-second delay, and separately `time.sleep(1)` is inserted between *different* companies' requests in the main loop — polite scraping etiquette that avoids hammering target servers.
- **Caching pattern**: `if os.path.exists(extracted_path): ... reuse ... else: ... scrape and save ...` — this means re-running the notebook doesn't re-scrape 35 live websites every time (expensive, slow, and could look like repeated hostile traffic to the target sites); it's cached to CSV after the first successful run.

**Cell 99 — sentence segmentation and BERT classification.**
```python
def bd_segment_sentences(raw_text):
    sentences = []
    for block in str(raw_text).split("\n"):
        for sent in sent_tokenize(block):
            n_words = len(sent.split())
            if BD_MIN_SENT_WORDS <= n_words <= BD_MAX_SENT_WORDS:  # 4 to 120
                sentences.append(sent)
    return sentences
```
- Uses NLTK's `sent_tokenize` (sentence-boundary detection, distinct from `word_tokenize`) to break each extracted text block into individual sentences, then filters to sentences of **4–120 words** — this discards both noise (very short fragments like nav-menu leftovers or single-word lines) and unreasonably long run-on blocks (which likely indicate a mis-parsed block of unrelated concatenated text rather than a genuine single sentence) before feeding sentences to the classifier.
- **Quality filtering before inference**: `usable = bd_extracted[(status=="ok") & (char_count >= BD_MIN_PAGE_CHARS)]` (`BD_MIN_PAGE_CHARS = 500`) drops pages that technically returned HTTP 200 but extracted almost no text — a strong signal of a JavaScript-rendered page where the actual policy content is injected client-side and never appears in the raw HTML this `requests`-based scraper receives (a known, disclosed limitation — see §4 result below).
- The **saved policy-disjoint BERT checkpoint** (from cell 85) is reloaded (`AutoModelForSequenceClassification.from_pretrained(BERT_CHECKPOINT_DIR, ...)`) along with its tokenizer and label map, then run in evaluation mode (`bd_model.eval()`, `with torch.no_grad()`) in batches of 32 sentences, producing a `predicted_category` and a softmax-derived `confidence` (the max class probability) for every sentence.
- Predictions and per-category confidence/comparison statistics are cached to CSV in the same "compute once, reuse thereafter" pattern as the scraping step.

**Cell 100–101 — results.**
- Usable text extracted: **26 / 35 companies**.
- **6 companies dropped** for near-empty JS-rendered pages: Robi Axiata PLC, Banglalink Digital Communications Limited, Nagad Limited, HalalBari, Popular Diagnostic Centre Limited, Samitivej Hospital Bangladesh — a disclosed, explainable limitation of using a lightweight `requests`-based scraper against modern JavaScript-heavy sites (a headless-browser scraper like Playwright/Selenium would likely recover these, and this is exactly the kind of infrastructure the planning docs earmarked — `playwright` — as future work for a fuller Bangladesh collection).
- **3 companies dropped** for outright fetch failure: Prime Bank PLC, Teletalk Bangladesh Limited, Sashroye Bangladesh.
- Final sentence-level prediction set: **3,120 sentences across 26 companies**, mean prediction confidence **0.7126**.

**Comparison table (OPP-115 ground-truth category share vs. BD model-predicted category share):**
| Category | OPP-115 % | BD predicted % | Gap (pts) | BD mean confidence |
|---|---|---|---|---|
| Third Party Sharing/Collection | 27.76 | 21.70 | −6.06 | 0.7252 |
| User Choice/Control | 9.66 | 4.87 | −4.79 | 0.5498 |
| User Access, Edit and Deletion | 3.97 | 2.60 | −1.37 | 0.6734 |
| International and Specific Audiences | 3.05 | 2.63 | −0.42 | 0.6397 |
| Policy Change | 2.63 | 4.39 | +1.76 | 0.8102 |
| First Party Collection/Use | 46.97 | 48.78 | +1.81 | 0.7227 |
| Data Retention | 1.93 | 4.10 | +2.17 | 0.6117 |
| Data Security | 4.03 | 10.93 | +6.90 | 0.7405 |

**Talking points:**
- **First Party Collection/Use dominates both distributions** (~47–49%) — consistent with the idea that "we collect your data" language is universal boilerplate across jurisdictions and company types, and the model correctly identifies it as by far the most common practice in Bangladeshi policies too.
- **Data Security shows the largest gap** (+6.9 points, predicted far more often in BD text than in OPP-115) — a plausible domain-shift explanation worth having ready: Bangladeshi company policies (especially the many banking/MFS/telecom entries in this 35-company sample) may emphasize security-related language more heavily than the mostly-US OPP-115 source policies, or the model may be *over-predicting* Data Security on unfamiliar phrasing it isn't confident about (Data Security's BD mean confidence, 0.7405, is actually one of the higher confidence scores, weakly arguing against pure "confused guessing" and toward a genuine content difference — but this is exactly the kind of finding that would need the human-review step the ideation doc flags, not a claim to overstate).
- **User Choice/Control has the lowest BD confidence (0.5498)** and is under-predicted (−4.79 points) — the model is *least* sure about this category on Bangladeshi text, a sensible domain-shift diagnostic: "opt-out"/consent-mechanism language may be phrased differently (or be less standardized) in this regional sample than in the largely-US OPP-115 training distribution.
- **Framing discipline (repeat if asked)**: per the project's own documented constraint (carried over from the planning docs and honoured in how this section is written), a **missing or low-confidence prediction is never claimed as evidence that a company is legally non-compliant** — it is reported strictly as a **potential disclosure gap or a domain-shift signal requiring human review**, not a legal conclusion. This is an important sentence to say verbatim if a panelist pushes on "so are these companies breaking the law" — the answer is a clear no, that's outside what this model or this project can determine.

---

## 5. Master Summary Tables (for fast recall)

### 5.1 The one-paragraph project summary
"We built an 8-class privacy-policy clause classifier on the OPP-115-derived dataset (17,343 rows, 115 policies, 24.3× class imbalance), comparing 10 models — 3 classical (Random Forest, Logistic Regression, Naive Bayes on TF-IDF) and 7 neural (SimpleRNN/GRU/LSTM and their bidirectional variants, plus fine-tuned BERT-base with the last 2 layers unfrozen) — each tuned across 3 hyperparameter configurations (including a class-balanced-loss variant) on both a conventional random split and a policy-disjoint split, for 60 total tuning runs. The central finding is that every model's reported performance is inflated by the conventional random split — most severely for the RNN family (up to +0.12 macro-F1) and least for BERT (+0.015 macro-F1) — and that under the honest, leakage-controlled policy-disjoint evaluation, fine-tuned BERT is the best model (macro-F1 0.706). We further validated the policy-disjoint BERT checkpoint on 26 real, freshly-scraped Bangladeshi company privacy policies (3,120 sentences), a genuinely leakage-free out-of-distribution test, finding broadly consistent category proportions with domain-shift signals in Data Security and User Choice/Control worth further, human-reviewed investigation."

### 5.2 Numbers cheat-sheet
| Item | Value |
|---|---|
| Rows / policies / clauses / spans | 17,343 / 115 / 3,204 / 12,019 |
| Imbalance ratio | 24.3× |
| Multi-category clauses | 34.93% (max 8 categories on one clause) |
| Random-split test-row leakage | 95.23% |
| Policy-split test-row leakage | 5.96% |
| TF-IDF dimensionality / sparsity | 5,000 features / 99.43% sparse |
| RNN vocabulary size (policy scheme) | 7,812 tokens, MAX_LEN=48 |
| BERT max sequence length | 64 tokens (median 20, p90 59) |
| BERT frozen layers | 10 of 12 |
| Total tuning runs | 60 (10 models × 3 configs × 2 schemes) |
| Best model (honest, policy split) | BERT Base — macro-F1 0.7060, accuracy 0.7152 |
| Worst model (both splits) | SimpleRNN — macro-F1 0.131 (policy) / 0.172 (random) |
| Largest leakage inflation | Bidirectional SimpleRNN, +0.1228 macro-F1 |
| Smallest leakage inflation | BERT Base, +0.0148 macro-F1 |
| BD companies scraped / usable | 35 / 26 |
| BD sentences classified | 3,120, mean confidence 0.7126 |

---

## 6. Anticipated Viva Questions & Model Answers

### 6.1 Theory questions (concepts, not code)

**Q: Why is macro-F1 the primary metric instead of accuracy?**
A: With a 24.3× class imbalance, a model that always predicts the majority class (First Party Collection/Use, 46.97%) would score ~47% accuracy while being useless on the other 7 classes. Macro-F1 averages per-class F1 *unweighted*, so the 335-example Data Retention class counts exactly as much as the 8,146-example First Party class — it directly penalizes a model for ignoring minority classes, which accuracy does not.

**Q: What's the difference between precision, recall, and F1, and why use the harmonic mean?**
A: Precision = TP/(TP+FP), "of what I predicted as X, how much was right." Recall = TP/(TP+FN), "of what was actually X, how much did I find." F1 is their harmonic mean, `2PR/(P+R)`, which is closer to the *smaller* of the two values — so F1 is low if either precision or recall is low, preventing a model from gaming the metric by being extreme on only one of the two (e.g., predicting everything as positive gives perfect recall but terrible precision; the arithmetic mean would still look decent, but F1 would correctly punish it).

**Q: Explain vanishing gradients and how LSTM/GRU address it.**
A: In a plain RNN, the gradient of the loss with respect to early-timestep parameters involves a product of many Jacobians (one per timestep) during backpropagation-through-time; if these have norm <1, the product shrinks exponentially with sequence length, so early timesteps get almost no learning signal — long-range dependencies (like negation words appearing far from the discriminative content) can't be learned. LSTM introduces a cell state with an (approximately) additive update path gated by forget/input/output gates; because the cell-state update is additive rather than a repeated matrix multiplication through a squashing nonlinearity, gradients can flow back much further with far less decay. GRU achieves a similar effect with a simpler two-gate design (reset, update) and no separate cell state.

**Q: Why does the bidirectional wrapper help so much in your results?**
A: Bidirectional processing runs one RNN left-to-right and a second RNN right-to-left, then concatenates both final hidden states. A unidirectional RNN reading "we do not [share] your data" only knows what came *before* "share" when it processes that token; it has to wait until the sentence ends to have any signal about what follows. A bidirectional model sees the entire sentence's context (both preceding and following words) when forming its representation, which matters enormously here because "do not" (negation) can appear on either side of, or even after, the discriminative content. Empirically, this is exactly what we saw: unidirectional SimpleRNN was the single worst model in the entire comparison (macro-F1 0.13–0.17), while adding only the bidirectional wrapper (same cell type, similar parameter count) roughly tripled to quadrupled its macro-F1.

**Q: Why BERT and not GPT/a decoder-only model?**
A: This is a classification (NLU) task, not a generation task. BERT is an encoder-only architecture pretrained with Masked Language Modelling, which forces it to build bidirectional, contextual representations of each token by reading the whole sequence at once — exactly the representation a classification head needs. A decoder-only model like GPT is trained unidirectionally (left-to-right next-token prediction) and is architecturally optimized for generating new tokens, not for producing a single, holistic representation of a whole input for classification — it can be adapted to classification (e.g., via prompting or a classification head on the last token) but that's not what it's natively built for, and it's not what the course's BERT Base requirement asks for.

**Q: Why freeze 10 of BERT's 12 layers?**
A: Lower Transformer layers tend to learn general, broadly-transferable linguistic patterns (syntax, basic word relationships), while upper layers specialize toward the pretraining objective and, after fine-tuning, toward the downstream task. Freezing the lower 10 layers (a) massively cuts the number of trainable parameters, which reduces GPU memory/time cost — important on Colab-class hardware — (b) reduces the risk of overfitting or "catastrophically forgetting" useful pretrained knowledge given our comparatively small fine-tuning set, and (c) still leaves the last 2 layers plus the classification head free to adapt to our specific 8-class privacy-practice task.

**Q: What is data leakage in your context, and why is a policy-disjoint split not a complete fix for it?**
A: Leakage here means information from the (supposedly held-out) test set effectively influencing the model during training. The obvious form — the same *policy* appearing in both train and test — is eliminated by the policy-disjoint split (verified: 0 policy overlap). But privacy policies reuse standardized boilerplate language across *different, unrelated* companies (e.g., a standard COPPA clause), so an *identical clause* can still legitimately appear in a training-set policy and a completely different test-set policy. We measured this directly: 41 clauses / 233 test rows (6.0%) are still shared even under the policy-disjoint split. We chose to document this residual as a real, expected property of the domain rather than aggressively filter it out, since filtering could itself introduce a different bias.

**Q: What's TF-IDF's IDF term actually doing, mathematically?**
A: IDF(t) = log(N / df(t)), where N is the total number of documents and df(t) is the number of documents containing term t. A word that appears in almost every document (df(t) ≈ N) gets IDF ≈ log(1) ≈ 0, driving its overall TF-IDF weight toward zero regardless of how often it appears in any single document — it's treated as uninformative. A rare word that appears in only a few documents gets a large IDF, amplifying its weight when it does appear — treating it as a strong, discriminative signal for whichever documents contain it.

**Q: Why did you choose skip-gram (sg=1) over CBOW for Word2Vec?**
A: Skip-gram predicts surrounding context words from a single target word, which tends to work better on smaller corpora and for rare words, since each occurrence of a rare word still generates several training pairs (one per context word). CBOW instead predicts the target from an averaged context, which trains faster and can work slightly better for very frequent words but is less sample-efficient for rare ones. Given our corpus is domain-specific (privacy policy language) and moderate-sized (17K spans), skip-gram's better handling of less-common but potentially discriminative vocabulary (e.g., "COPPA," "biometric") was the more defensible choice.

### 6.2 "Why did you..." design-decision questions

**Q: Why use the annotated span (`text`) as the model input rather than the full `clause_text`?**
A: We measured that 34.93% of distinct clauses carry more than one category label (one clause even carries all 8). If we trained a single-label classifier directly on `clause_text`, the exact same input string would sometimes need to map to different labels across different rows — contradictory training signal that would actively confuse a single-label classifier. Using the annotated span keeps the task genuinely single-label and well-posed, since each span was annotated with exactly the one category it represents.

**Q: Then why do you keep `clause_text` in the dataset at all if you don't feed it to the model?**
A: It's retained as documented context and used analytically (EDA on clause-level multi-category structure, length-ratio statistics) and was scoped as a candidate input for a future context-aware experiment (span + surrounding clause as combined input) — a direction discussed in the planning materials but not the input actually fed to the models trained in this notebook, which use the span text alone.

**Q: Why five different preprocessing variants, and why pick `base` in the end?**
A: We wanted the preprocessing choice to be a measured decision, not an assumption, per the course's "compare preprocessing strategies" requirement. We compared vocabulary size and text-length statistics across `base` (markup/URL/email cleanup, lowercase, no stopword removal, no lemmatization), `no_stopwords`, `lemmatized`, `aggressive` (stopwords removed + lemmatized), and `minimal` (lightest touch). We chose `base` for the classical/RNN pipeline because it removes markup and identifying noise (URLs, emails, HTML) without discarding function words — specifically, negation words like "not" — which matter semantically for distinguishing, e.g., "we share" from "we do not share." Aggressive cleaning cut vocabulary size by over 40% but at the cost of exactly that kind of information.

**Q: Why does BERT get a *different*, lighter preprocessing variant (`minimal`)?**
A: BERT's own WordPiece tokenizer was pretrained on large volumes of naturally-formatted text and already has built-in mechanisms for handling casing, punctuation, and subword decomposition. Aggressively pre-cleaning text before it reaches BERT (removing stopwords, lemmatizing) would push the input away from the distribution BERT was pretrained on, potentially hurting its ability to use its pretrained knowledge. `minimal` only strips HTML/whitespace/case, leaving punctuation and word forms intact for BERT's own tokenizer to handle.

**Q: Why 5,000 max features for TF-IDF, and why unigrams + bigrams?**
A: 5,000 caps the feature-space dimensionality to keep the classical models computationally tractable and reduce overfitting risk given our training set size, while `min_df=5`/`max_df=0.8` jointly filter out both very rare (likely noise) and near-universal (uninformative) terms before the cap is even applied. Bigrams (`ngram_range=(1,2)`) let the vectorizer capture short discriminative phrases like "opt out" or "third party" that a single word alone wouldn't convey — and empirically, bigrams ended up dominating the retained vocabulary (3,448 of the 5,000 final features), suggesting phrase-level signal is genuinely important for this task.

**Q: Why class-weighting instead of oversampling the minority classes?**
A: Class-weighting (inverse-frequency loss re-weighting) directly changes the optimization objective to penalize minority-class errors more heavily, without duplicating or synthesizing any data. Oversampling risks a subtler leakage/overfitting problem: if oversampling isn't scrupulously confined to only the training partition, duplicated minority examples can leak across a split; even confined correctly to training, oversampling by duplication can cause a model to overfit to the specific wording of the (few) minority examples rather than learning the general category, since the same example is now seen many times. We considered this trade-off and chose the loss-reweighting approach for all model families.

**Q: Why fit the TF-IDF vectorizer (and vocabulary, and tokenizer statistics) on the training split only?**
A: Fitting on the whole dataset (including val/test) would let the model's *representation* — which words exist, how rare each is — be informed by data it's supposed to have never seen, which is a form of leakage distinct from (but related to) the clause-level leakage that's the project's main focus. We were careful to `.fit()`/`.fit_transform()` only on `train`, and only ever `.transform()` val/test, for TF-IDF, the RNN `Vocabulary` class, and (implicitly, since it's a fixed pretrained tokenizer) BERT's tokenizer.

**Q: Why does BERT get only 3 max epochs and patience 1, while the RNNs get up to 12 epochs and patience 3?**
A: BERT starts from a strong pretrained initialization; the literature standard for fine-tuning is a small number of epochs (2–4) since the model already "knows" language and just needs light adaptation — training longer risks overfitting a comparatively small labelled set and/or catastrophic forgetting of pretrained knowledge. The RNN family trains its embeddings and recurrent weights entirely from random initialization, so it genuinely needs more epochs and more patience to converge.

### 6.3 Code-specific / "explain this line" questions

**Q: In `Vocabulary.encode()`, what happens to a sequence shorter than `MAX_LEN`? Longer?**
A: `out = np.zeros((len(texts), max_len), dtype=np.int64)` pre-allocates an all-zero (all-`PAD`) array. For each text, `ids = [...][:max_len]` truncates to at most `max_len` tokens if the sequence is longer; then `out[i, :len(ids)] = ids` writes the (possibly truncated) token IDs starting at position 0, leaving any remaining positions as their pre-initialized `0` (`PAD`) — so shorter sequences are **right-padded** with the reserved padding index, and longer sequences are simply cut off after the first 48 tokens.

**Q: Why `.clone()` when saving `best_state` inside the training loop?**
A: `model.state_dict()` returns a dictionary of *references* to the model's current parameter tensors. Since training continues to mutate those same tensor objects in-place after this point, storing the dict without `.clone()`ing each tensor would mean `best_state` silently changes along with the live model on every subsequent epoch, defeating the whole purpose of checkpointing the best epoch. `.clone()` makes an independent copy of each tensor's *current values* at the moment of the improvement, which is what actually gets restored via `model.load_state_dict(best_state)` at the end.

**Q: Why does the bidirectional branch concatenate `hidden[-2]` and `hidden[-1]` specifically?**
A: For a single-layer bidirectional RNN/GRU/LSTM in PyTorch, the returned `hidden` tensor stacks `[forward_layer_hidden, backward_layer_hidden]` along its first dimension (for multi-layer networks it would be `[..., layer_N_forward, layer_N_backward]`); since this is a single-layer network, `hidden[-2]` is the final forward-direction hidden state and `hidden[-1]` is the final backward-direction hidden state — concatenating them (`dim=1`, the feature dimension) produces one vector containing information from *both* directions, which is then what the classification head sees.

**Q: What does `attn_implementation="eager"` do and why is it set?**
A: It tells HuggingFace's `AutoModelForSequenceClassification` to use the standard, unfused ("eager", i.e., plain PyTorch-op-by-op) self-attention computation path rather than an optimized fused/flash-attention kernel. This trades some potential speed for broader compatibility across hardware/software versions, and can matter for reproducibility/debuggability since the eager path is the reference implementation.

**Q: Explain the class-weight formula used for the neural models: `freq.sum() / (n_classes * freq)`.**
A: This is inverse-frequency weighting normalized so the weights average to 1 across classes. If class *i* has frequency `freq[i]` (its count in the training split) out of `n_classes` total classes summing to `freq.sum()` total examples, its weight is `total / (n_classes × freq[i])`. A rare class (small `freq[i]`) gets a large weight (its errors are penalized more in the cross-entropy loss); a common class gets a small weight. This is passed into `nn.CrossEntropyLoss(weight=weights)`, which multiplies each example's loss contribution by its class's weight before averaging — mathematically pushing gradient updates to care more about getting minority-class examples right.

**Q: Why `stratify=df["category"]` in the random split, but a more complex per-*policy*-dominant-category stratification for the policy split?**
A: The random split operates at the row level, so it can stratify directly on each row's own category label. The policy split must assign whole *policies* to train/val (never splitting a policy's rows across sides), so there is no single "row-level category" to stratify by when choosing *which policies* go to validation — instead, each policy is assigned a proxy label (its most frequent/"dominant" category among its own rows), and the list of *policy IDs* is stratified by that proxy, which is the closest approximation to balanced category representation achievable while still respecting full policy-level disjointness.

**Q: Why `zero_division=0` in the evaluation metric calls?**
A: `precision_recall_fscore_support` (and related sklearn metrics) would otherwise raise a runtime warning (and mathematically produce an undefined `0/0`) if a class has zero true examples or zero predicted examples in a given evaluation fold (a realistic possibility for the rarest classes in some val splits). `zero_division=0` tells sklearn to report `0.0` for that class's precision/recall/F1 in that edge case instead of warning or erroring, keeping the tuning loop robust across all folds and configs.

**Q: Why does the training loop call `model.eval()` before validation but `model.train()` before each training epoch?**
A: These toggle PyTorch modules' training-vs-inference behavior for layers that behave differently in each mode — most relevantly `nn.Dropout` (active, randomly zeroing activations, only in `.train()` mode; a no-op, passing all activations through, in `.eval()` mode) and (for the BERT branch) any batch normalization equivalents. Forgetting to call `.eval()` before validation would mean validation scores are computed with dropout noise still active, making the metric noisier and not a true reflection of the model's deterministic best behavior; forgetting `.train()` before resuming training would silently disable the regularizing effect of dropout.

### 6.4 Results-interpretation / critical-thinking questions

**Q: Your Random Forest actually got a *higher accuracy* on the random split (0.7798) than BERT did (0.7586) — does that mean Random Forest is better?**
A: No — this is exactly the kind of question the leakage-aware framing is designed to answer correctly. Accuracy on the leaky random split is not a trustworthy comparison, because different models exploit leakage differently. Looking at macro-F1 (the metric that matters given the imbalance) on the *policy*-disjoint (honest) split — Random Forest gets 0.6516 vs. BERT's 0.7060 — BERT is clearly ahead. Even on the random split's macro-F1, BERT (0.7208) actually edges out Random Forest (0.7212 — essentially tied) despite Random Forest's higher raw accuracy, which itself hints that Random Forest's accuracy advantage is concentrated in the easy majority class rather than distributed across all 8 categories.

**Q: Why is SimpleRNN so much worse than everything else, including Naive Bayes?**
A: Two compounding reasons. First, architecturally, a unidirectional SimpleRNN suffers from vanishing gradients over even moderately long sequences and has no mechanism (gates, bidirectionality) to compensate, so it struggles to learn useful sequence-level representations at all from a training set this size within our epoch budget. Second, unlike TF-IDF/Naive Bayes (which get a strong, explicit "these exact words appeared" signal immediately) or BERT (which starts from a pretrained, already-competent language representation), SimpleRNN has to learn *both* a useful embedding space *and* sequence modeling entirely from random initialization on a comparatively small, highly imbalanced dataset — it's the architecture with the fewest inductive-bias/pretraining advantages among everything tested, and the results reflect that directly.

**Q: Naive Bayes did surprisingly well (2nd best on the policy split, 0.7011 macro-F1) — why?**
A: Multinomial Naive Bayes is a strong, well-matched baseline for short, bag-of-words-style text classification: its independence assumption, while technically wrong, tends to work well in practice on sparse, high-dimensional TF-IDF-style features where the "naive" simplification doesn't cost much and its class-conditional word-frequency estimates are naturally robust with the right amount of Laplace smoothing (we tuned `alpha` down to 0.05, meaning near-minimal smoothing was actually preferred, suggesting the corpus is large/clean enough that heavy smoothing wasn't needed). It's also inherently less prone to overfitting a small training set than a flexible model like Random Forest, which likely also helps its generalization under the honest split.

**Q: Why is BERT's leakage inflation the smallest of all 10 models, and what does that tell you?**
A: BERT starts from broad, pretrained language understanding rather than learning everything from this dataset's specific wording, so its performance is less dependent on having encountered a near-identical training example, and more dependent on genuine linguistic/semantic understanding transferred from pretraining. That's exactly why its score barely moves between the leaky and honest splits (+0.0148 macro-F1) while, e.g., Bidirectional SimpleRNN's score is inflated by +0.1228 — the latter is comparatively reliant on having seen matching or near-matching text during training. This is strong indirect evidence that BERT's honest-split performance is the most trustworthy estimate of real-world generalization among all 10 models tested.

**Q: If you had more compute/time, what would you do next?**
A: Several extensions were scoped but not executed in this notebook: (1) a stricter, fully boilerplate-disjoint split (removing the residual 41 shared clauses entirely) to see whether the leakage-inflation numbers shrink further or stay similar; (2) a context-aware input comparison (span-only vs. clause-only vs. span+clause combined) since we know 34.93% of clauses carry multiple categories, so a well-designed combined-context model might improve minority-class recall without reintroducing the single-label contradiction problem; (3) evidence/explainability evaluation — comparing model-attention or SHAP/LIME-highlighted evidence against the human-annotated span boundaries; (4) a larger, headless-browser-based Bangladesh scrape (recovering the 9 companies lost to JS-rendering/fetch failure) with proper manual annotation, moving from a Tier-1 confidence/distribution comparison to a Tier-2 fully-labelled external benchmark.

**Q: Is your reported best result (BERT, macro-F1 0.706) good? How would you know if it's "good enough"?**
A: There's no dataset-external published benchmark quoted in this project to compare against directly, so "good" is best judged relative to (a) the imbalance-adjusted ceiling — macro-F1 near or above 0.9 would be unusual for an 8-class, 24×-imbalanced, short-span legal-language task even with a strong pretrained model, so 0.706 under the *honest* evaluation is a solid, credible result, not an inflated one; (b) the gap to the smallest classes specifically — the confusion matrices and per-class classification reports (available in the notebook output, not summarized numerically above) would need to be inspected to see whether 0.706 macro-F1 is being pulled down mainly by the true minority classes (Data Retention, Policy Change), which would point to where further imbalance-mitigation work should focus.

### 6.5 Bangladesh-validation-specific questions

**Q: Why is this Bangladesh test more rigorous than even your policy-disjoint OPP-115 test set?**
A: The OPP-115 policy-disjoint test set still has a small amount of residual clause-level leakage (5.96% of test rows share exact clause text with training, due to boilerplate reuse within the same underlying corpus/source). The Bangladesh policies are drawn from an entirely separate, freshly-scraped source that the model has never had *any* exposure to in any form — there is zero possibility of clause-level leakage. It's the strongest generalization test in the whole project, at the cost of not having (yet) manually annotated ground-truth labels for it, so it's evaluated via distributional/confidence comparison (Tier 1) rather than direct accuracy/F1 (which would require Tier-2 manual annotation, a scoped-but-not-executed future step).

**Q: Why did 9 of the 35 companies fail to yield usable text?**
A: 6 were dropped because the page returned successfully (HTTP 200) but with almost no extractable text (`<500` characters) — a strong signature of a JavaScript-rendered single-page application where the real policy content is injected client-side after the page loads, which a simple `requests.get()` HTTP call cannot execute (it only sees the initial, mostly-empty HTML). 3 failed outright at the network-request level (timeout, connection error, or non-200 status). Both are disclosed, explainable limitations of using a lightweight scraper rather than a full headless browser, and both are itemized by company name in the notebook's own output for full transparency.

**Q: How do you interpret the confidence scores in the BD comparison table, and why does that matter?**
A: Confidence is the softmax-derived probability of the model's top predicted class for each sentence, averaged per category. It's a domain-shift diagnostic: a category where the model is both under/over-predicting *and* has low average confidence (like User Choice/Control, gap −4.79 points, confidence 0.5498, the lowest of all 8) suggests the model is genuinely uncertain when it encounters Bangladeshi phrasing for that practice — plausibly because opt-out/consent language differs stylistically from the largely-US OPP-115 training distribution. A category with a large gap but still-high confidence (Data Security, gap +6.90, confidence 0.7405) is a different signal — the model is confidently predicting this category more often, which could mean either a genuine content difference (Bangladeshi financial/telecom policies genuinely discuss security more) or a systematic mis-mapping of some other practice onto this label; distinguishing between those two explanations is exactly the kind of question that would need human review of a sample of the actual flagged sentences, which the project correctly does not claim to have resolved.

**Q: Did you conclude anything about legal compliance from this?**
A: No, and deliberately so. The project's stated framing (carried through from planning to execution) is that a missing, low-confidence, or unusual prediction is reported only as a *potential disclosure gap or domain-shift signal requiring human review* — never as evidence of legal non-compliance. A classifier missing a mention of a practice doesn't mean the company doesn't disclose it (it could be phrased in a way the model wasn't trained to recognize); actual compliance determination requires jurisdiction-specific legal analysis that is outside this project's scope.

### 6.6 Course-requirement / process questions

**Q: Which text representations did you use, and does that satisfy the "at least 2 of TF-IDF/Word2Vec/GloVe" requirement?**
A: Yes — TF-IDF is the representation carried through the classical ML tuning/evaluation pipeline, and Word2Vec (skip-gram, 100-dim, window 5) is implemented with a document-vector-averaging function as the second representation, satisfying the course's "at least two" requirement. The neural sequence models (RNN family) instead use a task-specific, randomly-initialized trainable embedding layer (learned during training rather than a separately pretrained embedding table), and BERT uses its own pretrained contextual representations — both are additional, appropriate representations for their respective model families beyond the two explicitly required.

**Q: List your required ML and NN models and confirm you trained all of them.**
A: Required ML (all 3, all trained and tuned): Random Forest, Logistic Regression, Naive Bayes. Required NN (all 7, all trained and tuned): SimpleRNN, GRU, LSTM, Bidirectional SimpleRNN, Bidirectional GRU, Bidirectional LSTM, BERT Base. That's 10 models total, each with 3 hyperparameter configurations, each on both split schemes — 60 tuning runs in total, logged in `training_runs.csv`.

**Q: Where's your hyperparameter tuning table?**
A: Every (scheme, model, configuration) combination is appended to a shared `all_runs` list as it's tuned, and periodically written to `./logs/training_runs.csv`, with columns `scheme, Model, Configuration, Parameters, Validation Macro F1, Training Seconds` — by the end of the notebook this file holds all 60 logged runs, satisfying the "record all tuning runs in a dedicated table in your code and report" requirement directly.

**Q: How did you split train/validation/test, and is it reproducible?**
A: Two parallel schemes are built: `random` (stratified row-level 70/15/15 train/val/test via two nested `sklearn.train_test_split` calls) and `policy` (the dataset's own pre-verified policy-disjoint test set, with validation carved out of the training *policies* — not rows — stratified by each policy's dominant category). Both use the shared `RANDOM_STATE = 42` seed everywhere a `random_state` parameter is accepted, and PyTorch's own RNG is separately seeded via `torch.manual_seed(RANDOM_STATE)`, making the pipeline reproducible modulo the disclosed caveat of possible GPU non-determinism.

**Q: How do you address "severe imbalance should be noted and addressed" from the course rubric?**
A: Noted: full EDA section quantifying the 24.3× imbalance ratio with tables and visualizations (§3.3 here). Addressed: every model family (all 3 classical, all 6 RNN-family architectures, and BERT) includes a `class_weight="balanced"` (or inverse-frequency-weighted loss) configuration as one of its 3 tuned hyperparameter settings, and macro-F1 (which treats all classes equally regardless of frequency) is used as the primary tuning and reporting metric throughout, rather than accuracy.

---

## 7. Honest Limitations (be ready to state these proactively — it shows methodological maturity, not weakness)

1. **Residual boilerplate leakage remains even in the "honest" split** (5.96% of policy-scheme test rows). This is documented and quantified, not hidden, but it does mean even the policy-disjoint numbers are not a perfectly leakage-free estimate — a strict boilerplate-disjoint split (removing those 233 rows or their matching training clauses) was considered but not executed.
2. **Word2Vec is implemented but not the representation actually carried through the classical-ML tuning grid** (TF-IDF is) — if pressed on "did you train on Word2Vec," be precise about this rather than implying otherwise.
3. **The `clause_text` context field is not fed into any trained model** in this notebook — the "span + full clause as combined context" comparison was scoped in planning but not executed here.
4. **The Bangladesh validation is Tier 1 only** (distributional/confidence comparison against unlabelled scraped text) — it is *not* a labelled accuracy/F1 benchmark, because that would require manual annotation of the 3,120 BD sentences, which was not done. Don't imply the BD numbers are an "accuracy" figure — they're category-distribution and confidence diagnostics.
5. **9 of 35 targeted BD companies could not be scraped** (6 JS-rendered, 3 fetch failures) — a disclosed infrastructure limitation, not a silent gap; the affected company names are itemized in the notebook's own output.
6. **GPU non-determinism**: even with fixed seeds, some PyTorch/CUDA operations are not bit-for-bit deterministic across runs/hardware, so exact reproduction of the printed numbers to the last decimal isn't guaranteed on a different machine — a standard, disclosable caveat for any GPU-trained deep learning result, not specific to this project's rigor.
7. **No multi-seed variance reporting**: each (model, config, scheme) combination was trained once (a single `RANDOM_STATE=42` run), not averaged across multiple seeds — so reported macro-F1 differences that are small (e.g., BERT's 0.7208 vs. Random Forest's 0.7212 on the random split) should be read as "roughly tied" rather than a confident ranking, since a few points of that gap could plausibly be seed noise rather than a genuine model-quality difference. This is exactly the kind of caveat the course's "report variability across seeds where feasible" guidance anticipates, and a defensible thing to flag as future work rather than a flaw to be defensive about.
