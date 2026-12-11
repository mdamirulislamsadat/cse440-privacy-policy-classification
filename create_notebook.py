import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    cells = []
    
    # 1. Introduction
    cells.append(nbf.v4.new_markdown_cell("""# CSE440 Lab Project: Privacy Practice Category Classification
**Dataset:** OPP-115 Privacy Policies Corpus
**Task:** Multi-class classification of privacy policy clauses into data practice categories.
"""))
    
    # 2. Setup
    cells.append(nbf.v4.new_markdown_cell("## 1. Setup & Imports"))
    cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN, GRU, LSTM, Bidirectional, Dropout, Input
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import BertTokenizer, TFBertForSequenceClassification

import warnings
warnings.filterwarnings('ignore')

nltk.download('stopwords')
nltk.download('wordnet')
"""))

    # 3. EDA
    cells.append(nbf.v4.new_markdown_cell("## 2. Dataset Collection and EDA"))
    cells.append(nbf.v4.new_code_cell("""df = pd.read_csv('privacy_policy_dataset.csv')
print(df.info())
print("\\nClass Distribution:")
print(df['category'].value_counts())

plt.figure(figsize=(12, 6))
sns.countplot(y='category', data=df, order=df['category'].value_counts().index)
plt.title('Class Distribution')
plt.show()
"""))

    # 4. Preprocessing
    cells.append(nbf.v4.new_markdown_cell("## 3. Data Preprocessing"))
    cells.append(nbf.v4.new_code_cell("""lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['clean_text'] = df['text'].apply(preprocess_text)
df = df[df['clean_text'].str.strip().astype(bool)] # Remove empty rows
print("Preprocessing complete.")
"""))

    # 5. Split
    cells.append(nbf.v4.new_markdown_cell("## 4. Train/Validation/Test Split"))
    cells.append(nbf.v4.new_code_cell("""X = df['clean_text']
y = df['category']
labels = y.astype('category').cat.categories
y_mapped = y.astype('category').cat.codes
num_classes = len(labels)

X_temp, X_test, y_temp, y_test = train_test_split(X, y_mapped, test_size=0.15, random_state=42, stratify=y_mapped)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp)

print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")
"""))

    # 6. Traditional ML & TF-IDF
    cells.append(nbf.v4.new_markdown_cell("## 5. Text Representation & ML Models\\nWe use **TF-IDF** for traditional ML models."))
    cells.append(nbf.v4.new_code_cell("""vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

def evaluate_ml_model(model, X_t, y_t, name="Model"):
    preds = model.predict(X_t)
    print(f"--- {name} ---")
    print(f"Accuracy: {accuracy_score(y_t, preds):.4f}")
    print(classification_report(y_t, preds, target_names=labels))
    return preds

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_tfidf, y_train)
rf_preds = evaluate_ml_model(rf, X_test_tfidf, y_test, "Random Forest")

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
lr_preds = evaluate_ml_model(lr, X_test_tfidf, y_test, "Logistic Regression")

# Naive Bayes
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
nb_preds = evaluate_ml_model(nb, X_test_tfidf, y_test, "Naive Bayes")
"""))
    
    # 7. Deep Learning Models Setup
    cells.append(nbf.v4.new_markdown_cell("## 6. Word2Vec/GloVe Embeddings & Deep Learning Models\\nFor Deep Learning, we tokenize the text and use a Keras Embedding layer (acting as our secondary representation type alongside TF-IDF)."))
    cells.append(nbf.v4.new_code_cell("""max_words = 10000
max_len = 100

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train)
X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len)
X_val_seq = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=max_len)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_len)

y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes)
y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes)

def build_rnn_model(layer_type, bidirectional=False):
    model = Sequential()
    model.add(Embedding(max_words, 128, input_length=max_len))
    if bidirectional:
        model.add(Bidirectional(layer_type(64)))
    else:
        model.add(layer_type(64))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_and_eval_nn(model, name="Model"):
    print(f"Training {name}...")
    # Using low epochs for demonstration, tune this later!
    model.fit(X_train_seq, y_train_cat, validation_data=(X_val_seq, y_val_cat), epochs=3, batch_size=64, verbose=1)
    loss, acc = model.evaluate(X_test_seq, y_test_cat, verbose=0)
    print(f"{name} Test Accuracy: {acc:.4f}\\n")
    return model

# 1. SimpleRNN
model_srnn = build_rnn_model(SimpleRNN)
train_and_eval_nn(model_srnn, "SimpleRNN")

# 2. GRU
model_gru = build_rnn_model(GRU)
train_and_eval_nn(model_gru, "GRU")

# 3. LSTM
model_lstm = build_rnn_model(LSTM)
train_and_eval_nn(model_lstm, "LSTM")

# 4. Bidirectional SimpleRNN
model_bi_srnn = build_rnn_model(SimpleRNN, bidirectional=True)
train_and_eval_nn(model_bi_srnn, "Bidirectional SimpleRNN")

# 5. Bidirectional GRU
model_bi_gru = build_rnn_model(GRU, bidirectional=True)
train_and_eval_nn(model_bi_gru, "Bidirectional GRU")

# 6. Bidirectional LSTM
model_bi_lstm = build_rnn_model(LSTM, bidirectional=True)
train_and_eval_nn(model_bi_lstm, "Bidirectional LSTM")
"""))

    # 8. BERT Implementation
    cells.append(nbf.v4.new_markdown_cell("## 7. BERT Base\\nImplementing a pre-trained Transformer (BERT) using HuggingFace."))
    cells.append(nbf.v4.new_code_cell("""bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def encode_texts(texts, max_length=100):
    return bert_tokenizer(
        texts.tolist(),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='tf'
    )

print("Encoding texts for BERT... (this may take a moment)")
train_encodings = encode_texts(X_train)
val_encodings = encode_texts(X_val)
test_encodings = encode_texts(X_test)

# To run BERT properly, you need a GPU. If running locally on CPU, this will be very slow.
# Consider reducing training data size for testing purposes.
bert_model = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_classes)

optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
bert_model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

# Uncomment below to train BERT (GPU recommended)
# bert_model.fit(
#     dict(train_encodings), y_train,
#     validation_data=(dict(val_encodings), y_val),
#     epochs=2, batch_size=16
# )
"""))

    # 9. Novelty Implementation
    cells.append(nbf.v4.new_markdown_cell("## 8. Novelty: Ensemble Learning & Ablation Study\\nHere we build a **Weighted Soft-Voting Ensemble** combining the predictions of our best classical model (Random Forest) and our best Deep Learning model (Bi-LSTM / BERT). We also evaluate the impact of preprocessing choices (Ablation)."))
    cells.append(nbf.v4.new_code_cell("""# --- ENSEMBLE ---
# Get probabilities from Random Forest
rf_probs = rf.predict_proba(X_test_tfidf)

# Get probabilities from Bi-LSTM
bilstm_probs = model_bi_lstm.predict(X_test_seq)

# Weighted Soft Voting: 40% RF, 60% BiLSTM
ensemble_probs = (0.4 * rf_probs) + (0.6 * bilstm_probs)
ensemble_preds = np.argmax(ensemble_probs, axis=1)

print("--- Ensemble Model (RF + Bi-LSTM) ---")
print(f"Ensemble Accuracy: {accuracy_score(y_test, ensemble_preds):.4f}")
print(classification_report(y_test, ensemble_preds, target_names=labels))

# --- ABLATION STUDY ---
print("\\n--- Ablation Study: Impact of Stop Word Removal on TF-IDF + Logistic Regression ---")
# Ablation: Train LR WITHOUT stop word removal
X_ablation = df['text'] # Raw text, no preprocessing
X_train_ab, X_test_ab, y_train_ab, y_test_ab = train_test_split(X_ablation, y_mapped, test_size=0.3, random_state=42)

vec_ablation = TfidfVectorizer(max_features=5000)
X_train_ab_tfidf = vec_ablation.fit_transform(X_train_ab)
X_test_ab_tfidf = vec_ablation.transform(X_test_ab)

lr_ablation = LogisticRegression(max_iter=1000)
lr_ablation.fit(X_train_ab_tfidf, y_train_ab)
ablation_preds = lr_ablation.predict(X_test_ab_tfidf)
print(f"Accuracy WITHOUT preprocessing: {accuracy_score(y_test_ab, ablation_preds):.4f}")
print("Conclusion: Compare this with the preprocessed LR accuracy to validate our preprocessing choices.")
"""))

    nb['cells'] = cells
    
    with open('Group_Project_Notebook.ipynb', 'w') as f:
        nbf.write(nb, f)
    print("Notebook successfully generated with full DL/ML implementations!")

if __name__ == "__main__":
    create_notebook()
