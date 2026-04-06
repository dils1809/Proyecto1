# ============================================================
# PROYECTO: Detección de Ciberacoso en Redes Sociales
# ETAPA 3: Vectorización + Entrenamiento de Modelos
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import time
import nltk
import os

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def out(f): return os.path.join(OUT_DIR, f)

nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ── 1. CARGAR DATASET LIMPIO ─────────────────────────────────
df = pd.read_csv(out("tweets_limpios.csv"))
print(f"Dataset cargado: {df.shape[0]} tweets")

X = df["tweet_clean"]
y = df["cyberbullying_type"]

# ── 2. TRAIN / TEST SPLIT ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ── 3. TF-IDF ────────────────────────────────────────────────
print("\nAplicando TF-IDF...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
print(f"Matriz TF-IDF: {X_train_tfidf.shape}")

# ── 4. ENTRENAMIENTO ─────────────────────────────────────────
modelos = {
    "Naive Bayes":         MultinomialNB(alpha=0.1),
    "Regresión Logística": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

resultados = {}
for nombre, modelo in modelos.items():
    print(f"\nEntrenando {nombre}...")
    t0 = time.time()
    modelo.fit(X_train_tfidf, y_train)
    elapsed = time.time() - t0

    y_pred_train = modelo.predict(X_train_tfidf)
    y_pred_test  = modelo.predict(X_test_tfidf)

    resultados[nombre] = {
        "Accuracy Train": round(accuracy_score(y_train, y_pred_train), 4),
        "Accuracy Test":  round(accuracy_score(y_test,  y_pred_test),  4),
        "F1 Train":       round(f1_score(y_train, y_pred_train, average='weighted'), 4),
        "F1 Test":        round(f1_score(y_test,  y_pred_test,  average='weighted'), 4),
        "Tiempo (s)":     round(elapsed, 2),
        "y_pred":         y_pred_test
    }
    print(f"  Accuracy Test: {resultados[nombre]['Accuracy Test']} | "
          f"F1 Test: {resultados[nombre]['F1 Test']} | Tiempo: {elapsed:.2f}s")

# ── 5. TABLA DE MÉTRICAS ─────────────────────────────────────
cols = ["Accuracy Train", "Accuracy Test", "F1 Train", "F1 Test", "Tiempo (s)"]
tabla = pd.DataFrame({k: {c: v[c] for c in cols} for k, v in resultados.items()}).T
print("\n=== TABLA COMPARATIVA ===")
print(tabla.to_string())
tabla.to_csv(out("tabla_metricas.csv"))
print("✔ Guardado: outputs/tabla_metricas.csv")

# ── 6. MATRICES DE CONFUSIÓN ─────────────────────────────────
labels = sorted(y.unique())
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (nombre, res) in zip(axes, resultados.items()):
    cm = confusion_matrix(y_test, res["y_pred"], labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, colorbar=False, cmap="Blues", xticks_rotation=45)
    ax.set_title(nombre, fontsize=12)
plt.suptitle("Matrices de Confusión por Modelo", fontsize=14)
plt.tight_layout()
plt.savefig(out("matrices_confusion.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✔ Guardado: outputs/matrices_confusion.png")

# ── 7. MEJOR MODELO ──────────────────────────────────────────
mejor_nombre = max(resultados, key=lambda k: resultados[k]["F1 Test"])
mejor_modelo  = modelos[mejor_nombre]
y_pred_mejor  = resultados[mejor_nombre]["y_pred"]
print(f"\n Mejor modelo: {mejor_nombre}")
print(classification_report(y_test, y_pred_mejor))

# ── 8. EJEMPLOS BIEN Y MAL CLASIFICADOS ──────────────────────
df_test = X_test.reset_index(drop=True).to_frame()
df_test["real"]     = y_test.reset_index(drop=True)
df_test["predicho"] = y_pred_mejor
df_test["correcto"] = df_test["real"] == df_test["predicho"]

print("\n=== 3 TWEETS BIEN CLASIFICADOS ===")
for _, row in df_test[df_test["correcto"]].sample(3, random_state=1).iterrows():
    print(f"  Real: {row['real']} | Predicho: {row['predicho']}")
    print(f"  Tweet: {row['tweet_clean'][:100]}\n")

print("=== 3 TWEETS MAL CLASIFICADOS ===")
for _, row in df_test[~df_test["correcto"]].sample(3, random_state=1).iterrows():
    print(f"  Real: {row['real']} | Predicho: {row['predicho']}")
    print(f"  Tweet: {row['tweet_clean'][:100]}\n")

# ── 9. FUNCIÓN DE PREDICCIÓN ─────────────────────────────────
def predecir_tweet(texto):
    t = str(texto).lower()
    t = re.sub(r'http\S+|www\S+|@\w+|#\w+|[^\w\s]|\d+', '', t)
    t = re.sub(r'\s+', ' ', t).strip()
    tokens = [lemmatizer.lemmatize(w) for w in t.split()
              if w not in stop_words and len(w) > 2]
    vec = tfidf.transform([' '.join(tokens)])
    return mejor_modelo.predict(vec)[0]

print("=== PRUEBA DE predecir_tweet() ===")
for t in ["I hate people like you", "Happy birthday!", "Women should not vote"]:
    print(f"  '{t}' → {predecir_tweet(t)}")

print("\n Etapa 3 completada.")