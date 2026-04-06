# ============================================================
# PROYECTO: Detección de Ciberacoso en Redes Sociales
# ETAPA 2: Limpieza y Preprocesamiento NLP
# ============================================================

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
from collections import Counter
import os

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def out(f): return os.path.join(OUT_DIR, f)

nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('punkt',     quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ── 1. CARGAR DATOS ──────────────────────────────────────────
df = pd.read_csv("cyberbullying_tweets.csv")
print(f"Dataset cargado: {df.shape[0]} tweets")

# ── 2. FUNCIONES DE LIMPIEZA ─────────────────────────────────
def limpiar_tweet(texto):
    t = str(texto).lower()
    t = re.sub(r'http\S+|www\S+', '', t)
    t = re.sub(r'@\w+', '', t)
    t = re.sub(r'#\w+', '', t)
    t = re.sub(r'[^\w\s]', '', t)
    t = re.sub(r'\d+', '', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def tokenizar_lematizar(texto):
    tokens = texto.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

def pipeline(texto):
    return tokenizar_lematizar(limpiar_tweet(texto))

# ── 3. EJEMPLO ANTES Y DESPUÉS ───────────────────────────────
print("\n=== EJEMPLO DE PREPROCESAMIENTO ===")
raw = df["tweet_text"].iloc[0]
print(f"ORIGINAL : {raw[:150]}")
print(f"PROCESADO: {pipeline(raw)[:150]}")

# ── 4. APLICAR PIPELINE ──────────────────────────────────────
print("\nAplicando pipeline (puede tardar ~1 min)...")
df["tweet_clean"] = df["tweet_text"].apply(pipeline)
df = df[df["tweet_clean"].str.strip() != ''].reset_index(drop=True)
print(f"Dataset final: {df.shape[0]} tweets")

# ── 5. LONGITUD ANTES Y DESPUÉS ──────────────────────────────
df["len_original"] = df["tweet_text"].astype(str).apply(len)
df["len_limpio"]   = df["tweet_clean"].astype(str).apply(len)
print(f"\nLongitud promedio antes:  {df['len_original'].mean():.1f} caracteres")
print(f"Longitud promedio después: {df['len_limpio'].mean():.1f} caracteres")

# ── 6. PALABRAS MÁS FRECUENTES ───────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, cat in enumerate(df["cyberbullying_type"].unique()):
    palabras = ' '.join(df[df["cyberbullying_type"] == cat]["tweet_clean"]).split()
    top = Counter(palabras).most_common(10)
    w, f = zip(*top)
    axes[i].barh(w[::-1], f[::-1], color="steelblue")
    axes[i].set_title(f"Top palabras: {cat}", fontsize=11)
    axes[i].set_xlabel("Frecuencia")
plt.suptitle("Palabras más frecuentes por categoría (tras limpieza)", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(out("palabras_frecuentes.png"), dpi=150, bbox_inches='tight')
plt.close()
print("✔ Guardado: outputs/palabras_frecuentes.png")

# ── 7. GUARDAR DATASET LIMPIO ────────────────────────────────
df[["tweet_text", "tweet_clean", "cyberbullying_type"]].to_csv(out("tweets_limpios.csv"), index=False)
print("✔ Guardado: outputs/tweets_limpios.csv")
print("\n Etapa 2 completada.")