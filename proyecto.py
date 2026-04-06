# ============================================================
# PROYECTO: Detección de Ciberacoso en Redes Sociales
# ETAPA 1: Carga y Análisis Exploratorio de Datos (EDA)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def out(f): return os.path.join(OUT_DIR, f)

# ── 1. CARGA DEL DATASET ────────────────────────────────────
df = pd.read_csv("cyberbullying_tweets.csv")

print("=== PRIMERAS FILAS ===")
print(df.head())
print(f"\nFilas: {df.shape[0]}, Columnas: {df.shape[1]}")
print(f"\nColumnas: {df.columns.tolist()}")
print(f"\nTipos de datos:\n{df.dtypes}")

# ── 2. VALORES FALTANTES ─────────────────────────────────────
print("\n=== VALORES FALTANTES ===")
print(df.isnull().sum())
print("\n=== PORCENTAJE DE NULOS ===")
print((df.isnull().sum() / len(df)) * 100)

# ── 3. DISTRIBUCIÓN DE CLASES ───────────────────────────────
print("\n=== DISTRIBUCIÓN DE CATEGORÍAS ===")
print(df["cyberbullying_type"].value_counts())

order = df["cyberbullying_type"].value_counts().index
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="cyberbullying_type", order=order, palette="Set2")
plt.title("Distribución de Tipos de Ciberacoso", fontsize=14)
plt.xlabel("Categoría")
plt.ylabel("Cantidad de Tweets")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(out("distribucion_clases.png"), dpi=150)
plt.close()
print("✔ Guardado: outputs/distribucion_clases.png")

# ── 4. LONGITUD DE TWEETS ────────────────────────────────────
df["tweet_length"] = df["tweet_text"].astype(str).apply(len)
print("\n=== ESTADÍSTICAS DE LONGITUD ===")
print(df["tweet_length"].describe())

plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="cyberbullying_type", y="tweet_length", order=order, palette="Set2")
plt.title("Longitud de Tweets por Categoría", fontsize=14)
plt.xlabel("Categoría")
plt.ylabel("Longitud (caracteres)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(out("longitud_tweets.png"), dpi=150)
plt.close()
print("✔ Guardado: outputs/longitud_tweets.png")

# ── 5. EJEMPLOS POR CATEGORÍA ────────────────────────────────
print("\n=== EJEMPLOS DE TWEETS POR CATEGORÍA ===")
for cat in df["cyberbullying_type"].unique():
    ej = df[df["cyberbullying_type"] == cat]["tweet_text"].iloc[0]
    print(f"\n[{cat}]\n  → {ej[:120]}")

print("\nEtapa 1 completada.")