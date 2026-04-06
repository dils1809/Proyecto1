# ============================================================
# PROYECTO: Detección de Ciberacoso en Redes Sociales
# main.py — Ejecuta todo el pipeline en orden
# ============================================================

import os
import runpy

# Crear carpeta de outputs
os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  ETAPA 1: Carga y Análisis Exploratorio")
print("="*55)
runpy.run_path("proyecto.py")

print("\n" + "="*55)
print("  ETAPA 2: Limpieza y Preprocesamiento NLP")
print("="*55)
runpy.run_path("limpieza.py")

print("\n" + "="*55)
print("  ETAPA 3: Vectorización y Modelos")
print("="*55)
runpy.run_path("modelos.py")

print("\n" + "="*55)
print("  PIPELINE COMPLETO FINALIZADO")
print("  Outputs guardados en la carpeta: outputs/")
print("="*55)