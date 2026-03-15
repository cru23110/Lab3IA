import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf
from tensorflow import keras
from sklearn.datasets import load_digits, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, r2_score

# Carpeta de resultados
out = "resultados_lab03"
if not os.path.exists(out): os.makedirs(out)

# --- EJERCICIO 1: DÍGITOS ---
print("Entrenando Clasificador de Dígitos...")
digits = load_digits()
X1 = digits.data / 16.0  # Normalización
y1 = digits.target
X_train1, X_test1, y_train1, y_test1 = train_test_split(X1, y1, test_size=0.2, random_state=42)

model1 = keras.Sequential([
    keras.layers.Dense(32, activation='relu', input_shape=(64,)),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model1.fit(X_train1, y_train1, epochs=30, verbose=0)

# Matriz de Confusión
y_pred1 = np.argmax(model1.predict(X_test1), axis=1)
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test1, y_pred1), annot=True, cmap='Blues')
plt.title("Matriz de Confusión: Dígitos")
plt.savefig(f"{out}/matriz_digitos.png")
plt.close()

# --- EJERCICIO 2: REGRESIÓN ---
print("Entrenando Regresión de Precios...")
housing = fetch_california_housing()
scaler = StandardScaler()
X2 = scaler.fit_transform(housing.data)
y2 = housing.target
X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y2, test_size=0.2, random_state=42)

model2 = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(X2.shape[1],)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1) # Salida lineal para regresión
])

model2.compile(optimizer='adam', loss='mse', metrics=['mae'])
model2.fit(X_train2, y_train2, epochs=50, batch_size=32, verbose=0)

# Gráfica de Predicciones vs Reales
y_pred2 = model2.predict(X_test2).flatten()
plt.figure(figsize=(8,6))
plt.scatter(y_test2, y_pred2, alpha=0.3)
plt.plot([y_test2.min(), y_test2.max()], [y_test2.min(), y_test2.max()], 'r--')
plt.xlabel("Valores Reales"); plt.ylabel("Predicciones")
plt.title("Predicciones vs Valores Reales (California Housing)")
plt.savefig(f"{out}/regresion_precios.png")
plt.close()

print(f"Proceso terminado. Gráficas guardadas en: {out}")