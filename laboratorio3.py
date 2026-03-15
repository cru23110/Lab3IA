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

out = "resultados_lab03"
if not os.path.exists(out): os.makedirs(out)

# --- EJERCICIO 1: DÍGITOS ---
print("Entrenando Clasificador de Dígitos...")
digits = load_digits()
X1 = digits.data / 16.0 
y1 = digits.target
X_train1, X_test1, y_train1, y_test1 = train_test_split(X1, y1, test_size=0.2, random_state=42)

model1 = keras.Sequential([
    keras.layers.Dense(32, activation='relu', input_shape=(64,)),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model1.fit(X_train1, y_train1, epochs=30, verbose=0)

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
    keras.layers.Dense(1)
])

model2.compile(optimizer='adam', loss='mse', metrics=['mae'])
model2.fit(X_train2, y_train2, epochs=50, batch_size=32, verbose=0)

y_pred2 = model2.predict(X_test2).flatten()
plt.figure(figsize=(8,6))
plt.scatter(y_test2, y_pred2, alpha=0.3)
plt.plot([y_test2.min(), y_test2.max()], [y_test2.min(), y_test2.max()], 'r--')
plt.xlabel("Valores Reales"); plt.ylabel("Predicciones")
plt.title("Predicciones vs Valores Reales (California Housing)")
plt.savefig(f"{out}/regresion_precios.png")
plt.close()

# 1. Función para graficar ejemplos de dígitos (Ejercicio 1)
def plot_samples(indices, title, filename):
    plt.figure(figsize=(12, 3))
    for i, idx in enumerate(indices[:5]):
        plt.subplot(1, 5, i+1)
        plt.imshow(X_test1[idx].reshape(8,8) * 16, cmap='gray')
        plt.title(f"Real: {y_test1[idx]}\nPred: {y_pred1[idx]}", 
                  color='green' if y_test1[idx] == y_pred1[idx] else 'red')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"{out}/{filename}")

correctos = np.where(y_pred1 == y_test1)[0]
errores = np.where(y_pred1 != y_test1)[0]

plot_samples(correctos, "Bien Clasificados", "aciertos_digitos.png")
if len(errores) > 0:
    plot_samples(errores, "Mal Clasificados", "errores_digitos.png")
else:
    print("No se encontraron errores en este entrenamiento.")

# 2. Generar 3 ejemplos reales de casas para la tabla del informe (Ejercicio 2)
print("\n--- EJEMPLOS DE PREDICCIÓN (CASAS) ---")
for i in range(3):
    real = y_test2[i]
    pred = y_pred2[i]
    print(f"Observación {i+1}: Valor Real = ${real*100000:,.2f} | Predicción = ${pred*100000:,.2f}")

print(f"\nProceso terminado. Gráficas y ejemplos guardados en: {out}")