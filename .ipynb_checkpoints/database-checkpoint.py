import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# ============================
# 1. Cargar dataset de Delhi
# ============================
df = pd.read_csv("data/delhi.csv")

print("Dataset cargado:", df.shape)

# ============================
# 2. Preparar variables
# ============================
X = df[["co", "no", "no2", "o3", "so2", "pm10", "nh3"]]
y = df["pm2_5"]

# División entrenamiento/prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================
# 3. Entrenar modelo predictivo
# ============================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Modelo entrenado correctamente")

# ============================
# 4. Generar predicciones
# ============================
df["pm2_5_pred"] = model.predict(X)

print("Predicciones generadas")

# ============================
# 5. Guardar en SQLite
# ============================

# Crear base de datos local
conn = sqlite3.connect("air_quality_delhi.db")

# Guardar tabla con datos + predicción
df.to_sql("predicciones_delhi", conn, if_exists="replace", index=False)

conn.close()

print("Base de datos creada correctamente")
print("Archivo: air_quality_delhi.db")
print("Tabla: predicciones_delhi")