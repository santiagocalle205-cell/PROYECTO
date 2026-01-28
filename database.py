import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/delhi.csv")

print("Dataset cargado:", df.shape)


X = df[["co", "no", "no2", "o3", "so2", "pm10", "nh3"]]
y = df["pm2_5"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Modelo entrenado correctamente")


df["pm2_5_pred"] = model.predict(X)

print("Predicciones generadas")




conn = sqlite3.connect("air_quality_delhi.db")


df.to_sql("predicciones_delhi", conn, if_exists="replace", index=False)

conn.close()

print("Base de datos creada correctamente")
print("Archivo: air_quality_delhi.db")
print("Tabla: predicciones_delhi")


conn = sqlite3.connect("air_quality_delhi.db")
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM predicciones_delhi")
print("Filas guardadas en SQLite:", cursor.fetchone()[0])

conn.close()