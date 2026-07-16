import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# ======================================================
# 1. Загрузка и предварительная обработка данных
# ======================================================

df = pd.read_csv("daily_min.csv")
df.columns = ["Date", "Temperature"]

# Очистка данных
df["Temperature"] = df["Temperature"].astype(str).str.replace("?", "", regex=False)
df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")

# Удаление пропусков
df.dropna(inplace=True)

# Преобразование столбца с датой
df["Date"] = pd.to_datetime(df["Date"])

# ======================================================
# 2. Формирование признаков временного ряда
# ======================================================

# Признаки времени
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfYear"] = df["Date"].dt.dayofyear

# Признаки временного ряда
df["Lag1"] = df["Temperature"].shift(1)
df["Lag2"] = df["Temperature"].shift(2)

df["RollingMean7"] = df["Temperature"].rolling(window=7).mean()
df["RollingStd7"] = df["Temperature"].rolling(window=7).std()

# Удаление строк с NaN после формирования признаков
df.dropna(inplace=True)

# ======================================================
# 3. Подготовка данных для обучения моделей
# ======================================================

features = [
    "Temperature",
    "Lag1",
    "Lag2",
    "RollingMean7",
    "RollingStd7",
    "DayOfYear"
]

X = df[features]

# Масштабирование признаков
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Предполагаемая доля аномалий
ANOMALY_RATE = 0.02

# ======================================================
# 4. Реализация алгоритма Isolation Forest
# ======================================================

start = time.perf_counter()

isolation_forest = IsolationForest(
    n_estimators=100,
    contamination=ANOMALY_RATE,
    random_state=42
)

df["IsolationForest"] = isolation_forest.fit_predict(X_scaled)

iso_time = time.perf_counter() - start

print("\nКоличество аномалий (Isolation Forest):")
print(df["IsolationForest"].value_counts())

# ======================================================
# 5. Реализация алгоритма One-Class SVM
# ======================================================

start = time.perf_counter()

one_class_svm = OneClassSVM(
    kernel="rbf",
    gamma="scale",
    nu=ANOMALY_RATE
)

df["OneClassSVM"] = one_class_svm.fit_predict(X_scaled)

svm_time = time.perf_counter() - start

print("\nКоличество аномалий (One-Class SVM):")
print(df["OneClassSVM"].value_counts())

# ======================================================
# 6. Сравнение результатов моделей
# ======================================================

print("\n==============================")
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("==============================")

print("Isolation Forest")
print(f"Время работы: {iso_time:.6f} сек")
print(f"Количество аномалий: {(df['IsolationForest'] == -1).sum()}")

print()

print("One-Class SVM")
print(f"Время работы: {svm_time:.6f} сек")
print(f"Количество аномалий: {(df['OneClassSVM'] == -1).sum()}")

# Таблица результатов
results = pd.DataFrame({
    "Модель": ["Isolation Forest", "One-Class SVM"],
    "Количество аномалий": [
        (df["IsolationForest"] == -1).sum(),
        (df["OneClassSVM"] == -1).sum()
    ],
    "Время работы (сек)": [
        round(iso_time, 6),
        round(svm_time, 6)
    ]
})

print("\nСводная таблица результатов:")
print(results)

# Сохранение результатов
results.to_csv("results.csv", index=False, encoding="utf-8-sig")

# ======================================================
# 7. Анализ совпадений результатов
# ======================================================

iso_set = set(df.index[df["IsolationForest"] == -1])
svm_set = set(df.index[df["OneClassSVM"] == -1])

common = iso_set & svm_set
only_iso = iso_set - svm_set
only_svm = svm_set - iso_set

print("\nСовпадение результатов моделей")
print(f"Аномалии, найденные обеими моделями: {len(common)}")
print(f"Только Isolation Forest: {len(only_iso)}")
print(f"Только One-Class SVM: {len(only_svm)}")

# ======================================================
# 8. Визуализация результатов
# ======================================================

plt.figure(figsize=(16, 6))

plt.plot(
    df["Date"],
    df["Temperature"],
    color="gray",
    linewidth=1,
    label="Температура"
)

iso = df[df["IsolationForest"] == -1]

plt.scatter(
    iso["Date"],
    iso["Temperature"],
    color="red",
    s=40,
    label="Isolation Forest"
)

svm = df[df["OneClassSVM"] == -1]

plt.scatter(
    svm["Date"],
    svm["Temperature"],
    color="green",
    marker="x",
    s=45,
    label="One-Class SVM"
)

plt.title("Сравнение результатов обнаружения аномалий")
plt.xlabel("Дата")
plt.ylabel("Температура, °C")
plt.legend()
plt.grid(True)

plt.show()