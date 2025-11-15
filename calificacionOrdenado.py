import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 1) Cargar el archivo (cambia el nombre si tu archivo tiene otro)
df = pd.read_csv('heart_failure_clinical_records_dataset.csv')

# Revisar primeras filas
print("Primeras filas del dataset:")
print(df.head())
print("\nResumen de columnas:")
print(df.info())
print("\nEstadísticos descriptivos:")
print(df.describe())

# 2) Preparar X y y
target_col = 'DEATH_EVENT'
if target_col not in df.columns:
    raise ValueError(f"No encontré la columna objetivo '{target_col}' en el archivo. Revisa el nombre de la columna.")

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_num = imputer.fit_transform(X_train[numeric_cols])
X_train_num = scaler.fit_transform(X_train_num)

X_test_num = imputer.transform(X_test[numeric_cols])
X_test_num = scaler.transform(X_test_num)

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    'KNN': KNeighborsClassifier(),
    'SVC': SVC(probability=True, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(random_state=42)
}

# 2) Aplicar distintos algoritmos y elegir el mejor (usamos AUC media por CV como criterio)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
for name, model in models.items():
    try:
        scores = cross_val_score(model, X_train_num, y_train, cv=cv, scoring='roc_auc')
        mean_auc = scores.mean()
    except Exception as e:
        mean_auc = np.nan
    results.append((name, mean_auc))
    print(f"{name} - ROC AUC CV: {mean_auc:.4f}")

results_df = pd.DataFrame(results, columns=['model', 'mean_cv_roc_auc']).sort_values(by='mean_cv_roc_auc', ascending=False)
print("\nRanking de modelos por ROC AUC promedio (CV):")
print(results_df)

best_model_name = results_df.iloc[0]['model']
best_model = models[best_model_name]
print(f"\nMejor modelo: {best_model_name}")

best_model.fit(X_train_num, y_train)

# 3) Generar la matriz de confusión sobre el conjunto de prueba
y_pred = best_model.predict(X_test_num)
y_proba = best_model.predict_proba(X_test_num)[:, 1] if hasattr(best_model, "predict_proba") else None

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
print(f"\nMétricas en Test - Accuracy: {acc:.4f}, F1: {f1:.4f}, ROC AUC: {roc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)
print("\nMatriz de confusión (filas=verdadero, columnas=predicho):")
print(cm)

plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest')
plt.title('Matriz de confusión (Test)')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['No muerte (0)', 'Muerte (1)'])
plt.yticks(tick_marks, ['No muerte (0)', 'Muerte (1)'])
plt.xlabel('Predicción')
plt.ylabel('Verdadero')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=12, color='white')
plt.tight_layout()
plt.show()

# 4) Agregar un data table con la data del archivo ya clasificada por el modelo
X_test_reset = X_test.reset_index(drop=True)
pred_df = X_test_reset.copy()
pred_df['true_DEATH_EVENT'] = y_test.reset_index(drop=True)
pred_df['predicted_DEATH_EVENT'] = y_pred
if y_proba is not None:
    pred_df['pred_proba_DEATH'] = y_proba

print("\nTabla (test) con predicciones (primeras filas):")
print(pred_df.head())

pred_df.to_csv('predictions_test_table.csv', index=False)
print("\nLa tabla de predicciones (test) ha sido guardada como 'predictions_test_table.csv'.")

# 5) Filtrar ese data table en 2 data table nuevos (predicción positiva vs negativa)
pred_positive = pred_df[pred_df['predicted_DEATH_EVENT'] == 1].copy()
pred_negative = pred_df[pred_df['predicted_DEATH_EVENT'] == 0].copy()

print(f"\nCasos predichos como muerte (1): {len(pred_positive)} filas")
print(f"Casos predichos como no muerte (0): {len(pred_negative)} filas")

pred_positive.to_csv('predicted_positive.csv', index=False)
pred_negative.to_csv('predicted_negative.csv', index=False)
print("Archivos guardados: 'predicted_positive.csv' y 'predicted_negative.csv'.")

# 6) Visualización de distribución en función a la variable 'anaemia' (anaemia)
if 'anaemia' in df.columns:
    anaemia_groups = df.groupby('anaemia')
    plt.figure(figsize=(6,4))
    data_to_plot = [group['age'].values for _, group in anaemia_groups]
    plt.boxplot(data_to_plot, labels=['No anaemia (0)', 'Anaemia (1)'])
    plt.title('Distribución de edad por Anaemia')
    plt.ylabel('Edad')
    plt.show()

    rate = df.groupby('anaemia')[target_col].mean()
    counts = df['anaemia'].value_counts().sort_index()
    plt.figure(figsize=(6,4))
    plt.bar(rate.index.astype(str), rate.values)
    plt.title('Tasa de DEATH_EVENT por Anaemia (promedio)')
    plt.xlabel('Anaemia (0=no, 1=sí)')
    plt.ylabel('Proporción de muertes (DEATH_EVENT)')
    plt.xticks([0,1])
    plt.show()
else:
    print("La columna 'anaemia' no está en el dataset; omito la visualización por anaemia.")

# 7) Visualización de dispersión (x = age, y = time)
if 'age' in df.columns and 'time' in df.columns:
    plt.figure(figsize=(7,5))
    df_0 = df[df[target_col]==0]
    df_1 = df[df[target_col]==1]
    plt.scatter(df_0['age'], df_0['time'], marker='o', label='No muerte (0)')
    plt.scatter(df_1['age'], df_1['time'], marker='x', label='Muerte (1)')
    plt.xlabel('Edad')
    plt.ylabel('Tiempo (días)')
    plt.title('Dispersión: Edad vs Tiempo (coloreado por DEATH_EVENT real)')
    plt.legend()
    plt.tight_layout()
    plt.show()
else:
    print("Faltan columnas 'age' o 'time' para la dispersión.")