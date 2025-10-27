import sys
sys.path.append('src')

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from src.preprocess import load_data, preprocess
from src.model import train_model, evaluate_model, cross_validate_model, save_model

# 1. Загрузка и препроцессинг
df = load_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df = preprocess(df)
print("Форма датасета:", df.shape)
print("Распределение целевой переменной:")
print(df['churn'].value_counts())

# 2. Разделение
df_train_full, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_train_full, test_size=0.25, random_state=11)

y_train = df_train['churn'].values
y_val = df_val['churn'].values

del df_train['churn'], df_val['churn']

# 3. Векторизация
categorical = df_train.select_dtypes(include=['object']).columns.tolist()
numerical = df_train.select_dtypes(include=['number']).columns.tolist()

train_dicts = df_train[categorical + numerical].to_dict(orient='records')
val_dicts = df_val[categorical + numerical].to_dict(orient='records')

dv = DictVectorizer(sparse=False)
X_train = dv.fit_transform(train_dicts)
X_val = dv.transform(val_dicts)

# 4. Кросс-валидация
X_full_train = np.vstack([X_train, X_val])
y_full_train = np.concatenate([y_train, y_val])

C_values = [0.01, 0.1, 1, 10, 100]
best_C, best_score, cv_results = cross_validate_model(X_full_train, y_full_train, C_values, cv=5)

print("\nРезультаты кросс-валидации (ROC-AUC):")
for C, score in cv_results.items():
    print(f"  C={C}: {score:.4f}")
print(f"\nЛучший C: {best_C} (ROC-AUC: {best_score:.4f})")

# 5. Обучение финальной модели
final_model = train_model(X_full_train, y_full_train, C=best_C)
metrics, y_pred_proba = evaluate_model(final_model, X_val, y_val)

print("\nМетрики на валидации:")
for k, v in metrics.items():
    print(f"{k}: {v:.3f}")

# 6. Сохранение
save_model(final_model, dv, 'model_churn.bin')
print("\n✅ Модель успешно сохранена в model_churn.bin")