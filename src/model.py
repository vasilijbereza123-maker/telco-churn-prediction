import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

def train_model(X_train, y_train, C=1.0):
    """Обучает логистическую регрессию с заданным C."""
    model = LogisticRegression(solver='liblinear', C=C, random_state=1)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_val, y_val):
    """Оценивает модель и возвращает метрики + вероятности."""
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_val, y_pred),
        'precision': precision_score(y_val, y_pred),
        'recall': recall_score(y_val, y_pred),
        'f1': f1_score(y_val, y_pred),
        'roc_auc': roc_auc_score(y_val, y_pred_proba)
    }
    return metrics, y_pred_proba

def cross_validate_model(X, y, C_values, cv=5):
    """Выполняет стратифицированную кросс-валидацию для списка значений C."""
    from sklearn.model_selection import StratifiedKFold
    best_C = None
    best_score = -np.inf
    cv_results = {}

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=1)

    for C in C_values:
        model = LogisticRegression(solver='liblinear', C=C, random_state=1)
        scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')
        mean_score = float(scores.mean())
        cv_results[C] = mean_score
        if mean_score > best_score:
            best_score = mean_score
            best_C = C

    return best_C, best_score, cv_results

def save_model(model, dv, path):
    """Сохраняет модель и DictVectorizer в файл."""
    with open(path, 'wb') as f:
        pickle.dump((dv, model), f)

def load_model(path):
    """Загружает модель и DictVectorizer из файла."""
    with open(path, 'rb') as f:
        dv, model = pickle.load(f)
    return dv, model