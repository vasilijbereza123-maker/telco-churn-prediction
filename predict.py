import sys
import os
sys.path.append('src')

import pandas as pd
from src.model import load_model

def predict_churn(customer: dict, model_path: str = 'model_churn.bin') -> float:
    """
    Предсказывает вероятность оттока для одного клиента.
    
    Args:
        customer (dict): Словарь с признаками клиента (как в датасете)
        model_path (str): Путь к сохранённой модели
    
    Returns:
        float: Вероятность оттока (от 0 до 1)
    """
    dv, model = load_model(model_path)
    
    # Преобразуем словарь в вектор
    X = dv.transform([customer])
    
    # Предсказываем вероятность
    prob = model.predict_proba(X)[0, 1]
    return prob

if __name__ == '__main__':
    # Пример использования
    example_customer = {
        'customerid': '1234-ABCD',
        'gender': 'female',
        'seniorcitizen': 0,
        'partner': 'yes',
        'dependents': 'no',
        'tenure': 30,
        'phoneservice': 'yes',
        'multiplelines': 'no',
        'internetservice': 'fiber optic',
        'onlinesecurity': 'no',
        'onlinebackup': 'yes',
        'deviceprotection': 'no',
        'techsupport': 'yes',
        'streamingtv': 'yes',
        'streamingmovies': 'yes',
        'contract': 'month-to-month',
        'paperlessbilling': 'yes',
        'paymentmethod': 'electronic check',
        'monthlycharges': 70.0,
        'totalcharges': 2100.0
    }
    
    # Удаляем customerID, если он есть (он не используется в модели)
    if 'customerid' in example_customer:
        del example_customer['customerid']
    
    try:
        prob = predict_churn(example_customer)
        print(f"Вероятность оттока: {prob:.3f} ({prob*100:.1f}%)")
        if prob >= 0.5:
            print("Рекомендация: предложить лояльность или скидку.")
        else:
            print("Рекомендация: клиент стабилен.")
    except FileNotFoundError:
        print("Ошибка: модель не найдена. Сначала обучите модель в Jupyter Notebook.")