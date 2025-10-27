import pandas as pd
import numpy as np

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def preprocess(df: pd.DataFrame):
    df = df.copy()
    
    # Приведение имён колонок к нижнему регистру
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    
    # Обработка TotalCharges
    df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
    df['totalcharges'] = df['totalcharges'].fillna(0)
    
    # Преобразование категориальных признаков (все object, кроме churn)
    string_cols = df.select_dtypes(include=['object']).columns.drop('churn')
    for col in string_cols:
        df[col] = df[col].astype(str).str.lower().str.replace(' ', '_')
    
    # Обработка целевой переменной: регистронезависимо
    df['churn'] = df['churn'].astype(str).str.lower().str.strip()
    df['churn'] = (df['churn'] == 'yes').astype(int)
    
    return df