# Прогнозирование оттока клиентов телеком-оператора

## Описание
Пет-проект по машинному обучению: предсказание оттока клиентов (churn) с помощью **логистической регрессии**.  
Включает:
- анализ данных,
- обработку пропусков и категориальных признаков,
- one-hot encoding,
- оценку модели через **accuracy, precision, recall, F1, ROC-AUC**,
- анализ важности признаков.

## Данные
- **Файл**: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Источник**: [IBM Telco Customer Churn Dataset](https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113)
- **Размер**: ~7,000 клиентов
- **Целевая переменная**: `Churn` (`Yes`/`No`)
- **Признаки**: демография, услуги, тип контракта, способ оплаты и др.

## Установка
```bash
git clone https://github.com/vasilijbereza123-maker/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt