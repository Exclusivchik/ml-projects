# Santander Customer Transaction Prediction

Jupyter Notebook для решения задачи бинарной классификации из соревнования Kaggle **Santander Customer Transaction Prediction**.

Цель проекта — предсказать вероятность того, что клиент совершит целевую транзакцию. Основная метрика качества — **ROC-AUC**.

## Что реализовано

В ноутбуке выполнены:

1. загрузка данных через `kagglehub`;
2. разведочный анализ данных (EDA);
3. анализ распределения классов, признаков и корреляций;
4. сравнение обучающей и тестовой выборок;
5. обучение Logistic Regression, LightGBM, CatBoost и Random Forest;
6. блендинг нескольких моделей;
7. стекинг с XGBoost в роли метамодели;
8. выбор лучшей модели по OOF ROC-AUC;
9. формирование файлов для отправки на Kaggle.

## Данные

Используются файлы соревнования:

- `train.csv` — обучающая выборка;
- `test.csv` — тестовая выборка;
- `sample_submission.csv` — шаблон отправки.

Основные столбцы:

- `ID_code` — идентификатор объекта;
- `target` — бинарная целевая переменная;
- `var_0`–`var_199` — 200 числовых признаков.

Характеристики данных:

- 200 000 объектов в обучающей выборке;
- 200 000 объектов в тестовой выборке;
- около 10% объектов положительного класса;
- пропущенные значения отсутствуют;
- константные признаки отсутствуют.

## Модели

В проекте используются:

- Logistic Regression;
- LightGBM;
- CatBoost;
- Random Forest;
- XGBoost;
- blending;
- stacking.

Обучение ансамблей проводится с использованием пятифолдовой кросс-валидации.

## Результаты

| Модель | OOF ROC-AUC |
|---|---:|
| Logistic Regression | 0.859494 |
| LightGBM baseline | 0.893313 |
| Blend: Logistic Regression + LightGBM | 0.894680 |
| Random Forest | 0.8465 |
| LightGBM | 0.8955 |
| Mean blend | 0.895172 |
| Weighted blend | 0.895533 |
| XGBoost stacking | 0.880015 |
| **CatBoost** | **0.897415** |

Лучший результат показал **CatBoost** с OOF ROC-AUC **0.897415**.

Результат на private leaderboard:

- score: **0.89601**;
- место: **5161 из 8753**.

## Требования

Для запуска понадобятся Python, Jupyter и основные библиотеки для анализа данных и машинного обучения:

```bash
pip install jupyterlab kagglehub numpy pandas matplotlib seaborn \
    scikit-learn lightgbm catboost xgboost
```

## Настройка Kaggle

Необходимо иметь аккаунт Kaggle и принять правила соревнования.

Авторизация выполняется через `kagglehub`:

```python
import kagglehub

kagglehub.login()
```

Загрузка данных:

```python
path = kagglehub.competition_download(
    "santander-customer-transaction-prediction"
)
```

## Запуск

Создайте виртуальное окружение и установите зависимости:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install jupyterlab kagglehub numpy pandas matplotlib seaborn \
    scikit-learn lightgbm catboost xgboost
jupyter lab
```

Для Windows:

```powershell
.venv\Scripts\activate
```

После запуска Jupyter откройте `notebook.ipynb` и выполните ячейки сверху вниз.

## Выходные файлы

Ноутбук формирует файлы с предсказаниями:

```text
submissions/
├── blending_lr_lgb_baseline.csv
├── submission_stacking.csv
└── submission_best_ensemble.csv
```

Основной файл для отправки на Kaggle:

```text
submissions/submission_best_ensemble.csv
```

## Структура проекта

```text
.
├── notebook.ipynb
├── README.md
└── submissions/
    ├── blending_lr_lgb_baseline.csv
    ├── submission_stacking.csv
    └── submission_best_ensemble.csv
```

## Итог

Проект демонстрирует полный цикл решения задачи бинарной классификации: от анализа данных и базовых моделей до блендинга и стекинга. Лучшее качество в проведённых экспериментах показал CatBoost.
