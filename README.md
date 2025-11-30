# Time Series Forecasting Platform

Платформа для прогнозирования временных рядов на основе машинного обучения с использованием ансамблевых методов и веб-интерфейса для визуализации результатов.

## Архитектура проекта

### Общая схема системы

```mermaid
flowchart TB
    Browser[Browser HTMX] --> FastAPI[FastAPI Endpoints]
    FastAPI --> ForecastService[Forecasting Service]
    FastAPI --> DataService[Data Service]
    DataService --> CSV[CSV/Parquet Files]
    ForecastService --> DataService
    ForecastService --> Forecaster[Time Series Forecaster]
    Forecaster --> Stacking[Stacking Ensemble]
    Stacking --> RF[Random Forest]
    Stacking --> GB[Gradient Boosting]
    Stacking --> SVR[Support Vector Regressor]
    Stacking --> KNN[K-Nearest Neighbors]
    Stacking --> Meta[Meta Model Ridge]
    Meta --> Prediction[Final Prediction]
    Prediction --> Plotly[Plotly Visualization]
    Plotly --> Browser
```

### Процесс создания прогноза

```mermaid
sequenceDiagram
    participant User as Пользователь
    participant Browser as HTMX Frontend
    participant API as FastAPI
    participant FS as ForecastingService
    participant DS as DataService
    participant Model as ML Pipeline
    
    User->>Browser: Выбирает фильтры и параметры
    Browser->>API: POST /forecast
    API->>FS: create_forecast()
    FS->>DS: get_time_series()
    DS->>DS: Фильтрация и агрегация данных
    DS-->>FS: Временной ряд
    
    alt Модель существует
        FS->>Model: load_model()
        Model-->>FS: Загруженная модель
    else Модель не существует
        FS->>Model: fit(time_series)
        Model->>Model: Feature Engineering
        Model->>Model: Cross-Validation
        Model->>Model: Train Base Models
        Model->>Model: Train Meta Model
        Model-->>FS: Обученная модель
        FS->>Model: save_model()
    end
    
    FS->>Model: predict(horizon)
    Model-->>FS: Прогноз
    FS->>Model: evaluate()
    Model-->>FS: Метрики
    FS-->>API: Результаты прогноза
    API->>API: make_plot()
    API-->>Browser: HTML + График
    Browser-->>User: Отображение результатов
```

### Архитектура стекинга

```mermaid
graph TB
    subgraph Input["Входные данные"]
        TS[Временной ряд]
    end
    
    subgraph FE["Feature Engineering"]
        TS --> Lags[Лаги 7 дней]
        TS --> Stats[Статистики]
        TS --> Trends[Тренды]
        TS --> Quantiles[Квартили]
    end
    
    subgraph CV["Time Series Cross-Validation"]
        Lags --> Split[TimeSeriesSplit]
        Stats --> Split
        Trends --> Split
        Quantiles --> Split
        Split --> F1[Fold 1]
        Split --> F2[Fold 2]
        Split --> F3[Fold 3]
        Split --> F4[Fold 4]
        Split --> F5[Fold 5]
    end
    
    subgraph Base["Базовые модели Level 0"]
        F1 --> RF1[Random Forest]
        F2 --> RF2[Random Forest]
        F3 --> RF3[Random Forest]
        
        F1 --> GB1[Gradient Boosting]
        F2 --> GB2[Gradient Boosting]
        F3 --> GB3[Gradient Boosting]
        
        F1 --> SVR1[SVR]
        F2 --> SVR2[SVR]
        F3 --> SVR3[SVR]
        
        F1 --> KNN1[KNN]
        F2 --> KNN2[KNN]
        F3 --> KNN3[KNN]
    end
    
    subgraph Meta["Мета-модель Level 1"]
        RF1 --> Ridge[Ridge Regression]
        RF2 --> Ridge
        RF3 --> Ridge
        GB1 --> Ridge
        GB2 --> Ridge
        GB3 --> Ridge
        SVR1 --> Ridge
        SVR2 --> Ridge
        SVR3 --> Ridge
        KNN1 --> Ridge
        KNN2 --> Ridge
        KNN3 --> Ridge
    end
    
    Ridge --> Output[Финальный прогноз]
    
    style Input fill:#e1f5ff
    style FE fill:#fff3cd
    style CV fill:#d4edda
    style Base fill:#f8d7da
    style Meta fill:#d1ecf1
    style Output fill:#c3e6cb
```

### Диаграмма классов

```mermaid
classDiagram
    class DataService {
        -DataFrame data
        -str data_path
        +__init__(data_path)
        +get_time_series(filters) pd.Series
        +get_available_dimensions() dict
        -_load_data() None
    }
    
    class ForecastingService {
        -DataService data_service
        -Path models_dir
        +__init__(data_service, models_dir)
        +create_forecast(filters, horizon, ...) dict
        -_model_exists() bool
    }
    
    class TimeSeriesForecaster {
        -TimeSeriesStacking stacking_model
        -StandardScaler scaler
        -int n_lags
        -float meta_model_alpha
        +__init__(meta_model_alpha, models_dir)
        +fit(time_series, n_lags) dict
        +predict(time_series, horizon) ndarray
        +evaluate(time_series, test_size) dict
        +create_features(time_series, n_lags) tuple
        +save_model() dict
        +load_model() dict
    }
    
    class TimeSeriesStacking {
        +dict base_models
        -MyLinearRegression meta_model
        -int n_splits
        -float meta_model_alpha
        +__init__(meta_model_alpha, n_splits)
        +fit(X, y) TimeSeriesStacking
        +predict(X) ndarray
        +get_meta_weights() dict
        -_get_cv_predictions(X, y) ndarray
    }
    
    class MyLinearRegression {
        -float alpha
        -ndarray coef_
        -float intercept_
        +__init__(alpha)
        +fit(X, y) MyLinearRegression
        +predict(X) ndarray
        +score(X, y) float
    }

    class RandomForestRegressor {
        <<sklearn>>
        +fit(X, y)
        +predict(X)
        +get_params()
    }

    class GradientBoostingRegressor {
        <<sklearn>>
        +fit(X, y)
        +predict(X)
        +get_params()
    }

    class SVR {
        <<sklearn>>
        +fit(X, y)
        +predict(X)
        +get_params()
    }

    class KNeighborsRegressor {
        <<sklearn>>
        +fit(X, y)
        +predict(X)
        +get_params()
    }
    
    class APIRouter {
        <<FastAPI>>
        +get_root(request)
        +create_forecast(request, params)
    }
    
    ForecastingService --> DataService : uses
    ForecastingService --> TimeSeriesForecaster : creates
    TimeSeriesForecaster --> TimeSeriesStacking : contains
    TimeSeriesStacking --> MyLinearRegression : uses as meta
    TimeSeriesStacking --> RandomForestRegressor : base model
    TimeSeriesStacking --> GradientBoostingRegressor : base model
    TimeSeriesStacking --> SVR : base model
    TimeSeriesStacking --> KNeighborsRegressor : base model
    APIRouter --> ForecastingService : calls
    APIRouter --> DataService : calls
```

### Поток данных при обучении

```mermaid
flowchart LR
    subgraph Data["Подготовка данных"]
        A[Исходный ряд] --> B[Создание признаков]
        B --> C[Нормализация StandardScaler]
    end
    
    subgraph Training["Обучение"]
        C --> D[TimeSeriesSplit]
        D --> E1[Fold 1]
        D --> E2[Fold 2]
        D --> E3[Fold 3]
        
        E1 --> F1[Train RF, GB, SVR, KNN]
        E2 --> F2[Train RF, GB, SVR, KNN]
        E3 --> F3[Train RF, GB, SVR, KNN]
        
        F1 --> G[Собрать CV предсказания]
        F2 --> G
        F3 --> G
        
        G --> H[Обучить метамодель]
        H --> I[Переобучить базовые модели на всех данных]
    end
    
    subgraph Save["Сохранение"]
        I --> J[Сохранить модели]
        C --> K[Сохранить скейлер]
        J --> L[model_stacking.joblib]
        K --> M[model_scaler.joblib]
    end
    
    style Data fill:#e3f2fd
    style Training fill:#fff3e0
    style Save fill:#e8f5e9
```

### Поток данных при предсказании

```mermaid
flowchart TD
    A[Последние n_lags значений] --> B[Создание признаков]
    B --> C[Нормализация]
    C --> D[Предсказание базовыми моделями]
    
    D --> E1[RF prediction]
    D --> E2[GB prediction]
    D --> E3[SVR prediction]
    D --> E4[KNN prediction]
    
    E1 --> F[Meta Model]
    E2 --> F
    E3 --> F
    E4 --> F
    
    F --> G[Финальное предсказание t+1]
    G --> H{Еще нужны предсказания?}
    
    H -->|Да| I[Сдвинуть окно]
    I --> J[Добавить новое предсказание]
    J --> B
    
    H -->|Нет| K[Вернуть массив предсказаний]
    
    style A fill:#bbdefb
    style G fill:#c8e6c9
    style K fill:#fff9c4
```

## Технологический стек

### Backend
- **Python 3.12** - основной язык разработки
- **FastAPI** - современный веб-фреймворк с асинхронной поддержкой
- **Uvicorn** - ASGI сервер для запуска приложения
- **Pydantic** - валидация данных и настроек

### Machine Learning
- **scikit-learn** - базовые ML алгоритмы и препроцессинг
  - Random Forest Regressor - ансамбль решающих деревьев
  - Gradient Boosting Regressor - градиентный бустинг
  - Support Vector Regressor - метод опорных векторов
  - K-Nearest Neighbors - метод ближайших соседей
- **NumPy** - численные вычисления и операции с массивами
- **Pandas** - обработка и анализ временных рядов
- **joblib** - сериализация моделей

### Frontend
- **Jinja2** - шаблонизатор для генерации HTML
- **HTMX** - динамическое обновление интерфейса без перезагрузки страницы
- **Plotly.js** - интерактивная визуализация графиков

### Data Management
- **Pandas** - чтение и обработка данных из CSV/Parquet
- **StandardScaler** - нормализация признаков

## Ключевые особенности

### Feature Engineering
Система автоматически создает следующие признаки из временного ряда:
- Лаги (последние N значений)
- Среднее значение окна
- Стандартное отклонение (волатильность)
- Минимум и максимум в окне
- Тренд (разница между последним и первым значением)
- Краткосрочный тренд (последние 3 дня)
- Квартили (25% и 75%)
- Количество положительных и отрицательных изменений

### Stacking Ensemble
Двухуровневая архитектура:
1. **Level 0** - базовые модели обучаются на кросс-валидационных фолдах
2. **Level 1** - мета-модель (Ridge Regression) комбинирует предсказания базовых моделей

### Time Series Cross-Validation
Используется `TimeSeriesSplit` для корректной валидации на временных рядах без утечки данных из будущего.

## Установка и запуск

### Требования
- Python 3.12+
- Poetry (менеджер зависимостей)

### Установка зависимостей
```bash
poetry install
```

### Запуск приложения
```bash
poetry run python run.py
```

Приложение будет доступно по адресу: `http://localhost:1234`

## Структура проекта

```
.
├── src/
│   ├── api/
│   │   └── endpoints.py          # API endpoints
│   ├── models/
│   │   ├── base/
│   │   │   ├── linear_regression.py    # Ridge Regression
│   │   │   └── stacking_ensemble.py    # Stacking алгоритм
│   │   └── forecasters/
│   │       └── time_series_forecaster.py
│   ├── services/
│   │   ├── data_service.py       # Работа с данными
│   │   └── forecasting_service.py # Оркестрация прогнозирования
│   ├── templates/                # HTML шаблоны
│   ├── utils/
│   │   └── plot_util.py          # Визуализация
│   └── settings.py               # Конфигурация
├── data/                         # Датасеты
├── trained_models/               # Сохраненные модели
├── static/                       # Статические файлы
└── run.py                        # Точка входа
```

## API Endpoints

### GET `/`
Главная страница с формой для создания прогноза

### POST `/forecast`
Создание прогноза с параметрами:
- `dimension_filters` - фильтры по измерениям (бренд, сегмент, категория и т.д.)
- `forecast_horizon` - горизонт прогнозирования (дни)
- `n_lags` - количество лагов для feature engineering
- `test_size` - размер тестовой выборки
- `meta_model_alpha` - коэффициент регуляризации мета-модели
- `force_retrain` - флаг для принудительного переобучения

## Метрики качества

Система вычисляет следующие метрики:
- **MAE** (Mean Absolute Error) - средняя абсолютная ошибка
- **RMSE** (Root Mean Squared Error) - корень из средней квадратичной ошибки
- **R²** (Coefficient of Determination) - коэффициент детерминации
- **MAPE** (Mean Absolute Percentage Error) - средняя абсолютная процентная ошибка

## Логирование

Система использует стандартный модуль `logging` для вывода информации:
- Загрузка данных и моделей
- Процесс обучения
- Генерация прогнозов
- Метрики качества
- Ошибки и предупреждения

Логи выводятся в консоль в формате:
```
YYYY-MM-DD HH:MM:SS - module_name - LEVEL - message
```

## Кеширование моделей

Обученные модели автоматически сохраняются в директорию `trained_models/`:
- `model_stacking.joblib` - ансамблевая модель
- `model_scaler.joblib` - нормализатор признаков
- `model_metadata.joblib` - метаданные модели

При повторном запросе модель загружается из кеша, что существенно ускоряет генерацию прогноза.

## Производительность

- Обучение модели: от 5 до 30 секунд в зависимости от размера данных
- Генерация прогноза: менее 1 секунды
- Поддержка параллельного обучения Random Forest (n_jobs=-1)

## Масштабируемость

Система разработана с учетом модульности и может быть расширена:
- Добавление новых базовых моделей в стекинг
- Интеграция дополнительных источников данных
- Расширение набора признаков
- Добавление новых метрик качества
- Интеграция с внешними хранилищами (БД, S3)