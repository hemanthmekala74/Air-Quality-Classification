# Air Quality Classification (EDA + ML + Streamlit)

Predicts air quality (Good / Moderate / Poor / Hazardous) from weather, pollutant and location data.

## Project layout
```
air_quality_project/
├── app.py              # Streamlit app (5 pages)
├── train_model.py      # CV comparison, tuning, saves best model
├── utils.py            # data loading, split, model zoo, metrics
├── requirements.txt
├── data/updated_pollution_dataset.csv
└── models/             # best_model.joblib + metrics.json (created by train_model.py)
```

## Run it
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py        # optional: re-trains and re-saves the model
streamlit run app.py
```

## App pages
1. **Overview** – shape, missing/duplicates, summary stats, class balance, data-quality notes
2. **EDA** – distributions, class comparison boxplots, correlations, scatter explorer, outliers
3. **Train a Model** – pick algorithm / test size / seed; see metrics, confusion matrix, feature importance
4. **Model Comparison** – 5-fold CV across 5 algorithms + hold-out results
5. **Predict** – sliders for single prediction with probabilities, plus batch CSV prediction

## Method
- Stratified 80/20 split; scaling lives inside sklearn Pipelines (no leakage)
- Metrics: accuracy and **macro-F1** (classes are imbalanced: 40/30/20/10 %)
- Final model chosen on **cross-validation** score, not the test set
