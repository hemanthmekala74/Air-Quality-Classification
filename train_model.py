"""Train, compare and save the best air-quality classifier.

Usage:  python train_model.py
Outputs: models/best_model.joblib, models/metrics.json
"""
import json

import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from utils import (
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    evaluate,
    feature_importance,
    get_models,
    load_data,
    split_data,
)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, fitted = {}, {}
    for name, model in get_models().items():
        cv_f1 = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
        )
        model.fit(X_train, y_train)
        res = evaluate(model, X_test, y_test)
        res["cv_f1_macro_mean"] = float(cv_f1.mean())
        res["cv_f1_macro_std"] = float(cv_f1.std())
        results[name], fitted[name] = res, model
        print(
            f"{name:20s} CV F1 {cv_f1.mean():.4f} +/- {cv_f1.std():.4f} | "
            f"test acc {res['accuracy']:.4f} | test macro-F1 {res['f1_macro']:.4f}"
        )

    # --- Light hyper-parameter tuning on the best untuned model ---
    best_name = max(results, key=lambda n: results[n]["cv_f1_macro_mean"])
    print(f"\nBest by CV: {best_name} -> tuning")
    grids = {
        "Random Forest": {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 12, 20],
            "clf__min_samples_leaf": [1, 2, 4],
        },
        "Gradient Boosting": {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3, 4],
        },
        "Logistic Regression": {"clf__C": [0.1, 1, 10, 100]},
        "KNN": {"clf__n_neighbors": [3, 5, 7, 11, 15]},
        "Decision Tree": {
            "clf__max_depth": [4, 6, 8, 12],
            "clf__min_samples_leaf": [1, 5, 10],
        },
    }
    search = GridSearchCV(
        get_models()[best_name],
        grids[best_name],
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    tuned_res = evaluate(tuned, X_test, y_test)
    tuned_res["cv_f1_macro_mean"] = float(search.best_score_)
    tuned_res["cv_f1_macro_std"] = 0.0
    tuned_res["best_params"] = search.best_params_
    tuned_name = f"{best_name} (tuned)"
    results[tuned_name], fitted[tuned_name] = tuned_res, tuned
    print(
        f"{tuned_name}: best params {search.best_params_} | "
        f"test acc {tuned_res['accuracy']:.4f} | macro-F1 {tuned_res['f1_macro']:.4f}"
    )

    # --- Pick final model by CV macro-F1 (not by test score, to avoid test leakage) ---
    final_name = max(results, key=lambda n: results[n]["cv_f1_macro_mean"])
    final_model = fitted[final_name]
    joblib.dump(final_model, MODEL_PATH)

    importances = feature_importance(final_model, X_test, y_test)
    payload = {
        "final_model": final_name,
        "results": results,
        "feature_importance": importances.to_dict(),
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved '{final_name}' -> {MODEL_PATH}")
    print("Top features:\n", importances.head(5).round(4).to_string())


if __name__ == "__main__":
    main()
