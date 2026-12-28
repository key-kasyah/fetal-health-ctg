import json

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from project import ARTIFACTS, CLASSES, FEATURES, TARGET, clean_data, read_data


def main():
    raw = read_data()
    data = clean_data(raw)
    train, test = train_test_split(
        data, test_size=0.2, stratify=data[TARGET], random_state=42
    )
    x_train, x_test = train[list(FEATURES)], test[list(FEATURES)]
    y_train, y_test = train[TARGET], test[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=1
        ),
    }
    validation = {}
    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1_macro")
        validation[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
    winner = max(validation, key=lambda name: validation[name]["mean"])

    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        results[name] = {
            "cv": validation[name],
            "accuracy": accuracy_score(y_test, predictions),
            "report": classification_report(
                y_test, predictions, labels=list(CLASSES), target_names=list(CLASSES.values()),
                output_dict=True, zero_division=0,
            ),
            "matrix": confusion_matrix(y_test, predictions, labels=list(CLASSES)).tolist(),
        }

    examples = {}
    for code, label in CLASSES.items():
        index = y_test[y_test == code].index[0]
        examples[label] = x_test.loc[index].to_dict()

    metadata = {
        "winner": winner,
        "raw_rows": len(raw),
        "clean_rows": len(data),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_support": {CLASSES[code]: int((y_test == code).sum()) for code in CLASSES},
        "models": results,
        "examples": examples,
        "ranges": pd.DataFrame({"min": x_train.min(), "max": x_train.max()}).to_dict("index"),
        "sklearn_version": sklearn.__version__,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(models[winner], ARTIFACTS / "model.joblib", compress=3)
    (ARTIFACTS / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Model tersimpan: {winner}")
    for name, result in results.items():
        print(
            f"{name}: CV macro F1 {result['cv']['mean']:.4f}, "
            f"akurasi uji {result['accuracy']:.4f}, macro F1 uji {result['report']['macro avg']['f1-score']:.4f}"
        )


if __name__ == "__main__":
    main()
