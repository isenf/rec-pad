import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, confusion_matrix, roc_auc_score
)

from rec_pad import features, io, helpers, plots


def _per_class_accuracy(
    cm: pd.DataFrame,
    class_names: list
) -> dict[str, float]:
    sums = cm.sum(axis=1).to_numpy()
    diag = np.diag(cm)
    return {
        class_name: diag[i]/sums[i] if sums[i] != 0 else 0.0
        for i, class_name in enumerate(class_names)
    }


def _evaluate(
    specie: str,
    classifier_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    y_proba: np.ndarray|None,
    out_dir: str
) -> dict:
    acc = accuracy_score(y_true=y_true, y_pred=y_pred)
    f1_mac = f1_score(y_true=y_true, y_pred=y_pred, average="macro", zero_division=0)
    roc_auc = roc_auc_score(y_true, y_proba[:, 1])
    f1_wgt = f1_score(y_true=y_true, y_pred=y_pred, average="weighted", zero_division=0)
    print(f"\n{classifier_name} - {specie}")
    print(f"accuracy: {acc}")
    print(f"f1 macro: {f1_mac}")
    print(f"f1 weighted: {f1_wgt}")
    print(f"roc auc: {roc_auc}")
    print(classification_report(y_true=y_true, y_pred=y_pred, target_names=labels,
                                digits=4, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cm_df = pd.DataFrame(
        cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels]
    )
    class_acc = _per_class_accuracy(cm_df, labels)
    print("confusion matrix")
    print(cm_df)
    if out_dir is not None:
        out_dir = Path(out_dir)
        # io._make_dir(path=out_dir)
        fig = plots.plot_matrix(
            cm, row_labels=labels, col_labels=labels, title=f"Confusion Matrix - {specie}",
             x_label="Predicted class", y_label="True class"
        )
        helpers.save_and_close(fig, subdir=out_dir, file_name=f"{specie}.jpg")
    return {
        "specie": specie,
        "classifier": classifier_name,
        "accuracy": acc,
        "f1_macro": f1_mac, 
        "f1_weighted": f1_wgt,
        "roc_auc": roc_auc,
        "per_class_acc": class_acc
    }


def _models_and_params(
    seed=23
) -> dict:
    configs = [
        {
            "name": "Dummy",
            "estimator": DummyClassifier(strategy="prior", random_state=seed),
            "params": {}
        },
        {
            "name": "RandomForest",
            "estimator": Pipeline([
                ("scaler", MinMaxScaler()),
                ("model", RandomForestClassifier(random_state=seed, n_jobs=-2))
                ]),
            "params": {
                "model__n_estimators": 300,
                "model__criterion": "entropy" 
            }
        },
        {
            "name": "GradientBoosting",
            "estimator": Pipeline([
                ("scaler", MinMaxScaler()),
                ("model", GradientBoostingClassifier(random_state=seed))
            ]),
            "params": {
                "model__subsample": 0.8, 
                "model__n_estimators": 200,
                "model__max_depth": 3, 
                "model__learning_rate": 0.1
            }
        }
    ]
    return configs


def _encode_y(
    y: pd.Series|np.ndarray
) -> tuple[np.ndarray, LabelEncoder]:
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    return y_enc, le


def _prepare_species_data(
    data: dict,
    species: list[str],
    class_col: str="CLASS",
    test_size: float=0.2,
    seed:int=23
) -> dict:
    prepared = {}
    for specie in species:
        X, y = features.prepare_xy(data[specie], class_col=class_col)
        y_enc, le = _encode_y(y)
        X_train, X_test, y_train, y_test = split_data(
            X, y_enc, test_size=test_size, random_state=seed
        )
        prepared[specie] = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "labels": list(le.classes_)
        }
    return prepared


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size:float=0.2,
    random_state:int=23
):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def run_all_models_species(
    data: dict,
    species: list[str],
    out_dir: str,
    class_col: str="CLASS",
    scoring: str="f1_weighted",
    test_size: float=0.2,
    cv:int=10,
    seed: int = 23,
    tag: str="all"
) -> pd.DataFrame:
    prepared = _prepare_species_data(
        data=data, species=species, class_col=class_col, test_size=test_size,
        seed=seed
    )
    all_results = []

    for config in _models_and_params(seed=seed):
        means_species = {}
        classifier_name = config["name"]
        pipe = config["estimator"]
        params = config["params"]
        for specie in species:
            d = prepared[specie]
            fitted = clone(pipe)
            if params:
                fitted.set_params(**params)
            df_train = d["X_train"].copy()
            df_train[class_col] = d["y_train"]
            io.save_data(data=df_train, path=out_dir/"data"/tag, file_name=f"train_{specie}")
            df_test = d["X_test"].copy()
            df_test[class_col] = d["y_test"]
            io.save_data(data=df_train, path=out_dir/"data"/tag, file_name=f"test_{specie}")
            fold_scores = cross_val_score(
                fitted, d["X_train"], d["y_train"],
                cv=cv, scoring=scoring, n_jobs=-1
            )
            fitted.fit(d["X_train"], d["y_train"])
            # print(fold_scores)
            means_species[specie] = fold_scores
            y_pred = fitted.predict(d["X_test"])
            y_proba = fitted.predict_proba(d["X_test"])
            res = _evaluate(
                specie, classifier_name, d["y_test"], y_pred=y_pred, y_proba=y_proba,
                labels=d["labels"], out_dir=f"classification/{classifier_name}/{tag}"
            )
            res["feature_set"] = tag
            res["n_features"] =d["X_train"].shape[1]
            res["cv_mean"] = fold_scores.mean()
            res["cv_std"] = fold_scores.std()
            res["params"] = params
            io.save_classifier(
                estimator=fitted, out_dir=out_dir, specie=specie,
                classifier_name=classifier_name, tag=tag, labels=d["labels"], 
                metrics=res)
            all_results.append(res)
        fig = plots.boxplot_cv(means_species, f"Cross Validation - {classifier_name}")
        helpers.save_and_close(
            fig=fig, subdir=f"classification/boxplots_cv/{tag}", file_name=f"{classifier_name}.jpg"
        )   
    return pd.DataFrame(all_results)
