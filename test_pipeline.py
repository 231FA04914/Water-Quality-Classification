
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


def test_data_loading():
    df = pd.read_csv("set6_water_quality.csv")

    assert not df.empty
    assert "water_quality" in df.columns


def test_preprocessing():
    df = pd.read_csv("set6_water_quality.csv")

    df = df.drop_duplicates()

    X = df.drop("water_quality", axis=1)
    y = df["water_quality"].map({
        "non_potable": 0,
        "potable": 1
    })

    assert not y.isnull().any()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    assert len(X_train) > 0
    assert len(X_test) > 0


def test_model_training():
    df = pd.read_csv("set6_water_quality.csv")

    df = df.drop_duplicates()

    X = df.drop("water_quality", axis=1)
    y = df["water_quality"].map({
        "non_potable": 0,
        "potable": 1
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    assert 0 <= accuracy <= 1
