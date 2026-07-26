"""Basic sanity tests for the housing price pipeline (run automatically by CI)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from generate_data import generate_housing_data
from train import encode_and_split, handle_missing_and_outliers


def test_data_generation_shape():
    df = generate_housing_data(n=200)
    assert df.shape[0] == 200
    assert df.shape[1] >= 15, "Expect 15+ features as per project spec"
    assert "price" in df.columns


def test_no_missing_after_cleaning():
    df = generate_housing_data(n=200)
    df_clean = handle_missing_and_outliers(df)
    assert df_clean.isna().sum().sum() == 0


def test_encode_and_split_shapes():
    df = generate_housing_data(n=200)
    df_clean = handle_missing_and_outliers(df)
    X_train, X_test, y_train, y_test, feature_names, scaler = encode_and_split(df_clean)
    assert X_train.shape[0] == len(y_train)
    assert X_test.shape[0] == len(y_test)
    assert X_train.shape[1] == X_test.shape[1]
    # scaled features should be roughly zero-mean
    assert abs(np.mean(X_train)) < 1.0


def test_price_is_positive():
    df = generate_housing_data(n=200)
    assert (df["price"] > 0).all()
