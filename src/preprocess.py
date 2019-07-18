"""Preprocessing for customer purchase clustering."""

import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_prepare(filepath: str):
    df = pd.read_csv(filepath)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[numeric_cols])
    return X_scaled, df, numeric_cols, scaler
