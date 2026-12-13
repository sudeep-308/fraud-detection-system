"""
Dataset generator and preprocessing pipeline for Bank Transaction Fraud Detection.
Matches the schema and preprocessing steps described in the BAI503 ML Report:
- Categorical: merchant_category, transaction_channel, device_type, country
- Numerical: amount, balance_before, balance_after, account_age_days, hour_of_day, day_of_week
- Preprocessing: deduplication, missing value handling, stratified split,
  fit encoders/scalers on train set only, log1p + StandardScaler on numericals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CATEGORICAL_COLS = [
    "merchant_category",
    "transaction_channel",
    "device_type",
    "country",
]

NUMERICAL_COLS = [
    "log_amount",
    "balance_before",
    "balance_after",
    "balance_ratio",
    "account_age_days",
    "hour_sin",
    "hour_cos",
    "day_of_week",
]

RAW_CATEGORIES = {
    "merchant_category": [
        "Grocery",
        "Dining",
        "Utilities",
        "Fuel",
        "Healthcare",
        "Electronics",
        "Travel",
        "Gaming",
        "Luxury",
        "Crypto_Exchange",
    ],
    "transaction_channel": [
        "UPI",
        "POS",
        "Online",
        "ATM",
        "Bank_Transfer",
    ],
    "device_type": [
        "Mobile_App",
        "Web_Browser",
        "POS_Terminal",
        "ATM_Machine",
        "Unknown_Device",
    ],
    "country": ["IN", "US", "UK", "AE", "SG", "DE", "BR", "NG", "RU"],
}


def generate_synthetic_transactions(
    n_samples: int = 12000, seed: int = 42
) -> pd.DataFrame:
    """Generate a realistic imbalanced bank transaction dataset with contextual fraud patterns."""
    rng = np.random.default_rng(seed)

    merchant_probs = [0.22, 0.16, 0.14, 0.12, 0.08, 0.10, 0.07, 0.05, 0.03, 0.03]
    channel_probs = [0.35, 0.25, 0.22, 0.10, 0.08]
    country_probs = [0.62, 0.12, 0.06, 0.06, 0.05, 0.03, 0.02, 0.02, 0.02]

    merchants = rng.choice(
        RAW_CATEGORIES["merchant_category"], size=n_samples, p=merchant_probs
    )
    channels = rng.choice(
        RAW_CATEGORIES["transaction_channel"], size=n_samples, p=channel_probs
    )
    countries = rng.choice(RAW_CATEGORIES["country"], size=n_samples, p=country_probs)

    # Device correlates with channel
    devices = []
    for ch in channels:
        if ch == "UPI":
            devices.append(rng.choice(["Mobile_App", "Unknown_Device"], p=[0.96, 0.04]))
        elif ch == "POS":
            devices.append(rng.choice(["POS_Terminal", "Unknown_Device"], p=[0.97, 0.03]))
        elif ch == "ATM":
            devices.append(rng.choice(["ATM_Machine", "Unknown_Device"], p=[0.96, 0.04]))
        elif ch == "Online":
            devices.append(
                rng.choice(
                    ["Web_Browser", "Mobile_App", "Unknown_Device"],
                    p=[0.55, 0.38, 0.07],
                )
            )
        else:
            devices.append(
                rng.choice(
                    ["Web_Browser", "Mobile_App", "Unknown_Device"],
                    p=[0.50, 0.44, 0.06],
                )
            )
    devices = np.array(devices)

    # Time features
    hours = rng.integers(0, 24, size=n_samples)
    days = rng.integers(0, 7, size=n_samples)

    # Amounts depend on merchant category
    base_amounts = np.where(
        np.isin(merchants, ["Grocery", "Dining", "Fuel", "Utilities"]),
        rng.lognormal(mean=6.5, sigma=0.8, size=n_samples),
        np.where(
            np.isin(merchants, ["Electronics", "Travel", "Luxury", "Crypto_Exchange"]),
            rng.lognormal(mean=9.4, sigma=0.95, size=n_samples),
            rng.lognormal(mean=7.6, sigma=0.85, size=n_samples),
        ),
    )
    amounts = np.round(np.clip(base_amounts, 50.0, 250000.0), 2)

    account_age_days = rng.integers(7, 3650, size=n_samples)
    balance_before = np.round(
        amounts * rng.uniform(1.1, 15.0, size=n_samples) + rng.uniform(500, 25000, size=n_samples),
        2,
    )
    balance_after = np.round(np.maximum(0.0, balance_before - amounts), 2)

    # Contextual fraud probability (interactions between category, channel, device, country, time, amount)
    logit = np.full(n_samples, -6.8, dtype=np.float64)

    # High-risk contextual combinations (what TabTransformer self-attention excels at)
    logit += np.where(np.isin(merchants, ["Crypto_Exchange", "Luxury"]), 2.1, 0.0)
    logit += np.where(np.isin(merchants, ["Electronics", "Travel", "Gaming"]), 0.9, 0.0)
    logit += np.where(channels == "Online", 0.9, 0.0)
    logit += np.where(channels == "Bank_Transfer", 0.7, 0.0)
    logit += np.where(devices == "Unknown_Device", 3.2, 0.0)
    logit += np.where(np.isin(countries, ["NG", "RU", "BR"]), 2.4, 0.0)
    logit += np.where(np.isin(countries, ["US", "UK", "AE"]) & (channels == "UPI"), 3.4, 0.0)
    logit += np.where((merchants == "Crypto_Exchange") & (devices == "Unknown_Device"), 2.8, 0.0)
    logit += np.where((channels == "ATM") & ((hours <= 4) | (hours >= 23)), 2.9, 0.0)
    logit += np.where(amounts > 35000, 1.8, 0.0)
    logit += np.where(account_age_days < 60, 1.6, 0.0)
    logit += np.where((balance_after / (balance_before + 1e-6)) < 0.08, 1.7, 0.0)
    logit += np.where((hours >= 0) & (hours <= 4), 1.1, 0.0)

    # Small noise for realism
    logit += rng.normal(0.0, 0.25, size=n_samples)
    probs = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.uniform(0.0, 1.0, size=n_samples) < probs).astype(int)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{100000 + i}" for i in range(n_samples)],
            "merchant_category": merchants,
            "transaction_channel": channels,
            "device_type": devices,
            "country": countries,
            "amount": amounts,
            "balance_before": balance_before,
            "balance_after": balance_after,
            "account_age_days": account_age_days,
            "hour_of_day": hours,
            "day_of_week": days,
            "is_fraud": is_fraud,
        }
    )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering (log amount, balance ratio, cyclical time features)."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount"].astype(float))
    out["balance_ratio"] = out["balance_after"].astype(float) / (
        out["balance_before"].astype(float) + 1.0
    )
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour_of_day"].astype(float) / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour_of_day"].astype(float) / 24.0)
    return out


class TabularPreprocessor:
    """
    Fits categorical vocabularies (with <UNK> at index 0) and numerical StandardScaler
    strictly on the training split to prevent data leakage.
    """

    def __init__(self) -> None:
        self.cat_vocabs: dict[str, dict[str, int]] = {}
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        fe = engineer_features(df)
        for col in CATEGORICAL_COLS:
            unique_vals = sorted(fe[col].astype(str).unique().tolist())
            # Index 0 reserved for unseen/rare values (<UNK>)
            self.cat_vocabs[col] = {val: idx + 1 for idx, val in enumerate(unique_vals)}
        self.scaler.fit(fe[NUMERICAL_COLS].values.astype(np.float64))
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        fe = engineer_features(df)
        cat_arrays = []
        for col in CATEGORICAL_COLS:
            vocab = self.cat_vocabs[col]
            encoded = [vocab.get(str(v), 0) for v in fe[col].values]
            cat_arrays.append(encoded)
        x_cat = np.array(cat_arrays, dtype=np.int64).T  # (N, num_cat)
        x_num = self.scaler.transform(fe[NUMERICAL_COLS].values.astype(np.float64))
        return x_cat, x_num

    def get_cardinalities(self) -> list[int]:
        return [len(self.cat_vocabs[col]) + 1 for col in CATEGORICAL_COLS]


def split_dataset(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70% train / 15% validation / 15% test split."""
    df_clean = df.drop_duplicates(subset=["transaction_id"]).dropna().reset_index(drop=True)
    train_df, temp_df = train_test_split(
        df_clean, test_size=0.30, stratify=df_clean["is_fraud"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["is_fraud"], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
