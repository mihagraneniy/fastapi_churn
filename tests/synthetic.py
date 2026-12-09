"""Небольшой синтетический churn датасет с фиксированным seed для повторяемых тестов."""

import numpy as np
import pandas as pd

from app.ml.dataset import FEATURES, TARGET

SYNTHETIC_ROWS = 400


def make_synthetic_dataset(n_rows: int = SYNTHETIC_ROWS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = pd.DataFrame(
        {
            "monthly_fee": rng.choice([9.99, 19.99, 49.99], n_rows),
            "usage_hours": rng.uniform(0, 50, n_rows).round(2),
            "support_requests": rng.integers(0, 5, n_rows),
            "account_age_months": rng.integers(1, 40, n_rows),
            "failed_payments": rng.integers(0, 3, n_rows),
            "region": rng.choice(["europe", "america", "asia", "africa"], n_rows),
            "device_type": rng.choice(["mobile", "desktop", "tablet"], n_rows),
            "payment_method": rng.choice(["card", "paypal", "crypto"], n_rows),
            "autopay_enabled": rng.integers(0, 2, n_rows),
        }
    )

    # Простое правило: проблемы с оплатой и обращения повышают риск ухода,
    # стаж, активность и автоплатёж — снижают
    risk = (
        1.2 * df["failed_payments"]
        + 0.5 * df["support_requests"]
        - 0.06 * df["account_age_months"]
        - 0.04 * df["usage_hours"]
        - 1.0 * df["autopay_enabled"]
        + rng.normal(0, 0.5, n_rows)
    )
    df[TARGET] = (risk > np.quantile(risk, 0.75)).astype(int)

    return df[FEATURES + [TARGET]]
