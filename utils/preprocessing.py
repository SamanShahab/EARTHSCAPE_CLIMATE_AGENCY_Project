import pandas as pd
import numpy as np

def get_data_quality(df):
    total = len(df)
    missing = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()
    missing_pct = round((missing / (total * len(df.columns))) * 100, 2)
    dup_pct = round((duplicates / total) * 100, 2)
    valid_pct = round(100 - missing_pct - dup_pct, 2)
    return {
        'rows': total,
        'columns': len(df.columns),
        'missing_pct': missing_pct,
        'duplicates_pct': dup_pct,
        'valid_pct': max(0, valid_pct),
        'score': max(0, round(valid_pct, 1))
    }

def clean_dataset(df):
    original_rows = len(df)
    df = df.drop_duplicates()
    removed_dups = original_rows - len(df)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = df[numeric_cols].isnull().sum().sum()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    missing_after = df[numeric_cols].isnull().sum().sum()

    outliers_removed = 0
    for col in numeric_cols:
        mean, std = df[col].mean(), df[col].std()
        before = len(df)
        df = df[abs(df[col] - mean) <= 4 * std]
        outliers_removed += before - len(df)

    report = {
        'original_rows': original_rows,
        'final_rows': len(df),
        'duplicates_removed': removed_dups,
        'missing_filled': int(missing_before - missing_after),
        'outliers_removed': outliers_removed,
        'quality_score': round((len(df) / original_rows) * 100, 1)
    }
    return df, report
