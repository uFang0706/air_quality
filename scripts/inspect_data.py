from __future__ import annotations

import pandas as pd


def main() -> None:
    df = pd.read_csv("datasets/city_day.csv")
    print("shape:", df.shape)
    print("columns:", df.columns.tolist())
    print(df[["City", "Date", "PM2.5", "AQI"]].head())
    vc = (
        df.groupby("City")["PM2.5"]
        .apply(lambda s: s.notna().sum())
        .sort_values(ascending=False)
        .head(15)
    )
    print("\nTop cities by non-null PM2.5 count:")
    print(vc.to_string())


if __name__ == "__main__":
    main()

