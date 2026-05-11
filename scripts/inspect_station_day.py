from __future__ import annotations

import pandas as pd


def main() -> None:
    df = pd.read_csv("datasets/station_day.csv")
    print("shape:", df.shape)
    print("columns:", df.columns.tolist())
    print(df[["StationId", "Date", "PM2.5", "AQI"]].head())
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    print("date range:", df["Date"].min(), "->", df["Date"].max())
    top = (
        df.groupby("StationId")["PM2.5"]
        .apply(lambda s: s.notna().sum())
        .sort_values(ascending=False)
        .head(15)
    )
    print("\nTop stations by non-null PM2.5 count:")
    print(top.to_string())


if __name__ == "__main__":
    main()

