import polars as pl


def elapsed_days(duration: pl.Expr) -> pl.Expr:
    return duration.dt.total_microseconds() / 86_400_000_000


def feature_anchor_month(timestamp: str = "anchor_timestamp") -> pl.Expr:
    return pl.col(timestamp).dt.month().alias("anchor_month")


def feature_anchor_weekday(timestamp: str = "anchor_timestamp") -> pl.Expr:
    return pl.col(timestamp).dt.weekday().alias("anchor_weekday")


def feature_anchor_hour(timestamp: str = "anchor_timestamp") -> pl.Expr:
    return pl.col(timestamp).dt.hour().alias("anchor_hour")


def calculate_temporal_features(anchors_df: pl.DataFrame, timestamp: str = "anchor_timestamp") -> pl.DataFrame:
    return anchors_df.with_columns(
        feature_anchor_month(timestamp),
        feature_anchor_weekday(timestamp),
        feature_anchor_hour(timestamp),
    )
