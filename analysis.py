"""
analysis.py
------------
Takes the simulated CRM dataset (data/crm_deals.csv) and:
1. Cleans / profiles it
2. Engineers new behavioral features (response speed category, followup category)
3. Aggregates by rep to compare performance
4. Calculates correlations between behavior and deal outcomes

This is the "data engineering" core of the project.
Run directly with: python analysis.py
(app.py imports functions from here for the dashboard)
"""

import pandas as pd

DATA_PATH = "data/crm_deals.csv"


def load_data(path=DATA_PATH):
    """Load the CRM dataset from CSV."""
    df = pd.read_csv(path)
    return df


def profile_data(df):
    """Basic data quality check - nulls, types, shape."""
    print("Shape:", df.shape)
    print("\nNulls per column:\n", df.isnull().sum())
    print("\nData types:\n", df.dtypes)
    return {
        "shape": df.shape,
        "nulls": df.isnull().sum().to_dict(),
    }


def add_features(df):
    """Feature engineering: turn raw numbers into readable behavior categories."""
    df = df.copy()

    # Response speed category
    def response_bucket(hours):
        if hours <= 6:
            return "Fast (<=6h)"
        elif hours <= 24:
            return "Medium (6-24h)"
        else:
            return "Slow (>24h)"

    df["response_speed_category"] = df["first_response_time_hours"].apply(response_bucket)

    # Follow-up category
    def followup_bucket(n):
        if n <= 1:
            return "Low (0-1)"
        elif n <= 3:
            return "Medium (2-3)"
        else:
            return "High (4+)"

    df["followup_category"] = df["num_followups"].apply(followup_bucket)

    # Convenience numeric outcome column (1 = Won, 0 = Lost) for correlation math
    df["won_flag"] = (df["deal_outcome"] == "Won").astype(int)

    return df


def rep_performance_summary(df):
    """Group by rep to compare average behavior + outcomes."""
    summary = df.groupby("rep_name").agg(
        total_deals=("deal_id", "count"),
        win_rate_pct=("won_flag", lambda x: round(x.mean() * 100, 1)),
        avg_response_time_hours=("first_response_time_hours", lambda x: round(x.mean(), 1)),
        avg_followups=("num_followups", lambda x: round(x.mean(), 1)),
        avg_time_to_close_days=("time_to_close_days", lambda x: round(x.mean(), 1)),
    ).sort_values("win_rate_pct", ascending=False)
    return summary.reset_index()


def behavior_segment_summary(df, category_col):
    """Compare win rate + close speed across a behavior category (fast/medium/slow etc.)."""
    summary = df.groupby(category_col).agg(
        total_deals=("deal_id", "count"),
        win_rate_pct=("won_flag", lambda x: round(x.mean() * 100, 1)),
        avg_time_to_close_days=("time_to_close_days", lambda x: round(x.mean(), 1)),
    ).reset_index()
    return summary


def key_correlations(df):
    """Return the core correlations the problem statement is asking us to find."""
    corr_response_vs_close = df["first_response_time_hours"].corr(df["time_to_close_days"])
    corr_response_vs_win = df["first_response_time_hours"].corr(df["won_flag"])
    corr_followups_vs_win = df["num_followups"].corr(df["won_flag"])

    return {
        "response_time_vs_time_to_close": round(corr_response_vs_close, 3),
        "response_time_vs_win": round(corr_response_vs_win, 3),
        "followups_vs_win": round(corr_followups_vs_win, 3),
    }


if __name__ == "__main__":
    df = load_data()
    profile_data(df)
    df = add_features(df)

    print("\n--- Rep Performance Summary ---")
    print(rep_performance_summary(df))

    print("\n--- Response Speed vs Outcome ---")
    print(behavior_segment_summary(df, "response_speed_category"))

    print("\n--- Follow-up Volume vs Outcome ---")
    print(behavior_segment_summary(df, "followup_category"))

    print("\n--- Key Correlations ---")
    print(key_correlations(df))