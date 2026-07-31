"""
analysis.py
------------
1. Cleans / profiles it
2. Engineers new behavioral features (response speed category, followup category)
3. Aggregates by rep to compare performance
4. Calculates correlations between behavior and deal outcomes
"""

import sqlite3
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


# ==================================================================
# SQL SECTION
# ==================================================================


def get_sql_connection(path=DATA_PATH):
    df = pd.read_csv(path)
    conn = sqlite3.connect(":memory:")
    df.to_sql("deals", conn, index=False, if_exists="replace")
    return conn


def run_query(conn, query):
    return pd.read_sql_query(query, conn)


def sql_response_speed_preview(conn, limit=10):
    query = f"""
        SELECT
            deal_id,
            rep_name,
            first_response_time_hours,
            CASE
                WHEN first_response_time_hours <= 6 THEN 'Fast (<=6h)'
                WHEN first_response_time_hours <= 24 THEN 'Medium (6-24h)'
                ELSE 'Slow (>24h)'
            END AS response_speed_category
        FROM deals
        LIMIT {limit};
    """
    return run_query(conn, query)


def sql_rep_performance_summary(conn):
    query = """
        SELECT
            rep_name,
            COUNT(*) AS total_deals,
            ROUND(AVG(CASE WHEN deal_outcome = 'Won' THEN 1.0 ELSE 0.0 END) * 100, 1) AS win_rate_pct,
            ROUND(AVG(first_response_time_hours), 1) AS avg_response_time_hours,
            ROUND(AVG(num_followups), 1) AS avg_followups,
            ROUND(AVG(time_to_close_days), 1) AS avg_time_to_close_days
        FROM deals
        GROUP BY rep_name
        ORDER BY win_rate_pct DESC;
    """
    return run_query(conn, query)


def sql_behavior_segment_summary(conn):
    query = """
        SELECT
            CASE
                WHEN first_response_time_hours <= 6 THEN 'Fast (<=6h)'
                WHEN first_response_time_hours <= 24 THEN 'Medium (6-24h)'
                ELSE 'Slow (>24h)'
            END AS response_speed_category,
            COUNT(*) AS total_deals,
            ROUND(AVG(CASE WHEN deal_outcome = 'Won' THEN 1.0 ELSE 0.0 END) * 100, 1) AS win_rate_pct,
            ROUND(AVG(time_to_close_days), 1) AS avg_time_to_close_days
        FROM deals
        GROUP BY response_speed_category
        ORDER BY win_rate_pct DESC;
    """
    return run_query(conn, query)


def sql_top_fastest_closes(conn, limit=5):
    """SQL version of a simple ranking query - ORDER BY + LIMIT."""
    query = f"""
        SELECT deal_id, rep_name, time_to_close_days, deal_outcome
        FROM deals
        ORDER BY time_to_close_days ASC
        LIMIT {limit};
    """
    return run_query(conn, query)

if __name__ == "__main__":
    # ---- Pandas analysis ----
    df = load_data()
    profile_data(df)
    df = add_features(df)

    print("\n=== PANDAS ANALYSIS ===")

    print("\n--- Rep Performance Summary ---")
    print(rep_performance_summary(df))

    print("\n--- Response Speed vs Outcome ---")
    print(behavior_segment_summary(df, "response_speed_category"))

    print("\n--- Follow-up Volume vs Outcome ---")
    print(behavior_segment_summary(df, "followup_category"))

    print("\n--- Key Correlations ---")
    print(key_correlations(df))

    # ---- SQL analysis (cross-validates the pandas findings above) ----
    print("\n\n=== SQL ANALYSIS (SQLite) ===")
    conn = get_sql_connection()

    print("\n--- Response Speed Category via SQL CASE WHEN ---")
    print(sql_response_speed_preview(conn))

    print("\n--- Rep Performance Summary via SQL GROUP BY ---")
    print(sql_rep_performance_summary(conn))

    print("\n--- Win Rate by Response Speed via SQL ---")
    print(sql_behavior_segment_summary(conn))

    print("\n--- Top 5 Fastest-Closing Deals via SQL ORDER BY ---")
    print(sql_top_fastest_closes(conn))

    conn.close()