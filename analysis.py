"""
analysis.py
------------
Takes the simulated CRM dataset (data/crm_deals.csv) and:
1. Cleans / profiles it
2. Engineers new behavioral features (response speed category, followup category)
3. Aggregates by rep to compare performance
4. Calculates correlations between behavior and deal outcomes
"""

import sqlite3
import pandas as pd

DATA_PATH = "data/crm_deals.csv"


# ==================================================================
# PANDAS SECTION
# ==================================================================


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
# Same dataset, same core questions - expressed as SQL instead of pandas.
# Uses SQLite (Python's built-in SQL engine, no install needed) to load
# the CSV into an in-memory database, then runs plain SQL queries against it,
# the same way you'd query a real company database.

def get_sql_connection(path=DATA_PATH):
    """Load the CRM CSV into an in-memory SQLite database and return the connection."""
    df = pd.read_csv(path)
    conn = sqlite3.connect(":memory:")
    df.to_sql("deals", conn, index=False, if_exists="replace")
    return conn


def run_query(conn, query):
    """Run a SQL query against the connection and return the result as a DataFrame."""
    return pd.read_sql_query(query, conn)


def sql_response_speed_preview(conn, limit=10):
    """SQL version of the response_speed_category feature - built with CASE WHEN."""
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
    """SQL version of rep_performance_summary() - GROUP BY + aggregate functions."""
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
    """SQL version of behavior_segment_summary() - GROUP BY on a CASE WHEN category."""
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


def sql_validate_data(conn):
    """
    Data validation using SQL WHERE rules.
    Flags rows that break basic business logic - e.g. negative response
    times, negative follow-up counts, or a close time of zero or less.
    These would be impossible in a real CRM, so any row matching these
    rules signals a data quality problem.
    """
    query = """
        SELECT deal_id, rep_name, first_response_time_hours, num_followups, time_to_close_days,
            CASE
                WHEN first_response_time_hours < 0 THEN 'Negative response time'
                WHEN num_followups < 0 THEN 'Negative follow-up count'
                WHEN time_to_close_days <= 0 THEN 'Close time is zero or negative'
                ELSE 'Unknown issue'
            END AS validation_issue
        FROM deals
        WHERE first_response_time_hours < 0
           OR num_followups < 0
           OR time_to_close_days <= 0;
    """
    return run_query(conn, query)


def sql_generate_insight_narrative(conn):
    """
    Pulls the key numbers via SQL, then formats them into a plain-English
    summary. SQL calculates the values - the sentence itself is built in
    Python, since SQL can return numbers/text but can't construct prose.
    """
    fast_vs_slow_query = """
        SELECT
            CASE
                WHEN first_response_time_hours <= 6 THEN 'Fast'
                ELSE 'Slow'
            END AS speed_group,
            ROUND(AVG(CASE WHEN deal_outcome = 'Won' THEN 1.0 ELSE 0.0 END) * 100, 1) AS win_rate_pct
        FROM deals
        WHERE first_response_time_hours <= 6 OR first_response_time_hours > 24
        GROUP BY speed_group;
    """
    result = run_query(conn, fast_vs_slow_query)

    fast_row = result[result["speed_group"] == "Fast"]
    slow_row = result[result["speed_group"] == "Slow"]

    if fast_row.empty or slow_row.empty:
        return "Not enough data to generate an insight narrative."

    fast_rate = fast_row["win_rate_pct"].values[0]
    slow_rate = slow_row["win_rate_pct"].values[0]

    narrative = (
        f"Reps who respond to first emails within 6 hours win {fast_rate}% of deals, "
        f"compared to only {slow_rate}% for reps who take over 24 hours to respond. "
        f"Faster response time is the single biggest behavior linked to winning deals."
    )
    return narrative


# ==================================================================
# MAIN - runs both the pandas and SQL analysis when this file is executed directly
# ==================================================================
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

    print("\n--- Data Validation Check via SQL WHERE Rules ---")
    validation_issues = sql_validate_data(conn)
    if validation_issues.empty:
        print("No validation issues found - all rows pass business rules.")
    else:
        print(validation_issues)

    print("\n--- Auto-Generated Insight Narrative (SQL + Python) ---")
    print(sql_generate_insight_narrative(conn))

    conn.close()