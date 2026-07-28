"""
generate_data.py
-----------------
Generates a SIMULATED B2B sales CRM dataset

realistic behavioral relationships:
- Reps who respond faster to emails -> higher chance of winning + faster closes
- Reps who send more follow-ups -> higher chance of winning
- Some randomness is added so it isn't a "perfect" pattern (like real life)

Output: data/crm_deals.csv
"""

import pandas as pd
import numpy as np
import random

# Make results repeatable every time we run this script
np.random.seed(42)
random.seed(42)

NUM_DEALS = 300

# ---- Step 1: Create 10 sales reps, each with a hidden "tendency" ----
rep_names = [
    "Aarav", "Meera", "Rohan", "Fatima", "Kabir",
    "Sana", "Vikram", "Layla", "Arjun", "Noor"
]

reps = []
for rep_id, name in enumerate(rep_names, start=1):
    reps.append({
        "rep_id": rep_id,
        "rep_name": name,
        # Some reps naturally reply fast (low avg), some are slow (high avg)
        "avg_response_speed": np.random.uniform(1, 48),   # hours
        "avg_followups": np.random.uniform(1, 6),         # count
    })

stages = ["Lead", "Qualified", "Proposal", "Negotiation", "Closed Won", "Closed Lost"]

rows = []

for deal_id in range(1, NUM_DEALS + 1):
    rep = random.choice(reps)

    # First response time: centered around the rep's personal tendency,
    # with some random noise so it's not identical every time
    first_response_time_hours = max(0.5, np.random.normal(
        loc=rep["avg_response_speed"], scale=5
    ))

    # Number of follow-up emails sent, centered around rep's tendency
    num_followups = max(0, int(np.random.normal(
        loc=rep["avg_followups"], scale=1.5
    )))

    # ---- Bake in the realistic relationship ----
    # Faster response + more follow-ups => higher win probability
    # We build a "score" and convert it into a win probability
    speed_score = max(0, (48 - first_response_time_hours) / 48)   # 0 to 1, higher = faster
    followup_score = min(num_followups / 6, 1)                    # 0 to 1, higher = more followups

    win_probability = 0.15 + (0.5 * speed_score) + (0.3 * followup_score)
    win_probability = min(max(win_probability, 0.05), 0.95)  # keep it between 5% and 95%

    outcome = "Closed Won" if random.random() < win_probability else "Closed Lost"

    # Time to close: faster responders & more follow-ups tend to close quicker,
    # again with random noise mixed in
    base_days = 60 - (30 * speed_score) - (10 * followup_score)
    time_to_close_days = max(3, np.random.normal(loc=base_days, scale=8))

    # If deal was lost, it may still "linger" a while before being marked lost
    if outcome == "Closed Lost":
        time_to_close_days += np.random.uniform(0, 15)

    # Randomly assign a stage the deal reached before this outcome
    # (mostly relevant for open deals, but here everything is closed for simplicity)
    final_stage = outcome

    rows.append({
        "deal_id": deal_id,
        "rep_id": rep["rep_id"],
        "rep_name": rep["rep_name"],
        "first_response_time_hours": round(first_response_time_hours, 1),
        "num_followups": num_followups,
        "stage": final_stage,
        "deal_outcome": "Won" if outcome == "Closed Won" else "Lost",
        "time_to_close_days": round(time_to_close_days, 1),
    })

df = pd.DataFrame(rows)

# Save to CSV
output_path = "data/crm_deals.csv"
df.to_csv(output_path, index=False)

print(f"✅ Generated {len(df)} simulated deals.")
print(f"✅ Saved to: {output_path}")
print("\nPreview:")
print(df.head(10))