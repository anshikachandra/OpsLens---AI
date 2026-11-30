
import pandas as pd
from itertools import product

# Technical incident descriptions
categories = {
    "Network": [
        "Office WiFi connection keeps disconnecting",
        "VPN connection is not working",
        "Internet connection is extremely slow",
        "Network server cannot be reached"
    ],
    "Database": [
        "Database server is not responding",
        "Customer records cannot be retrieved",
        "Database connection keeps failing",
        "SQL query is returning an error"
    ],
    "Authentication": [
        "User is unable to log in",
        "Password reset is not working",
        "Login page rejects valid credentials",
        "Account authentication keeps failing"
    ],
    "UI": [
        "Application page layout is broken",
        "Submit button is not responding",
        "Dashboard is displaying incorrectly",
        "Page elements are overlapping"
    ]
}

# Incident priority descriptions
priorities = {
    "P1": [
        "affecting all users and stopping the service",
        "causing a complete system outage",
        "blocking critical business operations",
        "requiring immediate attention"
    ],
    "P2": [
        "affecting several users and important functions",
        "causing major service disruption",
        "interrupting an important business process",
        "requiring urgent investigation"
    ],
    "P3": [
        "affecting a small number of users",
        "causing a partial service problem",
        "having a temporary workaround",
        "requiring normal support attention"
    ],
    "P4": [
        "causing a minor inconvenience",
        "affecting a non-critical feature",
        "having a simple workaround available",
        "requiring low priority attention"
    ]
}

contexts = [
    "The issue was reported this morning.",
    "The problem started after the latest update.",
    "The support team received a user complaint.",
    "The issue is still occurring during normal use."
]

# Generate labelled incident records
records = []

for category, priority, issue, severity, context in product(
    categories.keys(),
    priorities.keys(),
    range(4),
    range(4),
    contexts
):
    description = (
        categories[category][issue]
        + ". "
        + priorities[priority][severity]
        + ". "
        + context
    )

    records.append({
        "Incident Description": description,
        "Category": category,
        "Priority": priority
    })

# Save the dataset
df = pd.DataFrame(records)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("data/incidents.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(df))
print("\nFirst five records:")
print(df.head())

print("\nCategory distribution:")
print(df["Category"].value_counts())

print("\nPriority distribution:")
print(df["Priority"].value_counts())
