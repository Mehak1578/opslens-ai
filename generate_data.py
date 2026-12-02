"""Step 1 - Create a synthetic historical incident dataset (data/incidents.csv).
To use a REAL dataset instead, put your CSV at data/incidents.csv with the columns:
title (optional), description, category, priority  - then run `python train.py`."""
import os
import numpy as np
import pandas as pd

ISSUES = {
    "Network": [
        "VPN connection keeps dropping", "unable to ping the gateway",
        "DNS resolution failing for internal hosts", "packet loss between office and data center",
        "wifi access point unreachable", "firewall blocking outbound traffic",
        "load balancer timing out", "high latency on the WAN link",
        "switch port flapping", "SSL handshake timeout to the proxy",
        "router not forwarding traffic", "cannot reach server over the network",
    ],
    "Database": [
        "query timing out on the orders table", "connection pool exhausted",
        "deadlock detected during checkout", "replication lag on the read replica",
        "disk full on the database server", "slow query causing high CPU on PostgreSQL",
        "MySQL service crashed", "migration failed with constraint violation",
        "nightly backup job failed", "missing index causing full table scan",
        "database connection refused", "transaction rollback errors in SQL",
    ],
    "Auth": [
        "login fails with invalid credentials", "SSO redirect loop after sign in",
        "password reset email not received", "MFA code rejected",
        "account locked after failed attempts", "OAuth token expired unexpectedly",
        "LDAP authentication failing", "session expires immediately after login",
        "permission denied for the admin role", "JWT signature invalid error",
        "user unauthorized to access resource", "single sign on not working",
    ],
    "UI": [
        "submit button not responding on checkout page", "page layout broken on mobile",
        "dropdown menu overlapping text", "dashboard charts not rendering",
        "form validation message not displayed", "images not loading on homepage",
        "CSS misaligned in Safari", "modal window does not close",
        "table pagination shows wrong page", "dark mode text unreadable",
        "navigation bar disappears on scroll", "button color wrong on settings page",
    ],
}

# words that appear across categories, so the problem is not trivially separable
SHARED = ["timeout", "error 500", "failed request", "intermittent errors", "unexpected behaviour"]

IMPACT = {
    "P1": ["All users are affected.", "Production is completely down.",
           "Company-wide outage, customers cannot transact.", "Critical: revenue impacted, urgent fix needed."],
    "P2": ["Many users in one region are affected.", "Major feature degraded for a whole department.",
           "Intermittent failures for a large group of users.", "High impact, needs fixing today."],
    "P3": ["A few users are affected.", "Workaround is available.",
           "Single team impacted, moderate impact.", "Not blocking but needs attention this week."],
    "P4": ["Cosmetic issue, very low impact.", "Minor inconvenience, no urgency.",
           "Single user request, can wait.", "Nice to have fix, low priority."],
}
PRIORITY_WEIGHTS = {  # category -> weights for P1..P4 (DB/Network lean more critical)
    "Network": [0.25, 0.35, 0.28, 0.12], "Database": [0.35, 0.33, 0.22, 0.10],
    "Auth": [0.22, 0.33, 0.30, 0.15], "UI": [0.05, 0.20, 0.35, 0.40],
}
HOSTS = ["prod-web-01", "app-server-03", "db-cluster-02", "gateway-01", "payments-api", "crm-portal", "hr-system"]
WHEN = ["since this morning", "since last night", "for the last 2 hours", "after the latest deployment", "since yesterday"]

VAGUE = ["system not working properly", "getting an error while using the application",
         "service is slow and unresponsive", "something is broken since the update"]
PRIOS = ["P1", "P2", "P3", "P4"]


def generate(n=1600, seed=42, path="data/incidents.csv"):
    rng = np.random.default_rng(seed)
    pick = lambda items: items[rng.integers(len(items))]
    rows = []
    for _ in range(n):
        cat = pick(list(ISSUES))
        pri = PRIOS[rng.choice(4, p=PRIORITY_WEIGHTS[cat])]
        issue = pick(VAGUE) if rng.random() < 0.12 else pick(ISSUES[cat])  # vague tickets
        title = issue[0].upper() + issue[1:]
        parts = [f"{title} on {pick(HOSTS)} {pick(WHEN)}.", pick(IMPACT[pri])]
        if rng.random() < 0.3:
            parts.insert(1, f"Seeing {pick(SHARED)}.")
        if rng.random() < 0.06:   # label noise: human inconsistency in priority
            pri = PRIOS[int(np.clip(int(pri[1]) - 1 + pick([-1, 1]), 0, 3))]
        if rng.random() < 0.03:   # label noise on category
            cat = pick(list(ISSUES))
        rows.append({"title": title, "description": " ".join(parts), "category": cat, "priority": pri})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    df = generate()
    print(df.shape)
    print(df["category"].value_counts(), "\n", df["priority"].value_counts())
