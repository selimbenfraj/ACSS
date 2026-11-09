"""Transparent rules-based fallback triage. Replace with a validated model when available."""

def classify(text: str) -> dict:
    value = text.lower()
    rules = [
        (("vpn", "login", "password", "access", "authentication", "account"), "Access request", "IT Support"),
        (("invoice", "payment", "billing", "charge", "refund"), "Billing", "Finance"),
        (("crash", "bug", "error", "exception", "not working"), "Bug report", "Product Support"),
        (("export", "download", "data request"), "Data request", "Data Operations"),
    ]
    category, team = "General inquiry", "Support"
    for keywords, label, route in rules:
        if any(word in value for word in keywords):
            category, team = label, route
            break
    critical_terms = ("outage", "cannot access", "can't access", "production down", "security breach")
    high_terms = ("urgent", "blocked", "deadline", "multiple users", "important meeting")
    priority = "Critical" if any(x in value for x in critical_terms) else "High" if any(x in value for x in high_terms) else "Medium"
    negative = any(x in value for x in ("unable", "cannot", "can't", "error", "crash", "problem", "disappointed", "urgent"))
    sentiment = "Negative" if negative else "Neutral"
    confidence = 0.55 if category == "General inquiry" else 0.72
    return {"category": category, "team": team, "priority": priority, "sentiment": sentiment, "confidence": confidence}
