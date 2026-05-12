#!/usr/bin/env python3
"""
Donor Intelligence Tool — Ladybird Care Foundation
Scores lapse risk, segments donors, and drafts compassionate re-engagement emails.

Usage:
    pip install anthropic
    set ANTHROPIC_API_KEY=your_key_here
    python donor_intelligence.py

Input : donors.csv (same directory)
Output: prioritised_actions.csv (same directory)

Note: uses model claude-sonnet-4-20250514 as requested (deprecated; retiring June 2026 —
      consider migrating to claude-sonnet-4-6 when that happens).
"""

import csv
import os
import sys
from datetime import datetime, date

import anthropic

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

INPUT_FILE  = "donors.csv"
OUTPUT_FILE = "prioritised_actions.csv"
MODEL       = "claude-sonnet-4-20250514"

# Segment boundaries (inclusive upper bound of each band)
THRESHOLD_ACTIVE  = 30   # 0–30  → Active
THRESHOLD_AT_RISK = 70   # 31–70 → At Risk
                          # 71–100 → Lapsed

# Per-frequency: expected giving interval and the overdue span that maps to risk = 100
FREQUENCY_CONFIG = {
    "monthly": {"expected_days": 30,  "max_overdue": 90},   # 3 months late → max risk
    "annual":  {"expected_days": 365, "max_overdue": 365},  # 1 year late   → max risk
    "one-off": {"expected_days": 365, "max_overdue": 730},  # 2 years late  → max risk
}

REQUIRED_COLUMNS = {
    "donor_id", "name", "email",
    "last_donation_date", "total_donations",
    "donation_frequency", "donor_type",
}

# ──────────────────────────────────────────────────────────────────────────────
# RISK SCORING & SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────────

def days_since_donation(date_str: str) -> int:
    """Parse a YYYY-MM-DD date string and return how many days ago it was."""
    last_donation = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    return (date.today() - last_donation).days


def risk_score(days_since: int, frequency: str) -> int:
    """
    Return a lapse risk score from 0 (healthy) to 100 (fully lapsed).

    Score is 0 while the donor is within their expected giving window.
    It then rises linearly to 100 as they exceed the max_overdue threshold.
    """
    cfg = FREQUENCY_CONFIG.get(frequency.lower(), FREQUENCY_CONFIG["one-off"])
    overdue = days_since - cfg["expected_days"]
    if overdue <= 0:
        return 0
    return min(100, int(overdue / cfg["max_overdue"] * 100))


def segment(score: int) -> str:
    """Map a numeric risk score to a human-readable segment label."""
    if score <= THRESHOLD_ACTIVE:
        return "Active"
    if score <= THRESHOLD_AT_RISK:
        return "At Risk"
    return "Lapsed"


# ──────────────────────────────────────────────────────────────────────────────
# EMAIL GENERATION
# ──────────────────────────────────────────────────────────────────────────────

# Shared system prompt — cached so it counts only once across all API calls.
SYSTEM_PROMPT = """\
You are a compassionate communications writer for Ladybird Care Foundation, \
an Australian charity that provides peer bereavement care for families who have lost a child.

Your role is to write personalised re-engagement emails to donors who have lapsed \
or are at risk of lapsing. Every email must:

- Open with genuine warmth — never with transactional or formulaic language
- Honour the donor's history with the Foundation by name and gift level
- Gently remind them of the profound, irreplaceable difference their support makes \
to families navigating the darkest grief imaginable
- Avoid guilt, urgency, or pressure of any kind
- Feel like a heartfelt letter from a trusted friend in the community, not a fundraising pitch
- Include a soft, open invitation to reconnect — never a demand
- Be written in Australian English (honour, recognise, colour, organisation, etc.)
- Be 180–240 words — personal enough to feel real, brief enough to read in full

Do not include a subject line, a sign-off name, or square-bracket placeholders. \
Write only the body of the email.\
"""


def donor_user_prompt(donor: dict, seg: str, score: int) -> str:
    """Build the per-donor user message describing their giving history."""
    freq_labels = {
        "monthly": "a loyal monthly donor",
        "annual":  "a valued annual donor",
        "one-off": "a generous one-time donor",
    }
    type_labels = {
        "individual": "an individual supporter",
        "corporate":  "a corporate partner",
        "event":      "an event participant",
    }

    freq_label = freq_labels.get(donor["donation_frequency"].strip().lower(), "a generous donor")
    type_label = type_labels.get(donor["donor_type"].strip().lower(), "a supporter")

    context = (
        "Their giving has lapsed and we have not heard from them for some time."
        if seg == "Lapsed"
        else "They are at risk of lapsing — their giving pattern has slowed."
    )

    # Format total donations cleanly (strip any existing $ sign before re-adding)
    total = donor["total_donations"].strip().lstrip("$")
    try:
        total = f"${float(total):,.0f}"
    except ValueError:
        total = f"${total}"  # fall back to raw value if not numeric

    first_name = donor["name"].strip().split()[0]

    return (
        f"Please write a re-engagement email for the following donor.\n\n"
        f"Donor details:\n"
        f"- Name: {donor['name'].strip()}\n"
        f"- Giving type: {type_label} and {freq_label}\n"
        f"- Total lifetime giving: {total}\n"
        f"- Last donation date: {donor['last_donation_date'].strip()}\n"
        f"- Segment: {seg} (risk score {score}/100)\n"
        f"- Context: {context}\n\n"
        f"Write a warm, compassionate re-engagement email addressed directly to {first_name}."
    )


def generate_email(client: anthropic.Anthropic, donor: dict, seg: str, score: int) -> str:
    """
    Call the Anthropic API to draft a personalised re-engagement email.
    The system prompt is marked for caching so it is only billed once per session.
    Returns the email text, or an error string on failure.
    """
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=512,
            # cache_control on the system prompt — identical across all donors,
            # so the API can serve subsequent calls from cache at ~10% of the token cost.
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": donor_user_prompt(donor, seg, score),
                }
            ],
        )
        return response.content[0].text.strip()

    except anthropic.AuthenticationError:
        return "[ERROR] Invalid API key — check your ANTHROPIC_API_KEY environment variable."
    except anthropic.RateLimitError:
        return "[ERROR] Rate limit reached — wait a moment and re-run the script."
    except anthropic.BadRequestError as exc:
        return f"[ERROR] Bad request: {exc.message}"
    except anthropic.APIStatusError as exc:
        return f"[ERROR] API error {exc.status_code}: {exc.message}"
    except anthropic.APIConnectionError:
        return "[ERROR] Cannot reach Anthropic API — check your internet connection."


# ──────────────────────────────────────────────────────────────────────────────
# CSV I/O
# ──────────────────────────────────────────────────────────────────────────────

def load_donors(filepath: str) -> list[dict]:
    """Read and validate the donors CSV. Exits with a clear message on failure."""
    if not os.path.exists(filepath):
        sys.exit(
            f"ERROR: '{filepath}' not found.\n"
            f"Create the file with columns: {', '.join(sorted(REQUIRED_COLUMNS))}"
        )
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            sys.exit(f"ERROR: CSV is missing required columns: {', '.join(sorted(missing))}")
        return list(reader)


def save_results(filepath: str, rows: list[dict]) -> None:
    """Write the prioritised actions to a CSV file."""
    fieldnames = ["donor_name", "email", "segment", "risk_score", "email_draft"]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Ladybird Care Foundation — Donor Intelligence Tool")
    print("=" * 54)

    # Anthropic client reads ANTHROPIC_API_KEY from the environment automatically.
    client = anthropic.Anthropic()

    donors = load_donors(INPUT_FILE)
    print(f"Loaded {len(donors)} donors from '{INPUT_FILE}'.\n")

    results = []

    for donor in donors:
        name = donor["name"].strip()

        # ── 1. Score ──────────────────────────────────────────────────────────
        try:
            days = days_since_donation(donor["last_donation_date"])
        except ValueError:
            print(f"  SKIP  {name}: unrecognised date '{donor['last_donation_date']}'")
            continue

        score = risk_score(days, donor["donation_frequency"])
        seg   = segment(score)

        print(
            f"  {name:<30}  {seg:<8}  risk {score:>3}/100  "
            f"({days} days since last gift)"
        )

        # ── 2. Generate email for At Risk and Lapsed donors ───────────────────
        email_draft = ""
        if seg in ("At Risk", "Lapsed"):
            print(f"    → Generating email …", end=" ", flush=True)
            email_draft = generate_email(client, donor, seg, score)
            ok = not email_draft.startswith("[ERROR]")
            print("done" if ok else "FAILED")

        results.append({
            "donor_name":  name,
            "email":       donor["email"].strip(),
            "segment":     seg,
            "risk_score":  score,
            "email_draft": email_draft,
        })

    # ── 3. Sort highest-risk first and write output ───────────────────────────
    results.sort(key=lambda r: r["risk_score"], reverse=True)
    save_results(OUTPUT_FILE, results)

    # Print summary
    segs = [r["segment"] for r in results]
    print(f"\n{'─' * 54}")
    print(f"  Active   : {segs.count('Active')}")
    print(f"  At Risk  : {segs.count('At Risk')}")
    print(f"  Lapsed   : {segs.count('Lapsed')}")
    print(f"\nPrioritised actions written to '{OUTPUT_FILE}'.")


if __name__ == "__main__":
    main()
