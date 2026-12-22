"""
Generates a synthetic dataset of UPI transaction failure logs.

Each row is a short free-text remark (the kind a bank's switch/PSP log or a
customer-support ticket would contain) plus a ground-truth category. Some
rows are deliberately ambiguous (blend wording from two categories) so that
the teacher-labeling step actually has uncertainty to express as soft labels
-- clean, separable data would make distillation pointless to study.

Run: python data/generate_data.py
Output: data/transactions.csv  (columns: id, remark, true_category)
"""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from categories import CATEGORIES

random.seed(42)

BANKS = ["SBI", "HDFC", "ICICI", "Axis", "PNB", "Kotak", "BOB", "Canara", "Yes Bank", "IDBI"]
APPS = ["GPay", "PhonePe", "Paytm", "BHIM", "AmazonPay", "WhatsApp Pay"]

TEMPLATES = {
    "insufficient_funds": [
        "Txn declined - available balance Rs.{amt} lower than requested amount at {bank}.",
        "Debit failed: insufficient funds in remitter account, {bank} core banking returned code 51.",
        "Payment of Rs.{amt} via {app} rejected due to low balance.",
    ],
    "wrong_vpa_or_account": [
        "Transfer failed - beneficiary VPA not found or invalid on {app}.",
        "Txn rejected: entered account number / IFSC combination does not exist at {bank}.",
        "Payment bounced back - incorrect UPI ID entered by remitter.",
    ],
    "bank_server_timeout": [
        "{bank} core banking server did not respond within timeout window, txn reversed.",
        "Remitter bank server timeout during debit confirmation, auto-reversal initiated.",
        "No response from {bank} issuer within 30s, transaction marked TIMED OUT.",
    ],
    "npci_switch_error": [
        "NPCI switch returned error code U30 - unable to route transaction.",
        "Txn failed at NPCI mapper, response code RB1 (ambiguous transaction).",
        "Switch declined with generic decline code 96, retry recommended.",
    ],
    "daily_limit_exceeded": [
        "Txn of Rs.{amt} exceeds remaining daily UPI limit, declined by {bank}.",
        "Payment blocked - customer has crossed 24hr cumulative transfer limit on {app}.",
        "Per-transaction cap exceeded for new beneficiary added in last 24 hours.",
    ],
    "beneficiary_bank_unavailable": [
        "Beneficiary bank {bank} is currently not responding to credit confirmation request.",
        "Credit leg failed - {bank} unavailable, amount will be auto-reversed to remitter.",
        "Payee bank system down for maintenance, txn routed back as failure.",
    ],
    "invalid_mpin": [
        "Txn declined - incorrect MPIN entered by user on {app}.",
        "Authentication failed, wrong UPI PIN, attempt {n} of 3.",
        "MPIN validation failed at remitter bank, txn not authorized.",
    ],
    "fraud_suspected_blocked": [
        "Transaction held by {bank} risk engine - suspected fraud pattern detected.",
        "Payment blocked by anti-fraud rules, account flagged for review.",
        "Txn auto-declined: velocity check triggered, possible mule account activity.",
    ],
    "network_connectivity_issue": [
        "Txn failed on {app} - poor network connectivity on customer device.",
        "Request could not reach {bank} gateway due to network drop, please retry.",
        "Mobile data interrupted mid-transaction, status unknown, auto-reversed.",
    ],
    "duplicate_transaction": [
        "Txn rejected - duplicate request with same reference ID already processed.",
        "Possible double-debit detected, second attempt auto-cancelled by {bank}.",
        "Idempotency check failed: identical txn ID submitted twice within 1 minute.",
    ],
}

# A few deliberately ambiguous remarks that blend two categories' wording.
AMBIGUOUS = [
    ("Txn failed at {bank} - timeout while validating MPIN, please retry.",
     "bank_server_timeout", "invalid_mpin"),
    ("Payment declined - NPCI switch flagged possible duplicate within same minute.",
     "npci_switch_error", "duplicate_transaction"),
    ("Debit held by risk engine due to unusually high amount near daily limit.",
     "fraud_suspected_blocked", "daily_limit_exceeded"),
    ("Beneficiary bank {bank} unreachable, retry failed due to network drop on device.",
     "beneficiary_bank_unavailable", "network_connectivity_issue"),
]

N_PER_CATEGORY = 40
N_AMBIGUOUS = 20


def fill(template):
    return template.format(
        amt=random.choice([499, 999, 1500, 2300, 4999, 9999, 15000, 24999]),
        bank=random.choice(BANKS),
        app=random.choice(APPS),
        n=random.randint(1, 3),
    )


def main():
    rows = []
    idx = 1
    for cat in CATEGORIES:
        for _ in range(N_PER_CATEGORY):
            template = random.choice(TEMPLATES[cat])
            rows.append((idx, fill(template), cat))
            idx += 1

    for _ in range(N_AMBIGUOUS):
        template, cat_a, cat_b = random.choice(AMBIGUOUS)
        # true_category records the dominant label; the ambiguity is for the
        # teacher to (ideally) express as a non-one-hot probability distribution.
        rows.append((idx, fill(template), cat_a))
        idx += 1

    random.shuffle(rows)

    out_path = Path(__file__).resolve().parent / "transactions.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "remark", "true_category"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path} across {len(CATEGORIES)} categories.")


if __name__ == "__main__":
    main()
