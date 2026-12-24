"""Generate the router training set.

The router needs labels of the form "did the small model solve this?". Training on the 40 benchmark
tasks would leak the answers into the evaluation, so this module builds a separate set from
templates with other companies, amounts and wording. Run `python -m evals.runner --label-router`
to answer it with the small model and store the labels.
"""

import random
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from evals.dataset import TRAIN_TASKS, Task, save_tasks

JSON_ONLY = "Return one JSON object with exactly the keys listed and nothing else."
SCHEMA = (
    "customers(id, name, country, segment, signup_date)\n"
    "products(id, name, category, unit_cost)\n"
    "orders(id, customer_id, order_date, status)  -- status: completed, cancelled, refunded\n"
    "order_items(order_id, product_id, quantity, unit_price)"
)
GREETINGS = ["Hello, ", "Hi support, ", "Good morning. "]
COMPANIES = ["Aurel Textiles", "Bramble Tech", "Corvo Marine", "Delphi Books", "Elmar Tools"]
PEOPLE = ["Nora", "Iker", "Selma", "Pablo", "Greta", "Hugo", "Carla"]

Built = tuple[str, str, dict[str, Any]]


def _json(expected: dict[str, Any]) -> dict[str, Any]:
    return {"type": "json_fields", "expected": expected}


def receipt(r: random.Random) -> Built:
    number, amount = r.randint(100, 999), r.randint(20, 900) + 0.5
    company, day = r.choice(COMPANIES), date(2024, r.randint(1, 12), r.randint(1, 28))
    return (
        "Receipt header",
        f"Read the receipt. {JSON_ONLY}\n\nKeys: receipt_id (string), seller (string), "
        f"paid_on (YYYY-MM-DD), amount (number)\n\nReceipt R-{number}\nSeller: {company}\n"
        f"Paid on: {day.isoformat()}\nAmount: {amount:.2f} EUR",
        _json(
            {
                "receipt_id": f"R-{number}",
                "seller": company,
                "paid_on": day.isoformat(),
                "amount": amount,
            }
        ),
    )


def booking(r: random.Random) -> Built:
    person, nights, rate = r.choice(PEOPLE), r.randint(2, 6), r.randint(70, 180)
    start = date(2025, r.randint(1, 12), r.randint(1, 27))
    return (
        "Booking with derived fields",
        f"Read the booking note. {JSON_ONLY}\n\nKeys: guest (string), check_in (YYYY-MM-DD), "
        f"check_out (YYYY-MM-DD), total (number)\n\nNote: {person} arrives on "
        f"{start.strftime('%d %B %Y')} and stays {nights} nights at {rate} EUR per night. "
        "Breakfast is included.",
        _json(
            {
                "guest": person,
                "check_in": start.isoformat(),
                "check_out": (start + timedelta(days=nights)).isoformat(),
                "total": nights * rate,
            }
        ),
    )


def revised_price(r: random.Random) -> Built:
    first, second, third = r.sample(range(1000, 9000, 50), 3)
    company = r.choice(COMPANIES)
    return (
        "Superseded value",
        f"Read the message. {JSON_ONLY}\n\nKeys: supplier (string), final_price (number), "
        f"warranty_months (number, or null if not stated)\n\nMessage: {company} first quoted "
        f"{first:,} EUR, then {second:,} EUR. After our call they withdrew the second quote and "
        f"confirmed {third:,} EUR as the final price.",
        _json({"supplier": company, "final_price": third, "warranty_months": None}),
    )


def _sql(title: str, question: str, reference: str) -> Built:
    prompt = (
        "Write one SQLite query that answers the question. Return only the SQL.\n\n"
        f"Schema:\n{SCHEMA}\n\nQuestion:\n{question}"
    )
    return title, prompt, {"type": "sql", "reference_sql": reference, "ordered": False}


def sql_simple(r: random.Random) -> Built:
    column, value = r.choice(
        [("country", "Germany"), ("country", "France"), ("country", "Italy"), ("segment", "SMB")]
    )
    if r.random() < 0.5:
        return _sql(
            "Single table filter",
            f"Return the names of customers whose {column} is {value}.",
            f"SELECT name FROM customers WHERE {column} = '{value}'",
        )
    price = r.choice([20, 50, 100, 200])
    return _sql(
        "Single table filter",
        f"How many products have a unit_cost above {price}? Return one column.",
        f"SELECT COUNT(*) FROM products WHERE unit_cost > {price}",
    )


def sql_join(r: random.Random) -> Built:
    status = r.choice(["completed", "cancelled", "refunded"])
    column = r.choice(["country", "segment"])
    return _sql(
        "Join and group",
        f"For each customer {column}, return the {column} and its number of {status} orders. "
        f"Skip any {column} with none.",
        f"SELECT c.{column}, COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
        f"WHERE o.status = '{status}' GROUP BY c.{column}",
    )


def sql_hard(r: random.Random) -> Built:
    month = r.randint(1, 9)
    if r.random() < 0.5:
        return _sql(
            "Anti join",
            "Return the names of customers with no completed order "
            f"on or after 2025-{month:02d}-01.",
            "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders "
            f"WHERE status = 'completed' AND order_date >= '2025-{month:02d}-01')",
        )
    share = r.choice([5, 10, 20])
    return _sql(
        "Share of total",
        "Revenue is quantity times unit_price over all orders. Return the name and revenue "
        f"of each product whose revenue is above {share} percent of total revenue.",
        "SELECT p.name, SUM(i.quantity * i.unit_price) AS v FROM order_items i JOIN products p "
        "ON p.id = i.product_id GROUP BY p.id HAVING v > "
        f"{share / 100} * (SELECT SUM(quantity * unit_price) FROM order_items)",
    )


def _number(title: str, question: str, value: float) -> Built:
    return (
        title,
        f"{question}\n\nEnd with one line in the form 'ANSWER: <number>'.",
        {"type": "number", "expected": round(value, 2), "tolerance": 0.06},
    )


def number_simple(r: random.Random) -> Built:
    total, share = r.randrange(200, 4000, 100), r.choice([5, 10, 15, 20, 25, 40])
    return _number(
        "One step percentage",
        f"A warehouse shipped {total} parcels and {share}% arrived late. "
        "How many parcels arrived late?",
        total * share / 100,
    )


def number_hard(r: random.Random) -> Built:
    price, rise, cut = r.randrange(100, 900, 20), r.choice([10, 20, 25]), r.choice([10, 15, 20])
    return _number(
        "Chained percentages",
        f"A licence costs {price} EUR. The price rises by {rise}%, then the new price is "
        f"cut by {cut}%. What is the final price in EUR?",
        price * (1 + rise / 100) * (1 - cut / 100),
    )


def triage(r: random.Random) -> Built:
    text, queue, priority = r.choice(
        [
            ("The VAT number on our last invoice is wrong. Can you reissue it?", "billing", "P3"),
            ("Why did my subscription price change this month?", "billing", "P3"),
            (
                "All our stores lost connection to the platform ten minutes ago. Nothing loads anywhere.",
                "technical",
                "P1",
            ),
            (
                "My two-factor device broke and I am completely unable to get into my account to work.",
                "account_access",
                "P2",
            ),
            ("Do you offer a discount for non-profits if we buy 50 licences?", "sales", "P4"),
            (
                "Please send your standard data processing agreement for our files when convenient.",
                "legal",
                "P4",
            ),
            (
                "Search is slow today, but filtering by date still gets me what I need.",
                "technical",
                "P3",
            ),
            (
                "Just curious: I received an email from you with a list of other clients and their phone numbers.",
                "technical",
                "P1",
            ),
            (
                "WORST UPDATE EVER!!! The font is smaller now! I have to zoom in to read. FIX TODAY!!!",
                "technical",
                "P3",
            ),
            (
                "Last week I was locked out, all good now. Could you explain the extra line on the bill?",
                "billing",
                "P3",
            ),
            (
                "We may move 80 people to your product in autumn. Who can walk us through the plans?",
                "sales",
                "P4",
            ),
            (
                "The sync job fails every time, so I upload the files by hand for now.",
                "technical",
                "P3",
            ),
        ]
    )
    rules = (
        "Queues: billing, technical, account_access, sales, legal\n"
        "P1: outage for many users or suspected data breach. P2: one customer fully blocked. "
        "P3: problem with a workaround, or a billing question. P4: general question."
    )
    greeting = r.choice(["", *GREETINGS])
    return (
        "Ticket triage",
        f"Classify the ticket. {JSON_ONLY}\n\nKeys: queue, priority\n\n{rules}\n\nTicket: {greeting}{text}",
        _json({"queue": queue, "priority": priority}),
    )


def _policy(title: str, policy: str, question: str, accepted: list[str], form: str) -> Built:
    prompt = (
        f"Use only this policy to answer.\n\nPolicy: {policy}\n\nQuestion: {question}\n\n"
        f"End with one line in the form 'ANSWER: <{form}>'."
    )
    return title, prompt, {"type": "answer", "accepted": accepted}


def policy_lookup(r: random.Random) -> Built:
    days, hours = r.randint(20, 30), r.choice([12, 24, 48, 72])
    if r.random() < 0.5:
        return _policy(
            "Policy lookup",
            f"Full-time staff receive {days} days of paid leave a year. Requests need "
            f"{hours} hours of notice.",
            "How many days of paid leave do full-time staff receive?",
            [str(days), f"{days} days"],
            "number",
        )
    return _policy(
        "Policy lookup",
        f"Lost badges must be reported within {hours} hours. A new badge costs {days} EUR.",
        "Within how many hours must a lost badge be reported?",
        [str(hours), f"{hours} hours"],
        "number",
    )


def policy_exception(r: random.Random) -> Built:
    limit = r.choice([100, 150, 200])
    price, team = limit + r.choice([-40, 40]), r.choice(["Sales", "Finance"])
    allowed = price <= limit and team == "Sales"
    return _policy(
        "Policy with exception",
        f"Hotel rooms up to {limit} EUR per night are allowed for all teams except "
        "Finance, whose staff must always ask for approval first.",
        f"A {team} employee books a room at {price} EUR without asking. Is this allowed?",
        ["yes" if allowed else "no"],
        "yes or no",
    )


def policy_not_stated(r: random.Random) -> Built:
    question, answer = r.choice(
        [
            ("May visitors use the staff gym?", "not stated"),
            ("Is the car park open on Sundays?", "no"),
            ("Must visitors wear a badge?", "yes"),
            ("Does the company pay for visitor parking?", "not stated"),
        ]
    )
    spaces = r.randint(20, 90)
    return _policy(
        "Policy with a gap",
        f"The car park has {spaces} spaces and opens Monday to Saturday. "
        "Visitors must wear a badge at all times. The gym opens at 7:00.",
        question,
        [answer],
        "yes, no, or not stated",
    )


TEMPLATES: list[tuple[str, Callable[[random.Random], Built], int]] = [
    ("extraction", receipt, 14),
    ("extraction", booking, 14),
    ("extraction", revised_price, 12),
    ("sql_analysis", sql_simple, 8),
    ("sql_analysis", sql_join, 6),
    ("sql_analysis", sql_hard, 14),
    ("sql_analysis", number_simple, 10),
    ("sql_analysis", number_hard, 10),
    ("support_triage", triage, 40),
    ("policy_qa", policy_lookup, 14),
    ("policy_qa", policy_exception, 12),
    ("policy_qa", policy_not_stated, 14),
]


def build_training_tasks(seed: int = 11) -> list[Task]:
    """Build the set with a fixed seed. Duplicate prompts are dropped so folds stay independent."""
    generator = random.Random(seed)
    tasks: dict[str, Task] = {}
    for category, template, count in TEMPLATES:
        for _ in range(count):
            title, prompt, rubric = template(generator)
            task_id = f"TRAIN-{len(tasks) + 1:03d}"
            group = prompt
            for greeting in GREETINGS:
                group = group.replace(greeting, "")
            tasks.setdefault(
                prompt,
                Task(
                    id=task_id,
                    category=category,
                    title=title,
                    prompt=prompt,
                    rubric=rubric,
                    group=group,
                ),
            )
    return list(tasks.values())


if __name__ == "__main__":
    save_tasks(build_training_tasks(), TRAIN_TASKS)
