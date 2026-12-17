"""`list_bills` must stop at the count the caller asked for.

Stripe's `Invoice.list` limit is a page size. `auto_paging_iter` then walks
every later page, so the `limit` on `list_bills` was ignored. The identity
check asks for one bill. The agent asks for thirteen months. Both were
handed the whole history.

Arrears is the exception. It asks for every invoice, because an open bill
older than thirteen months is still money owed. Capping that fetch would
hide it from the shutoff check.
"""

from datetime import datetime, timedelta, timezone

from rory_tools.services.stripe_client import StripeClient

REF = datetime(2026, 9, 8, tzinfo=timezone.utc)
# Forty days before the frozen clock, so this bill is overdue on that day.
OLD_DUE = int((REF - timedelta(days=40)).timestamp())


class _Page:
    """What `Invoice.list` returns: paging ignores the requested count."""

    def __init__(self, invoices):
        self._invoices = invoices

    def auto_paging_iter(self):
        return iter(self._invoices)


class _Invoices:
    def __init__(self, invoices):
        self._invoices = invoices
        self.calls = []

    def list(self, **kwargs):
        self.calls.append(kwargs)
        return _Page(self._invoices)


def _invoice(i, **extra):
    bill = {
        "id": f"in_{i}",
        "customer": "cus_1",
        "total": 1000,
        "amount_remaining": 0,
        "status": "paid",
    }
    bill.update(extra)
    return bill


def _client(invoices):
    client = object.__new__(StripeClient)
    api = _Invoices(invoices)
    client._stripe = type("Stripe", (), {"Invoice": api})()
    return client, api


def test_the_default_window_is_thirteen_bills_not_the_whole_history():
    invoices = [_invoice(i) for i in range(20)]
    client, api = _client(invoices)

    bills = client.list_bills("cus_1")

    assert [b["bill_id"] for b in bills] == [f"in_{i}" for i in range(13)]
    assert api.calls[0]["limit"] <= 100


def test_one_bill_means_the_newest_bill_only():
    invoices = [_invoice(i, total=1000 + i) for i in range(20)]
    client, _api = _client(invoices)

    bills = client.list_bills("cus_1", limit=1)

    assert len(bills) == 1
    assert bills[0]["bill_id"] == "in_0"
    assert bills[0]["total_cents"] == 1000


def test_arrears_still_sees_an_overdue_bill_past_the_thirteen_month_window(monkeypatch):
    """The twentieth invoice is the oldest. It is the only one past due.

    Today this passes only because the cap is ignored. Once the cap is real,
    arrears has to ask for the full list or this balance disappears.
    """
    monkeypatch.setenv("RORY_REFERENCE_TIME", "2026-09-08T00:00:00+00:00")
    invoices = [_invoice(i) for i in range(19)]
    invoices.append(_invoice(
        19,
        status="open",
        total=2500,
        amount_remaining=2500,
        due_date=OLD_DUE,
    ))
    client, _api = _client(invoices)

    result = client.arrears("cus_1")

    assert result["arrears_cents"] == 2500
    assert result["days_past_due"] == 40
