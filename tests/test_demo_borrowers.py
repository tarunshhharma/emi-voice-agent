from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agent.tools import start_call, verify_identity
from app.db.models import Loan
from app.db.seed import seed
from app.demo_borrowers import DEMO_CALLS, demo_borrower, demo_choices


@pytest.fixture
def seeded():
    engine = create_engine("sqlite://")
    seed(engine, today=date(2026, 12, 19))
    with Session(engine) as s:
        yield s


def test_sample_borrowers_cover_every_language(seeded):
    choices = demo_choices(seeded)
    assert [c["loan"] for c in choices] == list(DEMO_CALLS)
    assert {c["language"] for c in choices} == {"Hinglish", "English", "Hindi"}


def test_sample_borrowers_can_be_called(seeded):
    # A do-not-call borrower would be refused before the call starts.
    assert not any(seeded.get(Loan, loan_id).borrower.dnd_flag for loan_id in DEMO_CALLS)


@pytest.mark.parametrize("loan_id", [*DEMO_CALLS, 5])
def test_the_details_shown_pass_verification(seeded, loan_id):
    name, dob, phone = demo_borrower(seeded, loan_id)["who"].split(", ")
    for shown in (dob.removeprefix("DOB "), phone.removeprefix("phone ends ")):
        call = start_call(seeded, loan_id, channel="browser")
        assert verify_identity(seeded, call.id, name, shown)["verified"]


def test_a_link_can_point_to_any_borrower(seeded):
    assert demo_borrower(seeded, 5)["try"] is None  # not a sample borrower, but still shown
    assert demo_borrower(seeded, 9999) is None
