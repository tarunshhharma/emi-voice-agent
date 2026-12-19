"""Who the demo page's visitor is playing, so they know what to say. The link picks them: ?loan=47.

Details are read from the database, not typed into the page: they always match what
verify_identity checks, and the overdue days and amounts match what Priya will say.
"""
from sqlalchemy.orm import Session

from app.db.models import Borrower, Loan

# loan id -> what to try. The seed is fixed, so these ids are the same people on every deploy.
# One per language (Hinglish, English, Hindi), each leading to a different outcome.
DEMO_CALLS = {
    1: "Agree to pay: \"Kal pay kar dunga\". Or ask for a payment link on WhatsApp.",
    47: "Ask \"What happens if I don't pay?\", or say the amount is wrong.",
    138: "Say you already paid: \"Maine pay kar diya hai\", then make up a UTR number.",
}
LANGUAGES = {"hinglish": "Hinglish", "en": "English", "hi": "Hindi"}


def who(b: Borrower) -> str:
    """What the visitor needs to pass verification."""
    return f"{b.name}, DOB {b.dob:%d-%m-%Y}, phone ends {b.phone[-4:]}"


def demo_borrower(session: Session, loan_id: int) -> dict | None:
    """The borrower a link points to, or None if there is no such loan."""
    loan = session.get(Loan, loan_id)
    if loan is None:
        return None
    due = f"{loan.days_past_due} days overdue" if loan.days_past_due else "due soon"
    return {
        "who": who(loan.borrower),
        "situation": f"₹{loan.emi_amount:,} EMI, {due}. Prefers {LANGUAGES[loan.borrower.preferred_language]}.",
        "try": DEMO_CALLS.get(loan_id),
    }


def demo_choices(session: Session) -> list[dict]:
    """The sample borrowers the page links to."""
    loans = [loan for loan_id in DEMO_CALLS if (loan := session.get(Loan, loan_id))]
    return [{"loan": loan.id, "name": loan.borrower.name,
             "language": LANGUAGES[loan.borrower.preferred_language]} for loan in loans]
