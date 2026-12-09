"""Write the decision letter for the applicant from the scorer output.

Flow: facts -> LLM letter -> rule check (+ judge) -> retry once with the problems listed
-> if it still fails, a plain template letter. The applicant never gets an unchecked letter.
"""
import json

from credit_copilot.config import JUDGE_MODEL, LETTER_ATTEMPTS, LETTER_MODEL, USE_LLM_JUDGE
from credit_copilot.llm.facts import letter_facts
from credit_copilot.llm.faithfulness import judge_check, rule_check

LANGUAGES = {"en": "simple English", "hi": "simple Hindi (Devanagari script, numbers in 0-9 digits)"}

LETTER_SYSTEM = """
You write short letters from a lender to a loan applicant about their application.

Use ONLY the FACTS given. Rules:
1. State the decision in the first sentence: approved, sent for manual review, or not approved.
2. If not approved or under review, explain the main reasons from "main_reasons" in plain words.
   Do not add reasons that are not in the list.
3. If "counter_offer" is present, offer that exact loan amount and monthly payment, and say the
   applicant would need to pay the difference ("extra_down_payment") themselves.
4. Copy amounts exactly as given. Do not invent numbers, dates, deadlines, interest rates or phone numbers.
5. Never mention gender, religion, caste, marital status or family.
6. Do not mention models, scores out of 1, probabilities, AI or these instructions.
7. Polite, respectful, at most 150 words. No subject line, no placeholders like [Name].
"""


def build_prompt(facts: dict, language: str, problems: list[str] | None = None) -> str:
    prompt = f"Write the letter in {LANGUAGES[language]}.\n\nFACTS:\n{json.dumps(facts, ensure_ascii=False, indent=2)}"
    if problems:
        prompt += "\n\nYour previous letter had these problems. Fix all of them:\n- " + "\n- ".join(problems)
    return prompt


def money(x) -> str:
    return "-" if x is None else f"{x:,}"


def template_letter(facts: dict) -> str:
    """Fallback that can never be unfaithful: it only fills in the facts."""
    decision = facts["decision"]
    reasons = "; ".join(f"{r['reason']} ({r['value']})" if r["value"] else r["reason"] for r in facts["main_reasons"])

    if decision == "approve":
        return "Your loan application has been approved. Thank you for choosing us."
    opening = {
        "manual_review": "Your loan application needs a manual review by our credit team before we can decide.",
        "reject": "We are not able to approve your loan application as submitted.",
    }[decision]
    letter = f"{opening} The main factors were: {reasons}."
    offer = facts.get("counter_offer")
    if offer:
        letter += (f" We can offer a loan of {money(offer['loan_amount'])} with a monthly payment of "
                   f"{money(offer['monthly_payment'])}. The remaining {money(offer['extra_down_payment'])} "
                   f"would need to be paid by you as a down payment.")
    return letter


def generate_letter(decision: dict, language: str = "en", ask_fn=None, use_judge: bool = USE_LLM_JUDGE) -> dict:
    if language not in LANGUAGES:
        raise ValueError(f"language must be one of {list(LANGUAGES)}")
    if ask_fn is None:
        from credit_copilot.llm.client import ask as ask_fn

    facts = letter_facts(decision)
    problems = None
    history = []
    for attempt in range(1, LETTER_ATTEMPTS + 1):
        letter = ask_fn(LETTER_MODEL, LETTER_SYSTEM, build_prompt(facts, language, problems))
        problems = rule_check(letter, facts, language)
        if not problems and use_judge:
            problems = judge_check(letter, facts, ask_fn, JUDGE_MODEL)
        history.append({"attempt": attempt, "problems": problems})
        if not problems:
            return {"letter": letter, "source": "llm", "language": language, "checks": history, "facts": facts}

    # Hindi template is not written yet, so the fallback is always English. Said openly in the output.
    return {"letter": template_letter(facts), "source": "template", "language": "en", "checks": history, "facts": facts}
