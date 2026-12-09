import numpy as np
import pandas as pd

from credit_copilot.monitoring.drift import drift_report, psi_categorical, psi_numeric

rng = np.random.default_rng(0)


def test_same_distribution_is_stable():
    a = pd.Series(rng.normal(0, 1, 20000))
    b = pd.Series(rng.normal(0, 1, 20000))
    assert psi_numeric(a, b) < 0.01


def test_shifted_distribution_raises_alert():
    a = pd.Series(rng.normal(0, 1, 20000))
    b = pd.Series(rng.normal(1, 1, 20000))
    assert psi_numeric(a, b) > 0.25


def test_new_category_shows_up_in_psi():
    old = pd.Series(["Working"] * 900 + ["Pensioner"] * 100)
    new = pd.Series(["Working"] * 500 + ["Gig worker"] * 500)
    assert psi_categorical(old, new) > 0.25


def test_report_flags_missing_feed_and_missing_column():
    train = pd.DataFrame({"income": rng.normal(0, 1, 1000), "score": rng.uniform(0, 1, 1000)})
    new = pd.DataFrame({"income": rng.normal(0, 1, 1000)})
    new.loc[:499, "income"] = np.nan
    report = drift_report(train, new, ["income", "score"]).set_index("feature")
    assert report.loc["score", "status"] == "missing in new data"
    assert report.loc["income", "missing_change"] == 0.5
