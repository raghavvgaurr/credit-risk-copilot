"""Download the Home Credit data from Kaggle into data/raw.

Needs two things from you first:
1. Accept the rules at https://www.kaggle.com/competitions/home-credit-default-risk/rules
2. Save your API token (Kaggle -> Settings -> API -> Generate New Token, starts with KGAT_)
   in C:/Users/<you>/.kaggle/access_token, or set the KAGGLE_API_TOKEN environment variable

Run: python -m credit_copilot.data.download
"""
import zipfile

from credit_copilot.config import KAGGLE_COMPETITION, RAW_DIR

NEEDED_FILES = [
    "application_train.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "installments_payments.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "HomeCredit_columns_description.csv",
]


def missing_files() -> list[str]:
    return [name for name in NEEDED_FILES if not (RAW_DIR / name).exists()]


def download() -> None:
    if not missing_files():
        print("All files already in", RAW_DIR)
        return

    # Imported here because the kaggle package checks for the token as soon as it is imported.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading (about 700 MB zipped)...")
    api.competition_download_files(KAGGLE_COMPETITION, path=str(RAW_DIR), quiet=False)

    zip_path = RAW_DIR / f"{KAGGLE_COMPETITION}.zip"
    with zipfile.ZipFile(zip_path) as zf:
        for name in NEEDED_FILES:
            if name in zf.namelist():
                zf.extract(name, RAW_DIR)
    zip_path.unlink()

    still_missing = missing_files()
    if still_missing:
        raise RuntimeError(f"Download finished but these are missing: {still_missing}")
    print("Done. Files are in", RAW_DIR)


if __name__ == "__main__":
    download()
