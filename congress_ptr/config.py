from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = BASE_DIR / "raw"
HOUSE_RAW_DIR = RAW_DIR / "house"
SENATE_RAW_DIR = RAW_DIR / "senate"
DEFAULT_DB_PATH = DATA_DIR / "ptr.db"
PRICE_SYMBOL_OVERRIDES_PATH = DATA_DIR / "price_symbol_overrides.csv"

# Network defaults
DEFAULT_TIMEOUT = 15  # seconds
DEFAULT_REQUESTS_PER_SECOND = 1.0
DEFAULT_MAX_RETRIES = 3

# House-specific endpoints
HOUSE_INDEX_URL_TEMPLATE = (
    "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.zip"
)
HOUSE_PDF_URL_TEMPLATE = (
    "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc_id}.pdf"
)

# Chambers
CHAMBER_HOUSE = "house"
CHAMBER_SENATE = "senate"
SUPPORTED_CHAMBERS = {CHAMBER_HOUSE, CHAMBER_SENATE}


def ensure_directories() -> None:
    """Create expected data directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    HOUSE_RAW_DIR.mkdir(parents=True, exist_ok=True)
    SENATE_RAW_DIR.mkdir(parents=True, exist_ok=True)
