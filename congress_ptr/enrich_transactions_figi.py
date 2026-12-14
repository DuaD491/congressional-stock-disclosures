import logging
from pathlib import Path
from . import config, db

def main():
    logging.basicConfig(level=logging.INFO)
    conn = db.get_connection(config.DEFAULT_DB_PATH)
    updated = db.enrich_transactions_with_figi(conn)
    logging.info(f"Updated {updated} transactions with FIGI mapping.")

if __name__ == "__main__":
    main()
