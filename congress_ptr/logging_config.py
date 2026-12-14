import logging


LEVELS = [logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG]


def configure_logging(verbosity: int) -> None:
    level_index = max(0, min(verbosity, len(LEVELS) - 1))
    level = LEVELS[level_index]
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
