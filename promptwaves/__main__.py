"""Run research and Market Shock without a browser."""
from argparse import ArgumentParser
from datetime import date
import json

from pydantic import BaseModel

from .contracts import ShockInput
from .engine import get_settings, start


def _serialize(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", help="Watchlist symbol. Defaults to the first configured symbol.")
    parser.add_argument("--shock", help="A market headline or source passage to verify.")
    parser.add_argument("--url", default="", help="Optional source URL for the shock.")
    args = parser.parse_args()
    if args.url and not args.shock:
        parser.error("--url requires --shock")
    try:
        settings = get_settings()
        symbol = args.symbol.strip().upper() if args.symbol else settings.companies[0].symbol
        if symbol not in {company.symbol for company in settings.companies}:
            raise ValueError("The symbol is outside the configured watchlist.")
        submission = ShockInput(text=args.shock, url=args.url, symbol=symbol) if args.shock is not None else None
        desk = start(settings)
        result = {
            "mode": settings.mode,
            "mode_reason": settings.mode_reason,
            "snapshot": desk.snapshots[symbol],
        }
        if submission is None:
            result.update(analysis=desk.analyses[symbol], portfolio=desk.portfolio)
        else:
            result["comparison"] = desk.submit(symbol, submission)
    except (OSError, RuntimeError, ValueError) as exc:
        # Provider adapters handle network errors before this boundary. Avoid dumping inputs or settings.
        parser.exit(2, f"Research desk error ({type(exc).__name__}). Check the symbol, input and server configuration.\n")
    print(json.dumps(result, default=_serialize, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
