"""
Save and load portfolios to/from a local JSON file.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional


def _get_storage_path() -> Path:
    """Path to portfolios.json in the project directory."""
    return Path(__file__).parent / "portfolios.json"


def list_saved() -> list[dict]:
    """Return list of saved portfolios, each with id, name, created_at, holdings_mv, cash_mv, benchmark, start_date."""
    path = _get_storage_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        portfolios = data.get("portfolios", [])
        return sorted(portfolios, key=lambda p: p.get("created_at", ""), reverse=True)
    except (json.JSONDecodeError, OSError):
        return []


def save(
    name: str,
    holdings_mv: dict[str, float],
    cash_mv: float = 0.0,
    benchmark: str = "SPY",
    start_date: str = "2024-01-01",
) -> str:
    """Save portfolio. Returns the assigned id."""
    path = _get_storage_path()
    portfolios = list_saved()
    pid = datetime.now().strftime("%Y%m%d_%H%M%S")
    portfolios.insert(
        0,
        {
            "id": pid,
            "name": name.strip() or f"Portfolio {pid}",
            "created_at": datetime.now().isoformat(),
            "holdings_mv": {k: float(v) for k, v in holdings_mv.items()},
            "cash_mv": float(cash_mv),
            "benchmark": benchmark,
            "start_date": start_date,
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"portfolios": portfolios}, indent=2),
        encoding="utf-8",
    )
    return pid


def load(portfolio_id: str) -> Optional[dict]:
    """Load portfolio by id. Returns dict with holdings_mv, cash_mv, benchmark, start_date or None."""
    for p in list_saved():
        if p.get("id") == portfolio_id:
            return {
                "holdings_mv": p.get("holdings_mv", {}),
                "cash_mv": p.get("cash_mv", 0.0),
                "benchmark": p.get("benchmark", "SPY"),
                "start_date": p.get("start_date", "2024-01-01"),
            }
    return None


def delete(portfolio_id: str) -> bool:
    """Remove portfolio by id. Returns True if removed."""
    path = _get_storage_path()
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        portfolios = [p for p in data.get("portfolios", []) if p.get("id") != portfolio_id]
        path.write_text(
            json.dumps({"portfolios": portfolios}, indent=2),
            encoding="utf-8",
        )
        return True
    except (json.JSONDecodeError, OSError):
        return False
