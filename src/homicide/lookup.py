"""Lookup table for the case form of the web demo (``app/static/index.html``).

The form lets a user pick a state, then a county, then the police agency. The model only
knows agencies and counties from the training years, so the lists come from
``data/processed/train.parquet`` (1980-2008). For every agency we keep its code, name,
type and number of training cases, so the form can show "Gary (Municipal Police, 1,234
cases)" and fill in the agency type by itself.

Output: ``app/static/lookup.json`` (about 0.5 MB), shaped as
``{state: {county: [[agency code, name, type, cases], ...]}}``.

Run::

    python -m homicide.lookup
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from homicide.config import load_config

log = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parents[2] / "app" / "static" / "lookup.json"


def build_lookup(train: pd.DataFrame) -> dict:
    """{state: {county: [[code, name, type, n_cases], ...]}}, agencies sorted by cases."""
    agencies = (train.groupby(["State", "City", "Agency Code"], observed=True)
                .agg(name=("Agency Name", lambda s: s.mode().iloc[0]),
                     kind=("Agency Type", lambda s: s.mode().iloc[0]),
                     n=("Year", "size"))
                .reset_index()
                .sort_values(["State", "City", "n"], ascending=[True, True, False]))
    lookup: dict = {}
    for r in agencies.itertuples(index=False):
        lookup.setdefault(str(r.State), {}).setdefault(str(r.City), []).append(
            [str(r[2]), str(r.name), str(r.kind), int(r.n)])
    return lookup


def run(cfg: dict) -> Path:
    """Write the lookup file for the web form."""
    train = pd.read_parquet(cfg["paths"]["processed_dir"] / "train.parquet")
    lookup = build_lookup(train)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(lookup, separators=(",", ":")), encoding="utf-8")
    log.info("%d states, %d counties -> %s", len(lookup),
             sum(len(c) for c in lookup.values()), OUT)
    return OUT


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(load_config())


if __name__ == "__main__":
    main()
