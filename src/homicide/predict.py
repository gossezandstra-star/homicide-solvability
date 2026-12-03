"""Batch demo: score new homicide cases from a CSV file.

The input CSV uses the same column names as the Kaggle file (extra columns are ignored,
missing optional columns are treated as unknown). The output CSV contains the input
plus three columns:

* ``p_unsolved``         -- predicted probability that the case will not be solved;
* ``p_solved``           -- 1 - p_unsolved;
* ``likely_to_go_cold``  -- True when p_unsolved is above the threshold chosen on validation.

With ``--explain`` it also adds ``top_factors``: the three inputs that raise the predicted
risk the most for that case (see ``SolvabilityModel.explain``).

Run::

    python -m homicide.predict examples/sample_input.csv predictions.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from homicide.config import load_config
from homicide.data import clean

log = logging.getLogger(__name__)


NUMERIC_INPUTS = ("Victim Age", "Victim Count", "Year")
# The year is not information about the case itself, and the trees cannot use it beyond
# the training years (importance 0), so it is left out of the reason codes.
NOT_EXPLAINED = ("Year",)
# Effects below half a percentage point are noise from the forest, not a reason.
MIN_EFFECT = 0.005
# Reference value per input for the reason codes. One-hot inputs are compared with their
# most common value in the training years (data/processed/train.parquet, 1980-2008);
# the other inputs fall back to "unknown", which the pipeline turns into the training
# average (target encoding) or median (imputation).
REFERENCE = {"State": "California", "Agency Type": "Municipal Police",
             "Crime Type": "Murder or Manslaughter", "Month": "July", "Victim Sex": "Male",
             "Victim Race": "White", "Victim Ethnicity": "Unknown", "Weapon": "Handgun",
             "Record Source": "FBI"}


class SolvabilityModel:  # pylint: disable=too-few-public-methods
    """Small wrapper around the saved artifact so the CLI and the API share one code path."""

    def __init__(self, path: str | Path):
        art = joblib.load(path)
        self.pipeline = art["pipeline"]
        self.threshold = float(art["threshold"])
        self.columns = art["input_columns"]
        self.name = art["model_name"]

    def categories(self) -> dict[str, list[str]]:
        """The categories the one-hot encoder learned per input (rare ones excluded)."""
        prep = self.pipeline.named_steps["prep"]
        encoder = prep.named_transformers_["cat"]
        columns = next(cols for name, _, cols in prep.transformers_ if name == "cat")
        infrequent = getattr(encoder, "infrequent_categories_", None) or [None] * len(columns)
        out = {}
        for col, cats, rare in zip(columns, encoder.categories_, infrequent):
            rare = set() if rare is None else {str(c) for c in rare}
            out[col] = sorted(str(c) for c in cats if str(c) not in rare)
        return out

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing optional columns as unknown and clean the frame."""
        X = df.copy()
        for col in self.columns:
            if col not in X.columns:
                X[col] = np.nan if col in NUMERIC_INPUTS else "Unknown"
        return clean(X)[self.columns]

    def explain(self, df: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """Reason codes: which inputs raise the predicted risk the most for each case.

        For every input we replace that one value by a reference and score the case again:
        the most common value in the training years for one-hot inputs, and "unknown" for
        the agency, county, age and victim count, which the pipeline turns into the
        training average or median (see ``REFERENCE``). The effect of an input is the drop
        in p_unsolved when it is replaced, so a positive effect means "this value makes
        the case look more likely to go cold than a typical value would". The year is left
        out (see ``NOT_EXPLAINED``). The result is a list per case of the ``top`` inputs
        with an effect of at least ``MIN_EFFECT``.
        """
        X = self._prepare(df).reset_index(drop=True)
        p = self.pipeline.predict_proba(X)[:, 1]
        effects = {}
        for col in self.columns:
            if col in NOT_EXPLAINED:
                continue
            hidden = X.copy()
            hidden[col] = REFERENCE.get(col, np.nan if col in NUMERIC_INPUTS else "Unknown")
            effects[col] = p - self.pipeline.predict_proba(hidden)[:, 1]
        out = []
        for i in range(len(X)):
            ranked = sorted(((col, float(e[i])) for col, e in effects.items()),
                            key=lambda t: t[1], reverse=True)
            out.append([{"input": col, "value": str(X.at[i, col]), "effect": round(eff, 4)}
                        for col, eff in ranked[:top] if eff >= MIN_EFFECT])
        return out

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add p_unsolved, p_solved and likely_to_go_cold to a frame of new cases.

        Missing optional columns are filled in as unknown before cleaning, so a CSV with
        only a few columns (for example no victim age) can still be scored.
        """
        p = self.pipeline.predict_proba(self._prepare(df))[:, 1]
        out = df.copy()
        out["p_unsolved"] = p.round(4)
        out["p_solved"] = (1 - p).round(4)
        out["likely_to_go_cold"] = p >= self.threshold
        return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--config", default=None)
    parser.add_argument("--explain", action="store_true",
                        help="add the top 3 inputs that raise the risk of each case")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    model = SolvabilityModel(cfg["paths"]["models_dir"] / "best_model.joblib")
    df = pd.read_csv(args.input_csv, dtype={"Agency Code": str})
    result = model.predict(df)
    if args.explain:
        result["top_factors"] = [
            "; ".join(f"{f['input']}={f['value']} (+{f['effect']:.2f})" for f in factors)
            for factors in model.explain(df)]
    result.to_csv(args.output_csv, index=False)
    log.info("scored %d cases with %s; %d flagged as likely to go cold -> %s",
             len(result), model.name, int(result["likely_to_go_cold"].sum()), args.output_csv)


if __name__ == "__main__":
    main()
