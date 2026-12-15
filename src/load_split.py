"""Load the raw UNSW-NB15 CSVs (UNSW-NB15_1..4.csv) into one DataFrame.

Loading, cleaning, and the chronological split (split_flows).

Cleaning done here (and nothing else):
  - column names from NUSW-NB15_features.csv, lowercased, spaces removed
  - ports: parse decimal and hex ("0xcc09"); "-" becomes missing
  - numeric columns: blanks (" ") become NaN. NaN is NOT filled here,
    because how to treat it is a design decision (see diagnostics).
  - attack_cat: strip whitespace, "Backdoors" -> "Backdoor", NaN -> "Normal"
  - source_file (1..4): kept for diagnostics only, never a model feature
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / "flows_clean.pkl"

STRING_COLUMNS = ["srcip", "dstip", "proto", "state", "service", "attack_cat"]
PORT_COLUMNS = ["sport", "dsport"]
SPLITS = ["train", "val", "test"]


def column_names(data_dir=DATA_DIR):
    """Column names from the feature description file, normalised."""
    # The description file is not UTF-8 (it contains a stray 0x92 byte).
    features = pd.read_csv(data_dir / "NUSW-NB15_features.csv", encoding="latin-1")
    return [name.strip().lower().replace(" ", "") for name in features["Name"]]


def parse_port(value):
    """Port as int. Accepts '80' and '0x0050'. Returns None for '-' or blank."""
    if pd.isna(value):
        return None
    value = value.strip()
    if value in ("", "-"):
        return None
    return int(value, 16) if value.lower().startswith("0x") else int(value)


def to_numeric_strict(series):
    """Convert to numbers; blanks become NaN, anything else unparsable is an error."""
    stripped = series.str.strip()
    numbers = pd.to_numeric(stripped, errors="coerce")
    unparsable = numbers.isna() & stripped.notna() & (stripped != "")
    if unparsable.any():
        examples = stripped[unparsable].unique()[:5]
        raise ValueError(f"column {series.name}: unparsable values {examples}")
    return numbers


def read_raw(data_dir=DATA_DIR):
    """Read the four CSVs as strings, with a source_file column."""
    names = column_names(data_dir)
    parts = []
    for i in range(1, 5):
        # utf-8-sig strips the byte-order mark at the start of file 1.
        part = pd.read_csv(data_dir / f"UNSW-NB15_{i}.csv", header=None,
                           names=names, dtype=str, encoding="utf-8-sig")
        part["source_file"] = i
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def clean(raw):
    df = pd.DataFrame(index=raw.index)
    for col in raw.columns:
        if col in STRING_COLUMNS or col == "source_file":
            df[col] = raw[col]
        elif col in PORT_COLUMNS:
            df[col] = raw[col].map(parse_port).astype("Int64")
        else:
            df[col] = to_numeric_strict(raw[col])

    cat = df["attack_cat"].str.strip().replace({"Backdoors": "Backdoor"})
    df["attack_cat"] = cat.fillna("Normal")
    df["label"] = df["label"].astype(int)

    # Sanity check: attack_cat and label must agree.
    mismatch = (df["attack_cat"] == "Normal") != (df["label"] == 0)
    if mismatch.any():
        raise ValueError(f"{mismatch.sum()} rows where attack_cat and label disagree")

    for col in ["srcip", "dstip", "proto", "state", "service", "attack_cat"]:
        df[col] = df[col].astype("category")
    return df


def load_flows(data_dir=DATA_DIR, use_cache=True):
    """All flows, cleaned, in CSV order (CSV order must never be used as time)."""
    data_dir = Path(data_dir)
    cache = data_dir / CACHE_FILE.name
    if use_cache and cache.exists():
        return pd.read_pickle(cache)
    df = clean(read_raw(data_dir))
    df.to_pickle(cache)
    return df


def chronological_order(df, seed=0):
    """Sort flows by stime, then ltime, then a seeded random number.

    CSV row order is never used. The returned frame has a fresh 0..n-1 index,
    so a row's position is its place in time.
    """
    rng = np.random.default_rng(seed)
    df = df.assign(tiebreak=rng.random(len(df)))
    df = df.sort_values(["stime", "ltime", "tiebreak"]).reset_index(drop=True)
    return df.drop(columns="tiebreak")


def split_flows(df, fractions=(0.7, 0.1, 0.2), seed=0, boundaries_file=None):
    """Chronological train/val/test split by flow count.

    Adds a categorical 'split' column. If boundaries_file is given, the first
    and last stime of each part are saved there as UTC timestamps.
    """
    df = chronological_order(df, seed)
    n = len(df)
    n_train, n_val = int(fractions[0] * n), int(fractions[1] * n)
    sizes = [n_train, n_val, n - n_train - n_val]
    df["split"] = pd.Categorical(np.repeat(SPLITS, sizes), categories=SPLITS)

    if boundaries_file is not None:
        bounds = {}
        for name in SPLITS:
            part = df.stime[df.split == name]
            bounds[name] = {
                "first_stime_utc": str(pd.to_datetime(part.min(), unit="s", utc=True)),
                "last_stime_utc": str(pd.to_datetime(part.max(), unit="s", utc=True)),
                "flows": int(len(part)),
            }
        bounds["seed"] = seed
        bounds["fractions"] = list(fractions)
        Path(boundaries_file).write_text(json.dumps(bounds, indent=2))
    return df


if __name__ == "__main__":
    flows = load_flows(use_cache=False)
    print(f"{len(flows):,} flows, {flows['label'].sum():,} attacks")
    print(flows.dtypes.to_string())
