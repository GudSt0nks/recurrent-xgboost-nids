"""Load the raw UNSW-NB15 CSVs (UNSW-NB15_1..4.csv) into one DataFrame.

Only loading and cleaning lives here for now. No sorting, no splitting:
the chronological split and tie-breaking are part of the method and get
added once the design decisions in notes/decisions.md are made.

Cleaning done here (and nothing else):
  - column names from NUSW-NB15_features.csv, lowercased, spaces removed
  - ports: parse decimal and hex ("0xcc09"); "-" becomes missing
  - numeric columns: blanks (" ") become NaN. NaN is NOT filled here,
    because how to treat it is a design decision (see diagnostics).
  - attack_cat: strip whitespace, "Backdoors" -> "Backdoor", NaN -> "Normal"
  - source_file (1..4): kept for diagnostics only, never a model feature
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / "flows_clean.pkl"

STRING_COLUMNS = ["srcip", "dstip", "proto", "state", "service", "attack_cat"]
PORT_COLUMNS = ["sport", "dsport"]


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


if __name__ == "__main__":
    flows = load_flows(use_cache=False)
    print(f"{len(flows):,} flows, {flows['label'].sum():,} attacks")
    print(flows.dtypes.to_string())
