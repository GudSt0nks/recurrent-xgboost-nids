"""Sanity checks for the candidate chronological 70/10/20 split.

Diagnostics only: trains nothing, chooses nothing. It describes what the
candidate split (by flow count, ordered by stime, then ltime, then a seeded
random number) would contain, so the split decision in notes/decisions.md
can be made with the numbers in front of us.

Run: python -m src.split_check
Writes results/split_check/report.txt plus CSV tables.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.load_split import load_flows

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "split_check"
SEED = 0
FRACTIONS = (0.7, 0.1, 0.2)
SPLITS = ["train", "val", "test"]
ATTACKER_PREFIX = "175.45.176."
DAY2_START = pd.Timestamp("2015-02-01", tz="UTC").timestamp()  # gap between the two capture days
NON_FEATURES = ["srcip", "sport", "dstip", "dsport", "stime", "ltime",
                "attack_cat", "label", "source_file"]


class Report:
    def __init__(self):
        self.lines = []

    def section(self, title):
        self.add(f"\n=== {title} ===")

    def add(self, text):
        print(text)
        self.lines.append(str(text))

    def table(self, df, name):
        self.add(df.to_string())
        df.to_csv(OUT_DIR / f"{name}.csv")

    def save(self):
        (OUT_DIR / "report.txt").write_text("\n".join(self.lines) + "\n")


def utc(seconds):
    return pd.to_datetime(seconds, unit="s", utc=True)


def candidate_split(df):
    """Order flows by (stime, ltime, seeded random) and cut by flow count."""
    rng = np.random.default_rng(SEED)
    df = df.assign(tiebreak=rng.random(len(df)))
    df = df.sort_values(["stime", "ltime", "tiebreak"]).reset_index(drop=True)
    n = len(df)
    cuts = np.cumsum([0] + [int(f * n) for f in FRACTIONS[:-1]] + [n])
    cuts[-1] = n
    df["split"] = pd.Categorical(
        np.repeat(SPLITS, np.diff(cuts)), categories=SPLITS, ordered=True)
    return df


def balance(df, rep):
    rep.section("Class and attack-category balance per split")
    t = df.groupby("split", observed=True).agg(
        start=("stime", "min"), end=("stime", "max"),
        flows=("label", "size"), attacks=("label", "sum"))
    t["attack_rate"] = t.attacks / t.flows
    t["start"], t["end"] = utc(t.start), utc(t.end)
    rep.table(t, "per_split")

    counts = pd.crosstab(df.attack_cat, df.split)
    share = counts / counts.sum()
    rep.add("-- flow counts per category")
    rep.table(counts, "category_counts")
    rep.add("-- share of the split's flows")
    rep.table(share.round(5), "category_share")
    rep.add("-- share of the split's attacks (Normal left out)")
    att = counts.drop(index="Normal")
    rep.table((att / att.sum()).round(4), "category_share_of_attacks")

    day = np.where(df.stime < DAY2_START, "day1 (Jan 22)", "day2 (Feb 18)")
    rep.add("-- flows per capture day")
    rep.table(pd.crosstab(day, df.split), "capture_day")
    rep.add("-- attack rate per capture day")
    rep.table(df.groupby([day, "split"], observed=True).label.mean()
              .unstack().round(4), "capture_day_attack_rate")


def boundaries(df, rep):
    rep.section("Time boundaries (overlap between splits)")
    for a, b in [("train", "val"), ("val", "test")]:
        left, right = df[df.split == a], df[df.split == b]
        cut = right.stime.min()
        rep.add(f"{a}/{b}: last {a} stime {utc(left.stime.max())}, "
                f"first {b} stime {utc(cut)}")
        same = (left.stime == cut).sum()
        rep.add(f"  {a} flows with stime == first {b} stime: {same}")
        straddle = left.ltime >= cut
        rep.add(f"  {a} flows still running at the cut (ltime >= cut): "
                f"{straddle.sum():,} (attacks {left.label[straddle].sum():,}), "
                f"max ltime {utc(left.ltime.max())}")


def hosts(df, rep):
    rep.section("Source hosts per split")
    df = df.assign(srcip=df.srcip.astype(str))
    seen = {s: set(df.srcip[df.split == s]) for s in SPLITS}
    for s in ["val", "test"]:
        new = seen[s] - seen["train"]
        n_new = df.srcip[df.split == s].isin(new).sum()
        rep.add(f"{s}: {len(seen[s])} hosts, {len(new)} not seen in train "
                f"({n_new:,} flows)")
    rep.add(f"hosts in all three splits: {len(seen['train'] & seen['val'] & seen['test'])}")

    attacker = df.srcip.str.startswith(ATTACKER_PREFIX)
    t = df[attacker].groupby(["srcip", "split"], observed=True).agg(
        flows=("label", "size"), attack_rate=("label", "mean")).unstack()
    rep.add(f"-- hosts in {ATTACKER_PREFIX}0/24: flows and attack rate per split")
    rep.table(t.round(4), "attacker_hosts")

    t = df.groupby("split", observed=True).apply(
        lambda g: pd.Series({
            "attacks_from_prefix": g.label[attacker.loc[g.index]].sum(),
            "attacks_total": g.label.sum(),
            "normal_from_prefix": ((g.label == 0) & attacker.loc[g.index]).sum(),
            "prefix_attack_rate": g.label[attacker.loc[g.index]].mean(),
        }), include_groups=False)
    rep.add("-- if the model just learned 'srcip in prefix': precision = prefix_attack_rate, recall = 1")
    rep.table(t, "prefix_rule")


def duplicates(df, rep):
    rep.section("Exact duplicate feature vectors across splits")
    features = [c for c in df.columns if c not in NON_FEATURES + ["split", "tiebreak"]]
    rep.add(f"feature columns compared: {len(features)}")
    key = pd.util.hash_pandas_object(df[features], index=False)
    train_keys = set(key[df.split == "train"])
    train_label = df[df.split == "train"].groupby(key[df.split == "train"]).label.agg(["min", "max"])
    for s in ["val", "test"]:
        part = df.split == s
        in_train = key[part].isin(train_keys)
        rep.add(f"{s}: {in_train.mean():.4f} of flows have an identical vector in train "
                f"(normal {in_train[df.label[part] == 0].mean():.4f}, "
                f"attack {in_train[df.label[part] == 1].mean():.4f})")
        lab = train_label.reindex(key[part][in_train])
        y = df.label[part][in_train].to_numpy()
        conflict = ~((lab["min"].to_numpy() == y) & (lab["max"].to_numpy() == y))
        rep.add(f"  ...of those, label differs from (some) train copy: {conflict.mean():.4f}")
        by_cat = df[part][in_train.to_numpy()].attack_cat.value_counts()
        rep.add(f"  duplicated attack flows by category: "
                f"{by_cat.drop('Normal', errors='ignore').to_dict()}")


def shift(df, rep):
    rep.section("Distribution shift train -> test (KS statistic per numeric feature)")
    rep.add("Computed separately for normal and attack flows, so a change in the")
    rep.add("attack rate alone does not show up as shift. 0 = same, 1 = disjoint.")
    numeric = [c for c in df.columns if c not in NON_FEATURES + ["split", "tiebreak"]
               and pd.api.types.is_numeric_dtype(df[c])]
    rows = {}
    for col in numeric:
        row = {}
        for name, lab in [("normal", 0), ("attack", 1)]:
            a = df[col][(df.split == "train") & (df.label == lab)].dropna()
            b = df[col][(df.split == "test") & (df.label == lab)].dropna()
            row[f"ks_{name}"] = ks_2samp(a, b).statistic if len(a) and len(b) else np.nan
        row["missing_train"] = df[col][df.split == "train"].isna().mean()
        row["missing_test"] = df[col][df.split == "test"].isna().mean()
        rows[col] = row
    t = pd.DataFrame(rows).T.sort_values("ks_normal", ascending=False).round(4)
    rep.table(t, "ks_shift")

    rep.add("-- categorical features: share of top values per split (all flows)")
    for col in ["proto", "service", "state"]:
        top = df[col].value_counts().index[:6]
        t = pd.crosstab(df[col], df.split, normalize="columns").loc[top].round(4)
        rep.add(f"{col}:")
        rep.table(t, f"share_{col}")

    rep.add("-- sttl among normal flows per split (TTL is a known shortcut)")
    normal = df[df.label == 0]
    t = pd.crosstab(normal.sttl, normal.split, normalize="columns")
    rep.table(t.loc[t.max(axis=1) > 0.005].round(4), "sttl_normal")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = Report()
    df = candidate_split(load_flows())
    rep.add(f"candidate split: fractions {FRACTIONS}, order (stime, ltime, rng seed {SEED})")
    for step in [balance, boundaries, hosts, duplicates, shift]:
        step(df, rep)
    rep.save()
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
