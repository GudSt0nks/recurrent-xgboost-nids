"""No-learning host baselines (B0, B2, B3) and dataset diagnostics for UNSW-NB15.

Diagnostics describe the data only. They train nothing and choose nothing.
Run: python host_baselines.py diagnostics
Writes results/diagnostics/report.txt plus CSV tables.

Note: the "candidate split" section sorts by stime only to show what a
70/10/20 split by flow count would look like. It is NOT the project's split
(that still needs the tie-break rule and a decision in notes/decisions.md).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import count_high_so_far, ewma_so_far
from src.load_split import load_flows

OUT_DIR = Path(__file__).resolve().parent / "results" / "diagnostics"
ATTACKER_PREFIX = "175.45.176."
GAP_SECONDS = 3600  # a pause longer than this starts a new capture session

# Columns that are never model inputs (IDs, timestamps, labels, bookkeeping).
NON_FEATURES = ["srcip", "sport", "dstip", "dsport", "stime", "ltime",
                "attack_cat", "label", "source_file"]


def prefix_rule_scores(df):
    """B0: 1 if srcip is in the known attacker /24, else 0. Uses the IP only
    as a diagnostic of how much host identity alone explains."""
    return df.srcip.astype(str).str.startswith(ATTACKER_PREFIX).to_numpy().astype(float)


def sticky_scores(history, p1, k_alerts, threshold=0.5):
    """B2: once a host has had k_alerts finished flows with p1 > threshold,
    every later flow of that host scores 1; otherwise the flow keeps its p1."""
    flagged = count_high_so_far(history, p1, threshold) >= k_alerts
    return np.where(flagged, 1.0, p1)


def ewma_scores(history, p1, alpha):
    """B3: EWMA of p1 over the host's earlier finished flows, updated with the
    current flow's own p1: alpha * p1_t + (1 - alpha) * EWMA_before_t."""
    before = ewma_so_far(history, p1, alpha)
    return np.where(np.isnan(before), p1, alpha * p1 + (1 - alpha) * before)


def utc(seconds):
    return pd.to_datetime(seconds, unit="s", utc=True)


class Report:
    """Prints sections and also collects them into report.txt."""

    def __init__(self):
        self.lines = []

    def section(self, title):
        self.add(f"\n=== {title} ===")

    def add(self, text):
        print(text)
        self.lines.append(str(text))

    def table(self, df, name):
        """Show a table and save it as CSV."""
        self.add(df.to_string())
        df.to_csv(OUT_DIR / f"{name}.csv")

    def save(self):
        (OUT_DIR / "report.txt").write_text("\n".join(self.lines) + "\n")


def overview(df, rep):
    rep.section("Overview")
    rep.add(f"flows: {len(df):,}   attacks: {df.label.sum():,}   "
            f"attack rate: {df.label.mean():.4f}")
    rep.add(f"time range (UTC): {utc(df.stime.min())} .. {utc(df.ltime.max())}")
    per_cat = df.attack_cat.value_counts().rename("flows").to_frame()
    per_cat["share"] = per_cat.flows / len(df)
    rep.table(per_cat, "attack_categories")


def capture_sessions(df, rep):
    """Find pauses > GAP_SECONDS in stime and summarise each session."""
    rep.section(f"Capture sessions (gap > {GAP_SECONDS}s)")
    starts = df.stime.sort_values().reset_index(drop=True)
    session_id = (starts.diff() > GAP_SECONDS).cumsum()
    bounds = starts.groupby(session_id).agg(["min", "max", "count"])
    # Assign every flow to the session whose time range contains its stime.
    flow_session = pd.cut(df.stime, bins=[-1] + list(bounds["max"]),
                          labels=bounds.index).astype(int)
    table = df.groupby(flow_session).agg(
        start=("stime", "min"), end=("stime", "max"),
        flows=("label", "size"), attacks=("label", "sum"))
    table["attack_rate"] = table.attacks / table.flows
    table["start"] = utc(table.start)
    table["end"] = utc(table.end)
    rep.table(table, "capture_sessions")

    hourly = df.groupby(df.stime // 3600 * 3600).agg(
        flows=("label", "size"), attacks=("label", "sum"))
    hourly.index = utc(hourly.index)
    hourly.to_csv(OUT_DIR / "hourly_timeline.csv")
    rep.add(f"(hourly counts written to hourly_timeline.csv, {len(hourly)} hours)")

    files = df.groupby("source_file").agg(
        first_stime=("stime", "min"), last_stime=("stime", "max"),
        flows=("label", "size"), attacks=("label", "sum"))
    files["first_stime"] = utc(files.first_stime)
    files["last_stime"] = utc(files.last_stime)
    rep.table(files, "source_files")


def candidate_split(df, rep):
    """What a 70/10/20 split by flow count (sorted by stime) would contain."""
    rep.section("Candidate 70/10/20 split by flow count (for discussion only)")
    order = df.sort_values("stime", kind="stable")
    n = len(order)
    cuts = [0, int(0.7 * n), int(0.8 * n), n]
    rows = {}
    for name, lo, hi in zip(["train", "val", "test"], cuts[:-1], cuts[1:]):
        part = order.iloc[lo:hi]
        rows[name] = {"start": utc(part.stime.min()), "end": utc(part.stime.max()),
                      "flows": len(part), "attacks": part.label.sum(),
                      "attack_rate": part.label.mean()}
    rep.table(pd.DataFrame(rows).T, "candidate_split")

    # Boundary ties: flows with the same stime on both sides of a cut.
    for cut in cuts[1:-1]:
        t = order.stime.iloc[cut]
        rep.add(f"cut at {utc(t)}: {(order.stime == t).sum()} flows share that stime")

    part_of = pd.Series(pd.cut(range(n), bins=cuts, right=False,
                               labels=["train", "val", "test"]), index=order.index)
    by_cat = pd.crosstab(order.attack_cat, part_of.loc[order.index])
    rep.table(by_cat, "candidate_split_by_category")


def hosts(df, rep):
    rep.section("Source hosts")
    per_host = df.groupby("srcip", observed=True).agg(
        flows=("label", "size"), attacks=("label", "sum"))
    per_host["attack_rate"] = per_host.attacks / per_host.flows
    attacking = per_host[per_host.attacks > 0]
    rep.add(f"distinct srcip: {len(per_host):,}   with >=1 attack: {len(attacking):,}")

    from_prefix = df.srcip.astype(str).str.startswith(ATTACKER_PREFIX)
    rep.add(f"attacks from {ATTACKER_PREFIX}0/24: "
            f"{df.label[from_prefix].sum():,} of {df.label.sum():,} "
            f"({df.label[from_prefix].mean() if from_prefix.any() else 0:.4f} "
            f"attack rate inside the prefix)")
    rep.add(f"normal flows from {ATTACKER_PREFIX}0/24: "
            f"{((df.label == 0) & from_prefix).sum():,}")
    rep.table(attacking.sort_values("attacks", ascending=False).head(20),
              "top_attacking_hosts")

    outside = df[(df.label == 1) & ~from_prefix]
    rep.add(f"attacks NOT from {ATTACKER_PREFIX}0/24: {len(outside):,}")
    if len(outside):
        rep.table(outside.attack_cat.value_counts().to_frame("attacks"),
                  "attacks_outside_prefix")

    rep.add("flows per host (quantiles):")
    rep.add(per_host.flows.describe(percentiles=[.5, .9, .99]).to_string())


def timing(df, rep):
    rep.section("Timestamps (relevant for causal context and tie-breaks)")
    rep.add(f"stime/ltime are whole seconds: "
            f"{(df.stime % 1 == 0).all() and (df.ltime % 1 == 0).all()}")
    rep.add(f"ltime < stime (inconsistent): {(df.ltime < df.stime).sum():,}")
    rep.add(f"ltime == stime: {(df.ltime == df.stime).mean():.4f} of flows")
    same_host_tie = df.duplicated(["srcip", "stime"], keep=False)
    rep.add(f"flows sharing (srcip, stime) with another flow: {same_host_tie.mean():.4f}")
    full_tie = df.duplicated(["srcip", "stime", "ltime"], keep=False)
    rep.add(f"flows sharing (srcip, stime, ltime): {full_tie.mean():.4f}"
            "  <- order decided only by the seeded random tie-break")
    rep.add(f"  ...of those, attack flows: {df.label[full_tie].mean():.4f}")


def missing_values(df, rep):
    rep.section("Missing values by source file")
    cols = [c for c in df.columns if df[c].isna().any()]
    table = df[cols].isna().groupby(df.source_file).mean()
    rep.table(table, "missing_by_file")
    rep.add("attack rate among flows with / without missing ct_ftp_cmd:")
    rep.add(df.groupby(df.ct_ftp_cmd.isna()).label.mean().to_string())
    rep.add("is_ftp_login values (documented as binary):")
    rep.add(df.is_ftp_login.value_counts(dropna=False).to_string())


def ttl(df, rep):
    rep.section("TTL values vs label (possible shortcut feature)")
    for col in ["sttl", "dttl"]:
        table = df.groupby(col).agg(flows=("label", "size"), attack_rate=("label", "mean"))
        table = table.sort_values("flows", ascending=False).head(10)
        rep.add(f"-- {col} (10 most common values)")
        rep.table(table, f"ttl_{col}")


def duplicates(df, rep):
    rep.section("Duplicate feature vectors (ignoring IDs, ports, timestamps)")
    features = [c for c in df.columns if c not in NON_FEATURES]
    dup = df.duplicated(features, keep=False)
    rep.add(f"flows whose feature vector appears more than once: {dup.mean():.4f}")
    groups = df[dup].groupby(features, observed=True, dropna=False).label.agg(["min", "max"])
    conflicting = (groups["min"] != groups["max"]).sum()
    rep.add(f"duplicate groups: {len(groups):,}, with conflicting labels: {conflicting:,}")


def run_diagnostics():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_flows()
    rep = Report()
    for step in [overview, capture_sessions, candidate_split, hosts,
                 timing, missing_values, ttl, duplicates]:
        step(df, rep)
    rep.save()
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["diagnostics"])
    args = parser.parse_args()
    if args.command == "diagnostics":
        run_diagnostics()
