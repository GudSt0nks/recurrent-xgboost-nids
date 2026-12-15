"""Flow features and causal per-host context features.

Context for flow t uses only flows of the same srcip that had already
finished before t started (ltime < stime_t). Among those, "the last k" are
the k with the latest ltime (ties broken by the global time order).

All functions expect a frame in chronological order with index 0..n-1
(see load_split.chronological_order).
"""
import numpy as np
import pandas as pd

# Never model inputs: IDs, ports, timestamps, labels, bookkeeping.
ID_AND_TIME = ["srcip", "sport", "dstip", "dsport", "stime", "ltime",
               "attack_cat", "label", "source_file", "split"]
# Missingness follows the source CSV file, not the traffic (see split_check).
FILE_ARTEFACTS = ["is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd"]
# TTL values act like a host fingerprint (sttl=254 -> 90% attacks).
TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]

CONTEXT_COLUMNS = ["ctx_mean", "ctx_max", "ctx_n_high", "ctx_n", "ctx_gap"]


def flow_feature_names(df, drop_ttl=False):
    dropped = set(ID_AND_TIME + FILE_ARTEFACTS + (TTL_FEATURES if drop_ttl else []))
    return [c for c in df.columns if c not in dropped]


class HostHistory:
    """For each flow, where its host's already-finished flows sit.

    Finished flows are sorted by (host, ltime, time order). For flow i,
    its host's finished flows with ltime < stime_i are the positions
    start[i] .. end[i]-1 in that sorted order.
    """

    def __init__(self, df):
        n = len(df)
        self.host = df.srcip.cat.codes.to_numpy().astype(np.int64)
        ltime = df.ltime.to_numpy().astype(np.int64)
        stime = df.stime.to_numpy().astype(np.int64)
        self.order = np.lexsort((np.arange(n), ltime, self.host))
        self.sorted_host = self.host[self.order]
        self.sorted_ltime = ltime[self.order]
        big = np.int64(2**32)  # larger than any timestamp in the data
        key = self.sorted_host * big + self.sorted_ltime
        self.start = np.searchsorted(self.sorted_host, self.host, side="left")
        self.end = np.searchsorted(key, self.host * big + stime, side="left")
        self.stime = stime

    def window_start(self, k):
        return np.maximum(self.start, self.end - k)

    def last_value(self, sorted_values):
        """Value at the host's most recent finished flow (NaN if none)."""
        has_prev = self.end > self.start
        out = np.full(len(self.end), np.nan)
        out[has_prev] = sorted_values[self.end[has_prev] - 1]
        return out


def _cumsum0(x):
    return np.concatenate([[0.0], np.cumsum(x)])


def context_features(history, score, k, threshold=0.5):
    """Summaries of `score` over the last k finished flows of the same host.

    score: one value per flow (NaN allowed, e.g. flows with no OOF score).
    Returns a DataFrame with CONTEXT_COLUMNS.
    """
    s = np.asarray(score, dtype=float)[history.order]
    valid = ~np.isnan(s)
    lo, hi = history.window_start(k), history.end

    sums = _cumsum0(np.where(valid, s, 0.0))
    counts = _cumsum0(valid)
    highs = _cumsum0(valid & (s > threshold))
    n_valid = counts[hi] - counts[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (sums[hi] - sums[lo]) / n_valid

    rolling_max = (pd.Series(s).groupby(history.sorted_host)
                   .rolling(k, min_periods=1).max().to_numpy())
    last_ltime = history.last_value(history.sorted_ltime.astype(float))

    return pd.DataFrame({
        "ctx_mean": mean,
        "ctx_max": history.last_value(rolling_max),
        "ctx_n_high": highs[hi] - highs[lo],
        "ctx_n": (hi - lo).astype(float),
        "ctx_gap": history.stime - last_ltime,
    })


def count_high_so_far(history, score, threshold=0.5):
    """Number of the host's finished flows (all time) with score > threshold."""
    s = np.asarray(score, dtype=float)[history.order]
    highs = _cumsum0(~np.isnan(s) & (s > threshold))
    return highs[history.end] - highs[history.start]


def ewma_so_far(history, score, alpha):
    """EWMA of score over the host's finished flows, before this flow."""
    s = pd.Series(np.asarray(score, dtype=float)[history.order])
    ewma = (s.groupby(history.sorted_host)
            .transform(lambda x: x.ewm(alpha=alpha, adjust=False, ignore_na=True).mean())
            .to_numpy())
    return history.last_value(ewma)


def shuffle_within(df, score, seed):
    """Control: permute scores within (host, split). Keeps each host's mix of
    scores but destroys their order in time. Note: this lets later scores of
    the same split appear in a flow's context, so it is not causal."""
    rng = np.random.default_rng(seed)
    out = np.asarray(score, dtype=float).copy()
    for idx in df.groupby(["srcip", "split"], observed=True).indices.values():
        out[idx] = out[rng.permutation(idx)]
    return out
