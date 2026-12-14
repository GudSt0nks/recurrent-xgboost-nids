"""Check the vectorised context features against a slow, obvious version."""
import numpy as np
import pandas as pd

from src.features import HostHistory, context_features, count_high_so_far, ewma_so_far


def random_flows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    stime = np.sort(rng.integers(0, 200, n))
    df = pd.DataFrame({
        "srcip": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        "stime": stime,
        "ltime": stime + rng.integers(0, 10, n) * (rng.random(n) < 0.4),
    })
    score = rng.random(n)
    score[rng.random(n) < 0.1] = np.nan
    return df, score


def slow_context(df, score, k):
    rows = []
    for i in range(len(df)):
        same = (df.srcip == df.srcip[i]) & (df.ltime < df.stime[i])
        prev = df[same].assign(s=score[same.to_numpy()], pos=np.flatnonzero(same))
        prev = prev.sort_values(["ltime", "pos"]).tail(k)
        s = prev.s.dropna()
        rows.append({
            "ctx_mean": s.mean() if len(s) else np.nan,
            "ctx_max": s.max() if len(s) else np.nan,
            "ctx_n_high": float((s > 0.5).sum()),
            "ctx_n": float(len(prev)),
            "ctx_gap": df.stime[i] - prev.ltime.iloc[-1] if len(prev) else np.nan,
        })
    return pd.DataFrame(rows)


def test_context_matches_slow_version():
    df, score = random_flows()
    history = HostHistory(df)
    for k in [1, 3, 10]:
        fast = context_features(history, score, k)
        pd.testing.assert_frame_equal(fast, slow_context(df, score, k), check_dtype=False)


def test_counts_and_ewma():
    df, score = random_flows(seed=1)
    history = HostHistory(df)
    big = slow_context(df, score, len(df))
    np.testing.assert_allclose(count_high_so_far(history, score), big.ctx_n_high)

    ewma = ewma_so_far(history, score, alpha=0.3)
    for i in range(len(df)):
        same = (df.srcip == df.srcip[i]) & (df.ltime < df.stime[i])
        prev = pd.DataFrame({"l": df.ltime[same], "pos": np.flatnonzero(same),
                             "s": score[same.to_numpy()]}).sort_values(["l", "pos"])
        expected = (prev.s.ewm(alpha=0.3, adjust=False, ignore_na=True).mean().iloc[-1]
                    if len(prev) else np.nan)
        np.testing.assert_allclose(ewma[i], expected)


def test_no_future_flows_in_context():
    df, score = random_flows(seed=2)
    history = HostHistory(df)
    ctx = context_features(history, score, 1000)
    assert (ctx.ctx_gap.dropna() > 0).all()  # last finished flow ended before stime
