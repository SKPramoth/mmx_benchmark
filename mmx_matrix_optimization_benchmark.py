import time
import tracemalloc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional dependencies
try:
    from numba import jit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

np.set_printoptions(suppress=True)


def generate_hcp_promo_data(
    num_hcps=5,
    num_months=24,
    num_channels=5,
    num_segments=3,
    random_seed=42
):
    np.random.seed(random_seed)
    hcp_ids = [f"HCP_{i+1}" for i in range(num_hcps)]
    months = pd.date_range(start="2024-01-01", periods=num_months, freq="MS")
    channels = [f"Channel_{i+1}" for i in range(num_channels)]
    segments = [f"Segment_{i+1}" for i in range(num_segments)]

    index = pd.MultiIndex.from_product([hcp_ids, months], names=["hcp_id", "month"])
    df = pd.DataFrame(index=index).reset_index()

    # Assign each HCP to a segment
    hcp_segment = {hcp: segments[i % num_segments] for i, hcp in enumerate(hcp_ids)}
    df["segment"] = df["hcp_id"].map(hcp_segment)

    for channel in channels:
        df[channel] = np.random.poisson(lam=3, size=len(df))

    channel_weights = {
        channel: np.random.uniform(0.5, 2.0)
        for channel in channels
    }

    hcp_baseline = {
        hcp: np.random.uniform(50, 200)
        for hcp in hcp_ids
    }

    df["baseline_sales"] = df["hcp_id"].map(hcp_baseline)
    df["promo_impact"] = 0
    for channel in channels:
        df["promo_impact"] += df[channel] * channel_weights[channel]

    noise = np.random.normal(0, 10, size=len(df))
    df["sales"] = df["baseline_sales"] + df["promo_impact"] + noise
    df = df.sort_values(["segment", "hcp_id", "month"]).reset_index(drop=True)

    return df, channel_weights


def generate_adstock_matrix(a, n):
    i, j = np.indices((n, n))
    return np.where(j >= i, a ** (j - i), 0)


def saturation_log(x, coef=0.3):
    return coef * np.log1p(x)


def method_numpy_matmul(activity_matrix, adstock_matrix):
    return activity_matrix @ adstock_matrix


def method_pandas_dot(activity_df, adstock_matrix):
    return activity_df.dot(adstock_matrix).to_numpy()


def method_recursive_adstock(activity_matrix, a):
    # O(H * M) using recurrence: y_t = x_t + a * y_{t-1}
    h, m = activity_matrix.shape
    out = np.zeros_like(activity_matrix, dtype=activity_matrix.dtype)
    out[:, 0] = activity_matrix[:, 0]
    for t in range(1, m):
        out[:, t] = activity_matrix[:, t] + a * out[:, t - 1]
    return out


if NUMBA_AVAILABLE:
    @jit(nopython=True)
    def method_numba_loop(activity_matrix, adstock_matrix):
        h, m = activity_matrix.shape
        result = np.zeros_like(activity_matrix)
        for i in range(h):
            for j in range(m):
                acc = 0.0
                for k in range(j + 1):
                    acc += activity_matrix[i, k] * adstock_matrix[k, j]
                result[i, j] = acc
        return result


def method_torch(activity_matrix, adstock_matrix, device="cpu"):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch not available")
    activity_tensor = torch.from_numpy(activity_matrix).to(device)
    adstock_tensor = torch.from_numpy(adstock_matrix).to(device)
    result = activity_tensor @ adstock_tensor
    return result.cpu().numpy()


def _run_method(
    method_fn,
    decomp,
    adstock_matrix,
    adstock_rate=None,
    device=None,
    activity_df=None
):
    if method_fn == method_recursive_adstock:
        return method_fn(decomp, adstock_rate)
    if method_fn == method_torch:
        return method_fn(decomp, adstock_matrix, device=device)
    if method_fn == method_pandas_dot:
        if activity_df is None:
            activity_df = pd.DataFrame(decomp)
        return method_fn(activity_df, adstock_matrix)
    return method_fn(decomp, adstock_matrix)


def build_segment_channel_matrices(df, channels):
    matrices = {}
    for segment, seg_df in df.groupby("segment"):
        seg_mats = []
        for channel in channels:
            mat = seg_df.pivot(index="hcp_id", columns="month", values=channel).to_numpy()
            seg_mats.append(mat)
        matrices[segment] = seg_mats
    return matrices


def _decompose_national_activity(activity_matrix, national_activity):
    # Normalize to weights, then scale by national activity
    mat = activity_matrix.astype(np.float32, copy=False)
    denom = np.sum(mat)
    if denom == 0:
        return np.zeros_like(mat, dtype=np.float32)
    return (mat / denom) * national_activity


def run_multi_segment_channel(
    method_fn,
    df,
    channels,
    adstock_matrix,
    adstock_rate=None,
    device=None,
    national_activity=1000.0
):
    matrices = build_segment_channel_matrices(df, channels)
    total = 0.0
    for _, seg_mats in matrices.items():
        for mat in seg_mats:
            decomp = _decompose_national_activity(mat, national_activity)
            activity_df = None
            if method_fn == method_pandas_dot:
                activity_df = pd.DataFrame(decomp)
            out = _run_method(
                method_fn,
                decomp,
                adstock_matrix,
                adstock_rate=adstock_rate,
                device=device,
                activity_df=activity_df
            )
            total += float(np.sum(saturation_log(out)))
    return total


def generate_response_curves(
    method_fn,
    df,
    channels,
    adstock_matrix,
    adstock_rate=None,
    device=None,
    national_activity_values=None
):
    if national_activity_values is None:
        national_activity_values = [500, 1000, 1500, 2000]
    matrices = build_segment_channel_matrices(df, channels)
    rows = []
    for national_activity in national_activity_values:
        for segment, seg_mats in matrices.items():
            for ch_idx, mat in enumerate(seg_mats):
                channel = channels[ch_idx]
                decomp = _decompose_national_activity(mat, national_activity)
                activity_df = None
                if method_fn == method_pandas_dot:
                    activity_df = pd.DataFrame(decomp)
                out = _run_method(
                    method_fn,
                    decomp,
                    adstock_matrix,
                    adstock_rate=adstock_rate,
                    device=device,
                    activity_df=activity_df
                )
                response = float(np.sum(saturation_log(out)))
                rows.append({
                    "NationalActivity": national_activity,
                    "Segment": segment,
                    "Channel": channel,
                    "Response": response
                })
    return pd.DataFrame(rows)


def run_response_curve_sweep(
    method_fn,
    df,
    channels,
    adstock_matrix,
    adstock_rate=None,
    device=None,
    national_activity_values=None
):
    curves_df = generate_response_curves(
        method_fn,
        df,
        channels,
        adstock_matrix,
        adstock_rate=adstock_rate,
        device=device,
        national_activity_values=national_activity_values
    )
    return float(curves_df["Response"].sum())


def verify_correctness():
    num_hcps = 60
    num_months = 12
    num_channels = 3
    num_segments = 2
    adstock_rate = 0.5
    dtype = np.float32

    df, _ = generate_hcp_promo_data(
        num_hcps=num_hcps,
        num_months=num_months,
        num_channels=num_channels,
        num_segments=num_segments
    )
    channels = [f"Channel_{i+1}" for i in range(num_channels)]
    adstock_matrix = generate_adstock_matrix(adstock_rate, num_months).astype(dtype)
    curve_points = [400, 800, 1200]

    r_numpy = run_multi_segment_channel(method_numpy_matmul, df, channels, adstock_matrix, adstock_rate=adstock_rate)
    r_pandas = run_multi_segment_channel(method_pandas_dot, df, channels, adstock_matrix, adstock_rate=adstock_rate)
    r_recursive = run_multi_segment_channel(method_recursive_adstock, df, channels, adstock_matrix, adstock_rate=adstock_rate)

    assert np.allclose(r_numpy, r_pandas)
    assert np.allclose(r_numpy, r_recursive)

    if NUMBA_AVAILABLE:
        r_numba = run_multi_segment_channel(method_numba_loop, df, channels, adstock_matrix, adstock_rate=adstock_rate)
        assert np.allclose(r_numpy, r_numba)

    if TORCH_AVAILABLE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        r_torch = run_multi_segment_channel(method_torch, df, channels, adstock_matrix, adstock_rate=adstock_rate, device=device)
        assert np.allclose(r_numpy, r_torch)

    rc_numpy = run_response_curve_sweep(
        method_numpy_matmul,
        df,
        channels,
        adstock_matrix,
        adstock_rate=adstock_rate,
        national_activity_values=curve_points
    )
    rc_pandas = run_response_curve_sweep(
        method_pandas_dot,
        df,
        channels,
        adstock_matrix,
        adstock_rate=adstock_rate,
        national_activity_values=curve_points
    )
    rc_recursive = run_response_curve_sweep(
        method_recursive_adstock,
        df,
        channels,
        adstock_matrix,
        adstock_rate=adstock_rate,
        national_activity_values=curve_points
    )
    assert np.allclose(rc_numpy, rc_pandas)
    assert np.allclose(rc_numpy, rc_recursive)

    if NUMBA_AVAILABLE:
        rc_numba = run_response_curve_sweep(
            method_numba_loop,
            df,
            channels,
            adstock_matrix,
            adstock_rate=adstock_rate,
            national_activity_values=curve_points
        )
        assert np.allclose(rc_numpy, rc_numba)

    if TORCH_AVAILABLE:
        rc_torch = run_response_curve_sweep(
            method_torch,
            df,
            channels,
            adstock_matrix,
            adstock_rate=adstock_rate,
            device=device,
            national_activity_values=curve_points
        )
        assert np.allclose(rc_numpy, rc_torch)

    print("Correctness checks passed.")


def benchmark_method(fn, *args, repeats=10, warmup=False):
    if warmup:
        fn(*args)
    times = []
    peaks = []
    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        fn(*args)
        elapsed = time.perf_counter() - t0
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(elapsed)
        peaks.append(peak)
    return float(np.mean(times)), float(np.mean(peaks))


def run_benchmark(
    repeats=10,
    national_activity_start=1000,
    national_activity_end=2000,
    national_activity_step=100,
    include_response_curves=True
):
    results = []
    adstock_rate = 0.5
    dtype = np.float32

    scenarios = [
        {"Workload": "H=500 M=12 C=3 S=2",  "HCPs": 500,  "Months": 12, "Channels": 3,  "Segments": 2},
        {"Workload": "H=2000 M=12 C=3 S=2", "HCPs": 2000, "Months": 12, "Channels": 3,  "Segments": 2},
        {"Workload": "H=8000 M=12 C=3 S=2", "HCPs": 8000, "Months": 12, "Channels": 3,  "Segments": 2},
        {"Workload": "H=2000 M=24 C=3 S=2", "HCPs": 2000, "Months": 24, "Channels": 3,  "Segments": 2},
        {"Workload": "H=2000 M=36 C=3 S=2", "HCPs": 2000, "Months": 36, "Channels": 3,  "Segments": 2},
        {"Workload": "H=2000 M=24 C=6 S=2", "HCPs": 2000, "Months": 24, "Channels": 6,  "Segments": 2},
        {"Workload": "H=2000 M=24 C=10 S=2","HCPs": 2000, "Months": 24, "Channels": 10, "Segments": 2},
        {"Workload": "H=2000 M=24 C=6 S=4", "HCPs": 2000, "Months": 24, "Channels": 6,  "Segments": 4},
        {"Workload": "H=2000 M=24 C=6 S=8", "HCPs": 2000, "Months": 24, "Channels": 6,  "Segments": 8},
    ]

    if NUMBA_AVAILABLE:
        warmup = np.ones((2, 12), dtype=dtype)
        adstock_warm = generate_adstock_matrix(adstock_rate, 12).astype(dtype)
        method_numba_loop(warmup, adstock_warm)

    national_activity_values = list(range(
        national_activity_start,
        national_activity_end + 1,
        national_activity_step
    ))

    for sc in scenarios:
        num_hcps = sc["HCPs"]
        num_months = sc["Months"]
        num_channels = sc["Channels"]
        num_segments = sc["Segments"]

        df, _ = generate_hcp_promo_data(
            num_hcps=num_hcps,
            num_months=num_months,
            num_channels=num_channels,
            num_segments=num_segments
        )
        channels = [f"Channel_{i+1}" for i in range(num_channels)]
        adstock_matrix = generate_adstock_matrix(adstock_rate, num_months).astype(dtype)

        for national_activity in national_activity_values:
            t, peak = benchmark_method(
                run_multi_segment_channel,
                method_numpy_matmul,
                df,
                channels,
                adstock_matrix,
                adstock_rate,
                None,
                national_activity,
                repeats=repeats
            )
            results.append({
                "Method": "NumPy matmul",
                "BenchmarkType": "AdstockTotal",
                "NationalActivity": national_activity,
                "CurvePoints": 1,
                **sc,
                "Seconds": t,
                "PeakBytes": peak
            })

            t, peak = benchmark_method(
                run_multi_segment_channel,
                method_pandas_dot,
                df,
                channels,
                adstock_matrix,
                adstock_rate,
                None,
                national_activity,
                repeats=repeats
            )
            results.append({
                "Method": "Pandas dot",
                "BenchmarkType": "AdstockTotal",
                "NationalActivity": national_activity,
                "CurvePoints": 1,
                **sc,
                "Seconds": t,
                "PeakBytes": peak
            })

            t, peak = benchmark_method(
                run_multi_segment_channel,
                method_recursive_adstock,
                df,
                channels,
                adstock_matrix,
                adstock_rate,
                None,
                national_activity,
                repeats=repeats
            )
            results.append({
                "Method": "Recursive adstock",
                "BenchmarkType": "AdstockTotal",
                "NationalActivity": national_activity,
                "CurvePoints": 1,
                **sc,
                "Seconds": t,
                "PeakBytes": peak
            })

            if NUMBA_AVAILABLE:
                t, peak = benchmark_method(
                    run_multi_segment_channel,
                    method_numba_loop,
                    df,
                    channels,
                    adstock_matrix,
                    adstock_rate,
                    None,
                    national_activity,
                    repeats=repeats
                )
                results.append({
                    "Method": "Numba loop",
                    "BenchmarkType": "AdstockTotal",
                    "NationalActivity": national_activity,
                    "CurvePoints": 1,
                    **sc,
                    "Seconds": t,
                    "PeakBytes": peak
                })

            if TORCH_AVAILABLE:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                t, peak = benchmark_method(
                    run_multi_segment_channel,
                    method_torch,
                    df,
                    channels,
                    adstock_matrix,
                    adstock_rate,
                    device,
                    national_activity,
                    repeats=repeats
                )
                results.append({
                    "Method": f"Torch ({device})",
                    "BenchmarkType": "AdstockTotal",
                    "NationalActivity": national_activity,
                    "CurvePoints": 1,
                    **sc,
                    "Seconds": t,
                    "PeakBytes": peak
                })

        if include_response_curves:
            t, peak = benchmark_method(
                run_response_curve_sweep,
                method_numpy_matmul,
                df,
                channels,
                adstock_matrix,
                adstock_rate,
                None,
                national_activity_values,
                repeats=repeats
            )
            results.append({
                "Method": "NumPy matmul",
                "BenchmarkType": "ResponseCurveSweep",
                "NationalActivity": np.nan,
                "CurvePoints": len(national_activity_values),
                **sc,
                "Seconds": t,
                "PeakBytes": peak
            })

            t, peak = benchmark_method(
                run_response_curve_sweep,
                method_pandas_dot,
                df,
                channels,
                adstock_matrix,
                adstock_rate,
                None,
                national_activity_values,
                repeats=repeats
            )
            results.append({
                "Method": "Pandas dot",
                "BenchmarkType": "ResponseCurveSweep",
                "NationalActivity": np.nan,
                "CurvePoints": len(national_activity_values),
                **sc,
                "Seconds": t,
                "PeakBytes": peak
            })

            t, peak = benchmark_method(
                run_response_curve_sweep,
                method_recursive_adstock,
                df,
                channels,
                adstock_matrix,
                adstock_rate,
                None,
                national_activity_values,
                repeats=repeats
            )
            results.append({
                "Method": "Recursive adstock",
                "BenchmarkType": "ResponseCurveSweep",
                "NationalActivity": np.nan,
                "CurvePoints": len(national_activity_values),
                **sc,
                "Seconds": t,
                "PeakBytes": peak
            })

            if NUMBA_AVAILABLE:
                t, peak = benchmark_method(
                    run_response_curve_sweep,
                    method_numba_loop,
                    df,
                    channels,
                    adstock_matrix,
                    adstock_rate,
                    None,
                    national_activity_values,
                    repeats=repeats
                )
                results.append({
                    "Method": "Numba loop",
                    "BenchmarkType": "ResponseCurveSweep",
                    "NationalActivity": np.nan,
                    "CurvePoints": len(national_activity_values),
                    **sc,
                    "Seconds": t,
                    "PeakBytes": peak
                })

            if TORCH_AVAILABLE:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                t, peak = benchmark_method(
                    run_response_curve_sweep,
                    method_torch,
                    df,
                    channels,
                    adstock_matrix,
                    adstock_rate,
                    device,
                    national_activity_values,
                    repeats=repeats
                )
                results.append({
                    "Method": f"Torch ({device})",
                    "BenchmarkType": "ResponseCurveSweep",
                    "NationalActivity": np.nan,
                    "CurvePoints": len(national_activity_values),
                    **sc,
                    "Seconds": t,
                    "PeakBytes": peak
                })

    return pd.DataFrame(results)


def analyze_scaling(df, method_name, benchmark_type="AdstockTotal"):
    sub = df[
        (df["Method"] == method_name) &
        (df["BenchmarkType"] == benchmark_type)
    ].copy()
    if sub.empty:
        print(f"Method: {method_name} [{benchmark_type}]")
        print("  No rows found.")
        print()
        return
    X = np.column_stack([
        np.log(sub["HCPs"].to_numpy()),
        np.log(sub["Months"].to_numpy()),
        np.log(sub["Channels"].to_numpy()),
        np.log(sub["Segments"].to_numpy()),
        np.ones(len(sub))
    ])
    y = np.log(sub["Seconds"].to_numpy())
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    labels = ["HCPs", "Months", "Channels", "Segments", "Intercept"]
    pairs = list(zip(labels, coef))
    ranked = sorted(pairs[:-1], key=lambda x: abs(x[1]), reverse=True)
    print(f"Method: {method_name}")
    for name, val in pairs:
        print(f"  {name}: {val:.3f}")
    print("  Dominant driver:", ranked[0][0])
    print()


def plot_results(results_df, benchmark_type="AdstockTotal"):
    sub_df = results_df[results_df["BenchmarkType"] == benchmark_type]
    plt.figure(figsize=(12, 6))
    for method, grp in sub_df.groupby("Method"):
        plt.plot(grp["Workload"], grp["Seconds"], marker="o", label=method)
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.xlabel("Workload")
    plt.ylabel("Seconds (log)")
    plt.title(f"{benchmark_type} Runtime (Multi-Channel, Multi-Segment)")
    plt.grid(True, which="both", ls="--")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 6))
    for method, grp in sub_df.groupby("Method"):
        plt.plot(grp["Workload"], grp["PeakBytes"], marker="o", label=method)
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.xlabel("Workload")
    plt.ylabel("Peak Bytes (log)")
    plt.title(f"{benchmark_type} Peak Memory (Multi-Channel, Multi-Segment)")
    plt.grid(True, which="both", ls="--")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    verify_correctness()
    results_df = run_benchmark(
        repeats=10,
        national_activity_start=1000,
        national_activity_end=2000,
        national_activity_step=100
    )
    print(results_df)

    for method in results_df["Method"].unique():
        analyze_scaling(results_df, method)

    plot_results(results_df)
