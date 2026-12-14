import gc
import statistics
import time
import tracemalloc
from functools import partial
import numpy as np

from simu_lockin_kk.analysis.kramers_kronig import KramersKronigAnalyzer
from simu_lockin_kk.config import KKConfig, NoiseConfig, RCCircuitConfig
from simu_lockin_kk.signal.lockin import demodulate_sweep
from simu_lockin_kk.utils.csv import load_csv
from simu_lockin_kk.utils.io import build_multi_precision_grid


def benchmark_time(fn, *args, repeats=5, **kwargs):
    # Warm-up pour chauffer les caches
    fn(*args, **kwargs)

    durations = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        fn(*args, **kwargs)
        elapsed = time.perf_counter() - start
        durations.append(elapsed)

    return {
        "min_s": min(durations),
        "median_s": statistics.median(durations),
        "mean_s": statistics.mean(durations),
    }


def benchmark_memory(fn, *args, **kwargs):
    # tracemalloc suit la mémoire Python ; les allocations C/NumPy peuvent être partiellement invisibles.
    gc.collect()
    tracemalloc.start()

    result = fn(*args, **kwargs)
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "current_mb": current_bytes / (1024 * 1024),
        "peak_mb": peak_bytes / (1024 * 1024),
        "result": result,
    }


def _build_simulated_data(n_freqs: int, rc_cfg: RCCircuitConfig, noise_cfg: NoiseConfig):
    segments: list[tuple[float, float, int, str]] = [
        (10.0, 100000.0, n_freqs, "log"),
    ]
    freq_grid = build_multi_precision_grid(segments)
    data = demodulate_sweep(
        rc_config=rc_cfg,
        freqs=freq_grid,
        duration=0.04,
        fs=1e5,
        noise_cfg=noise_cfg,
        lpf_cutoff=10.0,
        lpf_order=2,
        lpf_type="moving_average",
    )
    return data


def _print_summary_table(rows: list[dict]):
    header = (
        f"{'N_freqs':>8} | {'Méthode':<8} | {'Médiane (ms)':>12} | "
        f"{'Moyenne (ms)':>12} | {'Pic mém. (MB)':>13} | {'RMS':>10}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in rows:
        print(
            f"{r['n_freqs']:>8} | {r['method']:<8} | {r['median_ms']:>12.2f} | "
            f"{r['mean_ms']:>12.2f} | {r['peak_mb']:>13.2f} | {r['rms']:>10.4e}"
        )
    print(sep)


def benchmark_test(
    freq_counts=(10, 100, 1000, 10000),
    target: str = "real",
    repeats: int = 25,
    dataset_mode: str = "SIMULATED",
    exp_csv_path: str = "../../data/input/data2.csv",
):
    kk_analyzer_bruzo = KramersKronigAnalyzer(
        KKConfig(integration_method="bruzzoni_fft", extrapolation="asymptotic")
    )
    kk_analyzer_cauchy = KramersKronigAnalyzer(
        KKConfig(integration_method="cauchy", extrapolation="asymptotic")
    )

    rc_cfg = RCCircuitConfig(R=10000.0, C=1e-8, num_freqs=150, f_min=0.01, f_max=1e6)
    noise_cfg = NoiseConfig(noise_type="white", std_white=0.05, seed=42)

    exp_data_tuple = None
    if dataset_mode == "EXP":
        f, x, y = load_csv(exp_csv_path)
        exp_data_tuple = (f * 2 * np.pi, x, y)

    rows: list[dict] = []
    total_steps = len(freq_counts)
    global_start = time.perf_counter()

    for idx, n_freqs in enumerate(freq_counts, start=1):
        step_start = time.perf_counter()
        elapsed_global = step_start - global_start
        eta_str = (
            f"ETA ~{(elapsed_global / (idx - 1)) * (total_steps - idx + 1):.1f}s"
            if idx > 1
            else "ETA calcul en cours..."
        )
        print(
            f"\n[{idx}/{total_steps}] N_freqs = {n_freqs} | "
            f"Écoulé : {elapsed_global:.1f}s | {eta_str}",
            flush=True,
        )

        if dataset_mode == "EXP":
            omega_all, x_all, y_all = exp_data_tuple
            data = (omega_all[:n_freqs], x_all[:n_freqs], y_all[:n_freqs])
        else:
            print(f"  -> Génération et démodulation de {n_freqs} fréquences...", flush=True)
            data = _build_simulated_data(n_freqs, rc_cfg, noise_cfg)

        res_bruzo = kk_analyzer_bruzo.analyze(data, target=target)
        res_cauchy = kk_analyzer_cauchy.analyze(data, target=target)

        fn_b = partial(kk_analyzer_bruzo.analyze, data, target=target)
        fn_c = partial(kk_analyzer_cauchy.analyze, data, target=target)

        for method_label, fn, rms_val in [
            ("Bruzo", fn_b, res_bruzo.rms_error),
            ("Cauchy", fn_c, res_cauchy.rms_error),
        ]:
            print(f"  -> Mesure {method_label} ({repeats} répétitions + warm-up)...", flush=True)
            t_stats = benchmark_time(fn, repeats=repeats)
            m_stats = benchmark_memory(fn)

            row = {
                "n_freqs": n_freqs,
                "method": method_label,
                "median_ms": t_stats["median_s"] * 1000,
                "mean_ms": t_stats["mean_s"] * 1000,
                "peak_mb": m_stats["peak_mb"],
                "rms": rms_val,
            }
            rows.append(row)
            print(
                f"     OK {method_label} : médiane {row['median_ms']:.2f} ms | "
                f"pic {row['peak_mb']:.2f} MB | RMS {row['rms']:.4e}",
                flush=True,
            )

        step_elapsed = time.perf_counter() - step_start
        print(f"  [Fin étape {idx}/{total_steps} en {step_elapsed:.2f}s]", flush=True)

    _print_summary_table(rows)
    return rows


if __name__ == "__main__":
    benchmark_test(
        freq_counts=(10, 100, 1000, 10000),
        target="imag",
        repeats=25,
        dataset_mode="SIMULATED",
    )