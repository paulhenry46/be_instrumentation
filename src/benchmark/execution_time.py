import gc
import statistics
import time
import tracemalloc
from functools import partial
import numpy as np

from simu_lockin_kk.analysis.kramers_kronig import KramersKronigAnalyzer
from simu_lockin_kk.config import KKConfig, NoiseConfig, RCCircuitConfig
from simu_lockin_kk.physics.rc_circuit import RCCircuit
from simu_lockin_kk.signal.lockin import demodulate_sweep
from simu_lockin_kk.utils.csv import load_csv
from simu_lockin_kk.utils.io import build_multi_precision_grid

def benchmark_time(fn, *args, repeats=5, **kwargs):
    # Warm-up (dedicace à PP) pour chauffer les caches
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


def benchmark_memory(fn, *args, **kwargs):# on utilise tracemalloc pour mesurer la mémoire utilisée par la fonction. 
    #Cependant, il faut noter que tracemalloc mesure la mémoire allouée par Python, mais ne capture pas toute la mémoire utilisée 
    # par le processus (comme les allocations faites par des extensions C). 
    # De plus, il peut y avoir des variations dans les mesures de mémoire en fonction de l'état du système et d'autres facteurs.
    # Comme nos méthodes utilisent numpy (lib C), il est possible que certaines allocations de mémoire ne soient pas capturées par tracemalloc. 
    # Résultat à prendre avec des pincettes
    # Si le temps le permet, il faudrait utiliser une autre lib qui mesure la méoire au niveau OS. Je pense nottament à psutils.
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


def run_benchmark(func_b, func_c, repeats=5):
    methods = [
        ("Bruzo", func_b),
        ("Cauchy", func_c),
    ]

    for name, fn in methods:
        t_stats = benchmark_time(fn, repeats=repeats)
        m_stats = benchmark_memory(fn)
        print(
            f"{name} | médiane: {t_stats['median_s'] * 1000:.2f} ms | "
            f"{name} | moyenne: {t_stats['mean_s'] * 1000:.2f} ms | "
            f"pic mémoire: {m_stats['peak_mb']:.2f} MB"
        )


if __name__ == "__main__":
    DATASET = "SIMUMATED" #EXP / SIMUATED
    TARGET = "imag" # real / imag
    print(f"Benchmarking Kramers-Kronig analysis with {DATASET} dataset and target: {TARGET}")
    if(DATASET == "EXP"):
        exp_data = load_csv("../../data2.csv")
        f,x,y = exp_data
        omega = f * 2 * np.pi
        data2 = omega, x,y
        print("Nombre de fréquences expérimentales: ", len(omega))
    else:
        rc_cfg = RCCircuitConfig(R=10000.0, C=1e-8, num_freqs=150, f_min=0.01, f_max=1e6)
        circuit = RCCircuit(rc_cfg)
        # Bruit blanc ajouté sur la sortie simulée pour se rapprocher d'une acquisition réelle
        noise_cfg = NoiseConfig(noise_type="white", std_white=0.05, seed=42)
        segments: list[tuple[float, float, int, str]] = [
            (10.0, 100000.0, 10000, "linear"),
        ]
        freq_grid = build_multi_precision_grid(segments)
        print("Nombre de fréquences simulées: ", len(freq_grid))
        data2 = demodulate_sweep(
            rc_config=rc_cfg,
            freqs=freq_grid,
            duration=0.04,
            fs=1e5,
            noise_cfg=noise_cfg,
            lpf_cutoff=10.0,
            lpf_order=2,
            lpf_type='moving_average'
        )

    kk_analyzer_bruzo = KramersKronigAnalyzer(KKConfig(integration_method="bruzzoni_fft", extrapolation="asymptotic"))
    kk_analyzer_cauchy = KramersKronigAnalyzer(KKConfig(integration_method="cauchy", extrapolation="asymptotic"))
    result_bruzo = kk_analyzer_bruzo.analyze(data2, target=TARGET)
    result_cauchy = kk_analyzer_cauchy.analyze(data2, target=TARGET)
    print(
                f"Bruzo | RMS: {result_bruzo.rms_error:.2f}\n"
                f"Cauchy | RMS: {result_cauchy.rms_error:.2f}"
            )

    fn_b = partial(kk_analyzer_bruzo.analyze, data2, target=TARGET)
    fn_c = partial(kk_analyzer_cauchy.analyze, data2, target=TARGET)

    run_benchmark(fn_b, fn_c, repeats=25)