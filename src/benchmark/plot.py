import matplotlib.pyplot as plt

# Données structurées par méthode (dans l'ordre croissant de N_freqs)
data_real = {
    "Bruzo": {
        "n_freqs": [10, 100, 1000, 10000],
        "mediane_ms": [7.00, 5.59, 5.71, 7.72],
        "moyenne_ms": [6.89, 5.70, 5.76, 8.08],
        "pic_mem_mb": [1.76, 1.76, 1.79, 2.29],
        "rms": [2.1641e-01, 1.8340e-01, 1.8534e-01, 2.6681e-01],
    },
    "Cauchy": {
        "n_freqs": [10, 100, 1000, 10000],
        "mediane_ms": [3.77, 26.63, 221.87, 8029.40],
        "moyenne_ms": [4.44, 26.83, 248.97, 8203.04],
        "pic_mem_mb": [0.01, 0.02, 0.11, 1.01],
        "rms": [6.0601e-02, 1.3622e-03, 1.2282e-03, 1.8554e-02],
    },
}

data = {
    "Bruzo": {
        "n_freqs": [10, 100, 1000, 10000],
        "mediane_ms": [5.78, 4.87, 5.00, 8.03],
        "moyenne_ms": [6.15, 4.85, 5.00, 8.26],
        "pic_mem_mb": [1.76, 1.76, 1.79, 2.29],
        "rms": [2.1641e-01, 1.8340e-01, 1.8534e-01, 2.6681e-01],
    },
    "Cauchy": {
        "n_freqs": [10, 100, 1000, 10000],
        "mediane_ms": [3.04, 20.99, 200.92, 6283.19],
        "moyenne_ms": [3.16, 20.90, 222.68, 6233.50],
        "pic_mem_mb": [0.01, 0.02, 0.11, 1.01],
        "rms": [6.0601e-02, 1.3622e-03, 1.2282e-03, 1.8554e-02],
    },
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
fig.suptitle("Comparaison Bruzo vs Cauchy selon N_freqs", fontsize=14, fontweight="bold")

configs = [
    ("moyenne_ms", "Temps moyen (ms)"),
    ("pic_mem_mb", "Pic mémoire (MB)"),
    ("rms", "Erreur RMS"),
]

styles = {
    "Bruzo": {"marker": "o", "color": 'blue'},
    "Cauchy": {"marker": "s", "color": 'red'},
}

for ax, (key, ylabel) in zip(axes, configs):
    for method, values in data.items():
        ax.plot(
            values["n_freqs"],
            values[key],
            marker=styles[method]["marker"],
            color=styles[method]["color"],
            linewidth=2,
            markersize=7,
            label=method,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([10, 100, 1000, 10000])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("N_freqs (échelle log)")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

plt.tight_layout()
plt.savefig("benchmark_bruzo_cauchy.png", dpi=300)
plt.show()