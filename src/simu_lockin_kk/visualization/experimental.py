"""Fonctions de visualisation graphique pour le projet simu_lockin_kk.

Ce module contient des générateurs de figures matplotlib pour :
- Les signaux temporels (entrée, sortie propre, sortie bruitée).
- Les diagrammes de Bode (Amplitude en dB et Phase en degrés).
- Les comparaisons Kramers-Kronig (superposition originale/reconstruite et résidus).
"""

from pathlib import Path  
import matplotlib.pyplot as plt 
from matplotlib.figure import Figure 
import numpy as np 

from simu_lockin_kk.config import KKResult, SpectrumData, TimeDomainData  # Conteneurs de données du projet

# Backend non-interactif
#matplotlib.use("Agg")

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike


def plot_kramers_kronig_comparison_highlight(
    result: Any,
    use_omega: bool = True,
    highlight_freqs: ArrayLike | Sequence[float] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Génère le graphique de comparaison entre la mesure et la reconstruction Kramers-Kronig.

    Parameters
    ----------
    result : KKResult
        Résultat de l'analyse KK (omega, chi_original, chi_reconstructed, residuals, rms_error, r2_score).
    use_omega : bool, optional
        Si True, axe x en rad/s, sinon en Hz.
    highlight_freqs : array_like ou sequence of float, optional
        Fréquences (ou pulsations) arbitraires où tracer une ligne verticale.
        Exprimées en rad/s si `use_omega=True`, ou en Hz si `use_omega=False`.
    save_path : str | Path | None, optional
        Chemin de sauvegarde du fichier image.
    show : bool, optional
        Si True, affiche la figure.

    Returns
    -------
    Figure
        Objet Figure matplotlib.
    """
    x_data = result.omega if use_omega else result.omega / (2.0 * np.pi)
    x_label = "Pulsation ω (rad/s)" if use_omega else "Fréquence f (Hz)"
    freq_symbol = "ω" if use_omega else "f"
    freq_unit = "rad/s" if use_omega else "Hz"

    target_name = "Partie Réelle χ' (X)" if result.target_component == "real" else "Partie Imaginaire χ'' (Y)"

    fig, (ax_main, ax_res) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}, dpi=150
    )

    # 1. Graphique principal
    ax_main.semilogx(x_data, result.chi_original, "o", color="#1f77b4", markersize=4, label="Mesuré / Original")
    ax_main.semilogx(
        x_data,
        result.chi_reconstructed,
        "-",
        color="#d62728",
        linewidth=2.0,
        label="Reconstruit KK",
    )

    # 2. Résidus
    ax_res.semilogx(x_data, result.residuals, color="#2ca02c", linewidth=1.5, label="Résidus Δ = Orig - KK")
    ax_res.axhline(0.0, color="black", linestyle="--", alpha=0.7)

    # 3. Lignes verticales aux fréquences/pulsations demandées
    if highlight_freqs is not None:
        freqs = np.asarray(highlight_freqs, dtype=float).ravel()
        for idx, val in enumerate(freqs):
            label = "Pulsation choisies" if idx == 0 else None
            ax_main.axvline(val, color="#ff7f0e", linestyle="-", linewidth=1.2, alpha=0.85, label=label)
            ax_res.axvline(val, color="#ff7f0e", linestyle="-", linewidth=1.2, alpha=0.85)

    ax_main.set_ylabel(target_name)
    ax_main.set_title(f"Vérification des Relations de Kramers-Kronig - {target_name}")
    ax_main.grid(True, which="both", linestyle=":", alpha=0.7)
    ax_main.legend(loc="best", framealpha=0.9)

    ax_res.set_xlabel(x_label)
    ax_res.set_ylabel("Résidus Δ")
    ax_res.grid(True, which="both", linestyle=":", alpha=0.7)
    ax_res.legend(loc="best")

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_exp_data_control(data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:

    x, y1, y2 = data

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(x, y1, label="X")
    ax1.set_xscale("log") 
    ax1.set_title("Partie réelle X")
    ax1.set_xlabel("f")
    ax1.set_ylabel("Y1")
    ax1.grid(True, which="both", linestyle="--", alpha=0.6)

    ax2.plot(x, y2, label="Partie imaginaire")
    ax2.set_xscale("log") 
    ax2.set_title("Y")
    ax2.set_xlabel("f")
    ax2.set_ylabel("Y2")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()