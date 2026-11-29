"""Implémentation de la vérification des relations de Kramers-Kronig (KK).

Utilise l'intégration en Valeur Principale de Cauchy (VPC) avec soustraction
de la singularité (méthode de Maclaurin) ou l'exclusion de fenêtre.
Gère l'extrapolation asymptotique pour limiter l'erreur de troncature sur borne finie.
"""

from typing import Literal
import numpy as np
from scipy.interpolate import CubicSpline

  # Interpolation spline cubique C2 pour grille uniforme


# Rôle : interpole (omega, chi) sur une grille linéaire uniforme de N = 2^gamma points.
# Retour : (omega_grid, chi_interp) avec pas constant dw = w_max / N.
# Pourquoi : l'algo FFT de Bruzzoni exige un pas fréquentiel constant et N = 2^gamma.
def interpolate_uniform_fft_grid(
    omega: np.ndarray,
    chi: np.ndarray,
    gamma: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpole un spectre avec une spline cubique en ln(omega) et l'évalue
    sur une grille linéaire uniforme de taille N = 2**gamma.
    """
    if gamma < 1:
        raise ValueError(f"gamma doit être >= 1 (obtenu : {gamma}).")

    w_src = np.asarray(omega, dtype=np.float64)
    chi_src = np.asarray(chi, dtype=np.float64)

    if w_src.ndim != 1 or chi_src.ndim != 1 or w_src.size != chi_src.size or w_src.size < 2:
        raise ValueError("omega et chi doivent être des tableaux 1D de même taille (>= 2).")

    # Trie par pulsation croissante.
    order = np.argsort(w_src)
    w_src = w_src[order]
    chi_src = chi_src[order]

    # Garde uniquement les points strictement positifs pour la spline en ln(omega).
    pos_src = w_src > 0.0
    if np.count_nonzero(pos_src) < 2:
        raise ValueError("Au moins deux pulsations strictement positives sont nécessaires pour CubicSpline en ln(omega).")

    w_pos = w_src[pos_src]
    chi_pos = chi_src[pos_src]

    # Calcule N = 2**gamma et la grille linéaire uniforme [0, dw, 2*dw, ..., (N-1)*dw].
    n_points = 1 << gamma
    w_max = float(w_src[-1])
    dw = w_max / n_points
    omega_grid = np.arange(n_points, dtype=np.float64) * dw

    # Spline cubique construite sur u = ln(omega).
    cs_log = CubicSpline(np.log(w_pos), chi_pos, extrapolate=True)

    # Valeur par défaut sur omega_grid (utile notamment pour omega == 0 où ln(0) est indéfini).
    chi_interp = np.full(n_points, float(chi_pos[0]), dtype=np.float64)

    # Évalue la spline en ln(omega) sur tous les points strictement positifs de la grille linéaire.
    pos_grid = omega_grid > 0.0
    chi_interp[pos_grid] = cs_log(np.log(omega_grid[pos_grid]))

    return omega_grid, chi_interp


# Rôle : exécute l'algorithme de  de Bruzoni
# Retour : composante reconstruite (réelle ou imaginaire) évaluée sur la grille d'origine `omega`.
# Pourquoi : calculer toutes les fréquences via deux FFT au lieu d'une double boucle.
def reconstruct_bruzzoni_fft(
    omega: np.ndarray,
    chi: np.ndarray,
    target: Literal["real", "imag"],
    gamma: int = 14,
) -> np.ndarray:
    """Reconstruit la composante conjuguée ('real' ou 'imag') avce Bruzzoni """
    w_eval = np.asarray(omega, dtype=np.float64)
    chi_eval = np.asarray(chi, dtype=np.float64)

    # Étape i : interpolation spline cubique sur grille linéaire uniforme de N = 2^gamma points.
    omega_grid, chi_interp = interpolate_uniform_fft_grid(w_eval, chi_eval, gamma=gamma)
    plot_semilog_interpolation(omega, chi, omega_grid, chi_interp, ylabel="χ'(ω)")
    n_points = len(omega_grid)
    half_n = n_points // 2  # Sépare la première moitié (tau > 0) et la seconde moitié (tau < 0).

    # Étape ii : première FFT sur le signal interpolé.
    fft_vals = np.fft.fft(chi_interp)# ouf, on n'a pas à le faire nous meme...
    re_part = np.real(fft_vals).copy()# bonne pratique
    im_part = np.imag(fft_vals).copy()

    # Facteur de signe +2/pi pour la première moitié (tau > 0) et -2/pi pour la seconde (tau < 0).
    sign_factor = np.ones(n_points, dtype=np.float64) * (2.0 / np.pi)
    sign_factor[half_n:] = -(2.0 / np.pi)

    # Étape iii : échange des parties réelle/imaginaire et mise à zéro.
    if target == "real":
        # Reconstruction de Re[H] à partir de Im[H] : on pondère la partie imaginaire,
        # on la place dans la partie réelle et on annule la partie imaginaire.
        new_re = sign_factor * im_part
        new_im = np.zeros(n_points, dtype=np.float64)
    elif target == "imag":
        # Reconstruction de Im[H] à partir de Re[H]s : on pondère la partie réelle,
        # on la place dans la partie imaginaire et on annule la partie réelle.
        new_re = np.zeros(n_points, dtype=np.float64)
        new_im = sign_factor * re_part
    else:
        raise ValueError(f"Cible inconnue pour Bruzzoni FFT : {target}")

    modified_fft = new_re + 1j * new_im

    # Étape iv : FFT inverse (`np.fft.ifft` divise déjà par N, donc on multiplie par
    # pi * N = (2 * pi) * (N / 2) pour retrouver le facteur d'échelle 2*pi*(N/2) de l'article).
    conv_result = np.real(np.fft.ifft(modified_fft)) * (np.pi)

    # Ré-interpolation sur les pulsations d'origine
    return np.interp(w_eval, omega_grid, conv_result)# Rôle : prolonge la courbe (omega, chi) avant w_min et après w_max.



from pathlib import Path  
import matplotlib.pyplot as plt 
from matplotlib.figure import Figure 
import numpy as np 



def plot_semilog_interpolation(
    omega_src: np.ndarray,
    chi_src: np.ndarray,
    omega_grid: np.ndarray,
    chi_interp: np.ndarray,
    title: str = "Interpolation spline en ln(ω) sur grille FFT",
    ylabel: str = "χ",
) -> None:
  """Trace en semi-log la courbe interpolée et les points de données."""
  w_src = np.asarray(omega_src, dtype=np.float64)
  chi_src = np.asarray(chi_src, dtype=np.float64)
  w_grid = np.asarray(omega_grid, dtype=np.float64)
  chi_g = np.asarray(chi_interp, dtype=np.float64)

  # Sur un axe semi-log, seules les fréquences strictement positives sont visibles
  mask_src = w_src > 0.0
  mask_grid = w_grid > 0.0

  fig, ax = plt.subplots(figsize=(8, 4.5))

  # Ligne continue issue de l'interpolation
  ax.semilogx(
      w_grid[mask_grid],
      chi_g[mask_grid],
      "-",
      lw=1.6,
      label="Courbe interpolée (spline en ln(ω))",
  )

  # Points initiaux 
  ax.semilogx(
      w_src[mask_src],
      chi_src[mask_src],
      "o",
      ms=4,
      alpha=0.8,
      label="Points d'origine",
  )

  ax.set_xlabel("Pulsation ω (rad/s)")
  ax.set_ylabel(ylabel)
  ax.set_title(title)
  ax.grid(True, which="both", linestyle="--", alpha=0.4)
  ax.legend()
  fig.tight_layout()
  plt.show()