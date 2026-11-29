"""Implémentation de la vérification des relations de Kramers-Kronig (KK).

Utilise l'intégration en Valeur Principale de Cauchy (VPC) avec soustraction
de la singularité (méthode de Maclaurin) ou l'exclusion de fenêtre.
Gère l'extrapolation asymptotique pour limiter l'erreur de troncature sur borne finie.
"""

from typing import Literal
import numpy as np
from scipy.interpolate import CubicSpline  # Interpolation spline cubique C2 pour grille uniforme


# Rôle : interpole (omega, chi) sur une grille linéaire uniforme de N = 2^gamma points.
# Retour : (omega_grid, chi_interp) avec pas constant dw = w_max / N.
# Pourquoi : l'algo FFT de Bruzzoni exige un pas fréquentiel constant et N = 2^gamma.
def interpolate_uniform_fft_grid(
    omega: np.ndarray,
    chi: np.ndarray,
    gamma: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpole un spectre sur une grille linéaire uniforme de taille N = 2**gamma."""
    # Vérifie que gamma est strictement positif pour éviter une taille de grille nulle ou négative.
    if gamma < 1:
        raise ValueError(f"gamma doit être >= 1 (obtenu : {gamma}).")

    # Convertit les entrées en tableaux float64 pour éviter des comportements bizarre.
    w_src = np.asarray(omega, dtype=np.float64)
    chi_src = np.asarray(chi, dtype=np.float64)

    # Trie les pulsations par ordre croissant afin de garantir la stricte croissance exigée par CubicSpline.
    order = np.argsort(w_src)
    w_src = w_src[order]
    chi_src = chi_src[order]

    # le balayage fréquentiel commence à  omega>0, donc w_src[0] est strictement positif. 
    # on ajoute artificiellement un point de départ à $\omega = 0$ avec la même valeur que le premier point mesuré afin
    # d' éviter que la courbe commence à `0.0` sur la grille linéaire avant w_src[0], ce qui créait une marche au démarrage.
    if w_src[0] > 0.0:
        w_src = np.concatenate([[0.0], w_src])
        chi_src = np.concatenate([[chi_src[0]], chi_src])

    # Calcule N = 2^gamma par décalage de bits (1 << gamma), conformément à l'article.
    n_points = 2 ** gamma # on aurait pu également utiliser 1 << gamma si on voulait un code plus performant ^^

    # Récupère la pulsation maximale et définit le pas régulier dw = w_max / N.
    w_max = float(w_src[-1])
    dw = w_max / n_points

    # Construit la grille linéaire uniforme [0, dw, 2*dw, ..., (N-1)*dw].
    omega_grid = np.arange(n_points, dtype=np.float64) * dw

    # Ajuste une spline cubique sur les données connues sans extrapoler hors bornes avec extrapolate=False.
    cs = CubicSpline(w_src, chi_src, extrapolate=False)
    #np.clip borne les valeurs de omega_gid à l’intervalle [w_src[0], w_src[-1]] 
    # avant d’appeler la spline cubique `cs(...)`.
    # comme on a déjà ajouté `0.0` au début de `w_src`, `w_src[0]` vaut `0.0` 
    # np.clip produit directement un tableau de taille `n_points`.
    chi_interp = cs(np.clip(omega_grid, w_src[0], w_src[-1]))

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
