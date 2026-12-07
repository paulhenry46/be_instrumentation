from typing import Literal
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt 
import numpy as np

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
    n_points = 1 << gamma # astuce ;)
    w_max = float(w_src[-1])
    dw = w_max / n_points
    omega_grid = np.arange(n_points, dtype=np.float64) * dw

    # Spline cubique construite sur u = ln(omega). Le choix de construire sur ln(omega) et pas omega directement
    # a été fait comme tentative de résoudre des problèmes de résultat sur la reconstruction de la partie imaginaire. En effet, on observe
    # des oscillations, comme je sais que que la courbe doit etre "lisse" (C1 et C2) sur une représentation en semi-log, on utilise le log
    # pour des meilleurs résultats. Il se trouve que cela n'a pas vraiment de conséquences.
    # On a choisi des splines cubiques pour éviter de devoir calculer un polynome de lagrange à très haut degrés (le nombre de points), ce qui peut créer
    # des oscillations parasites.
    # methode de splines cubiques : on prend n ensemble de 3 points, on fait un polynome de deg 3 lisse, puis pareil pour les 3 points suivants, avec la contrainte que
    # le résultat final doit etre lisse aussi aux liaisons.
    # Ici, on construit la spline
    cs_log = CubicSpline(np.log(w_pos), chi_pos, extrapolate=True)

    # Valeur par défaut sur omega_grid (si omega = 0, ln(0) est nan).
    chi_interp = np.full(n_points, float(chi_pos[0]), dtype=np.float64)

    # Évalue la spline en sur tous les points >0 de la grille.
    pos_grid = omega_grid > 0.0
    chi_interp[pos_grid] = cs_log(np.log(omega_grid[pos_grid]))

    return omega_grid, chi_interp



def _extrapolate_spectrum(
    omega: np.ndarray,
    chi: np.ndarray,
    extrap_type: Literal["none", "asymptotic"] = "asymptotic",
) -> tuple[np.ndarray, np.ndarray]:
    """Extrapole le spectre aux basses et hautes fréquences pour minimiser les erreurs de bord."""
    # Pas d'extrapolation demandée ou pas assez de points pour estimer une tendance fiable.
    if extrap_type == "none" or len(omega) < 4:
        return omega, chi

    # Bornes inférieure et supérieure de la bande de pulsations observée.
    w_min, w_max = omega[0], omega[-1]

    # Étend sur 2 décades sous w_min et 2 décades au-dessus de w_max en échelle logarithmique.
    low_w = np.logspace(np.log10(w_min / 100.0), np.log10(w_min), num=30, endpoint=False)#endpoint=False pour éviter d'avoir un doublon sur w_in
    high_w = np.logspace(np.log10(w_max), np.log10(w_max * 100.0), num=30)[1:]

    if extrap_type == "asymptotic":# à l'origine il devait y avoir un mode "constant" qui ne s'est pas révélé très utile, on garde le mode asymptoc
        # Pente linéaire pour prolonger en affine vers low_w. 
        # Cela éviter d'avoir un résidus constant si on utilisait un modèle constant.
        slope_low = (chi[1] - chi[0]) / (omega[1] - omega[0])
        low_chi = chi[0] + slope_low * (low_w - w_min)# low_w = numpy array 1D donc low_chi aussi

        # Décroissance haute fréquence : 1/w^2 pour un comportement positif = réel,
        # ou 1/w pour un comportement négatif=imag.
        # on pourrait aussi donner à la fonction _extrapolate_spectrum le type (imag ou real) pour décider.
        decay_power = 2.0 if np.all(chi >= 0) else 1.0
        high_chi = chi[-1] * (w_max / high_w) ** decay_power# high_w = numpy array 1D donc low_chi aussi
    else:
        return omega, chi

    # Assemble les trois zones (basse, ok, haute) en un seul variable full
    w_full = np.concatenate([low_w, omega, high_w])
    chi_full = np.concatenate([low_chi, chi, high_chi])
    return w_full, chi_full



def reconstruct_bruzzoni_fft(
    omega: np.ndarray,#tableau 1D de valeur de omega pour lesquelles une mesure expérimentale est faite
    chi: np.ndarray,# tableau 1D de valeurs mesurées expérimentalement
    target: Literal["real", "imag"],# dans quel sens on applique l'algo ?
    gamma: int = 14,# nombre de points,
    extrap_type: Literal["none", "asymptotic"] = "asymptotic",# extrapoler ou pas
) -> np.ndarray:
    """Reconstruit la composante conjuguée ('real' ou 'imag') avec Bruzzoni."""
    w_raw = np.asarray(omega, dtype=np.float64)
    chi_raw = np.asarray(chi, dtype=np.float64)

    # Trie pour l'extrapolation asymptotique, tout en conservant w_raw pour la sortie finale.
    order = np.argsort(w_raw)
    w_sorted = w_raw[order]
    chi_sorted = chi_raw[order]

    # Étape 0 : extrapolation des bords avant interpolation FFT.
    w_ext, chi_ext = _extrapolate_spectrum(w_sorted, chi_sorted, extrap_type=extrap_type)

    # Étape i : interpolation sur grille linéaire uniforme de N = 2^gamma points.
    # l'interpolation par spline cubique est conseillée par l'article.
    omega_grid, chi_interp = interpolate_uniform_fft_grid(w_ext, chi_ext, gamma=gamma)

    #DEBUG ylabel = "chi'(omega)" if target == "real" else "chi''(omega)"
    #DEBUG plot_semilog_interpolation(w_ext, chi_ext, omega_grid, chi_interp, ylabel=ylabel)

    n_points = len(omega_grid)
    half_n = n_points // 2  # Sépare la première moitié (tau > 0) et la seconde moitié (tau < 0). les // font une division entière

    # Étape ii : première FFT sur le signal interpolé.
    fft_vals = np.fft.fft(chi_interp)# ouf, on n'a pas à le faire nous meme...
    re_part = np.real(fft_vals).copy()# copy() bonne pratique
    im_part = np.imag(fft_vals).copy()

    # Facteur de signe +2/pi pour la première moitié (tau > 0) et -2/pi pour la seconde (tau < 0).
    # multiply the imaginary part by 2/pi for positive values of t and by -2/pi for negative values of t . 
    sign_factor = np.ones(n_points, dtype=np.float64) * (2.0 / np.pi)
    sign_factor[half_n:] = -(2.0 / np.pi)

    # Étape iii : échange des parties réelle/imaginaire et mise à zéro.
    if target == "real":
        # Reconstruction de Re[H] à partir de Im[H] : on pondère la partie imaginaire,
        # on la place dans la partie réelle et on annule la partie imaginaire.
        new_re = sign_factor * im_part #Swap real and imaginary parts 
        new_im = np.zeros(n_points, dtype=np.float64) #and set the imaginary part equal to zero.
    elif target == "imag":
        # Reconstruction de Im[H] à partir de Re[H]s : on pondère la partie réelle,
        # on la place dans la partie imaginaire et on annule la partie réelle.
        new_re = np.zeros(n_points, dtype=np.float64)
        new_im = sign_factor * re_part
    else:
        raise ValueError(f"Cible inconnue pour Bruzzoni FFT : {target}")

    modified_fft = new_re + 1j * new_im

    # Étape iv : FFT inverse (attention np.fft.ifft divise déjà par N, donc on multiplie par
    # pi * N = (2 * pi) * (N / 2) pour retrouver le bon facteur 2*pi*(N/2) de l'article).
    # Aussi, np.fft.ifft intègre aussi déjà le changement de signe pour la partie imaginaire
    # on prend la partie réelle pour le résultat final car c'est ce que l'on cherche Im() et Re()
    # sont réels. Dans un mode idéal, la partie imaginaire doit etre nulle, mais on ne peut pas le garantir.

    conv_result = np.real(np.fft.ifft(modified_fft)) * (np.pi)

    # Étape v : ré-interpolation sur la grille d'origine `w_raw`.
    return np.interp(w_raw, omega_grid, conv_result)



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