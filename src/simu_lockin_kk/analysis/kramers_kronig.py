"""Implémentation de la vérification des relations de Kramers-Kronig (KK).

Utilise l'intégration en Valeur Principale de Cauchy (VPC) avec soustraction
de la singularité (méthode de Maclaurin) ou l'exclusion de fenêtre.
Gère l'extrapolation asymptotique pour limiter l'erreur de troncature sur borne finie.
"""

from typing import Literal
import numpy as np
from scipy.integrate import trapezoid 

from simu_lockin_kk.config import KKConfig, KKResult, SpectrumData  # Paramètres et résultats KK
from simu_lockin_kk.analysis.bruzo_algo import reconstruct_bruzzoni_fft
# Retour : (w_full, chi_full) étendus.
# Pourquoi : éviter l'effet de coupure brut d'une intégrale définie sur un domaine plus large.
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
    low_w = np.logspace(np.log10(w_min / 100.0), np.log10(w_min), num=30, endpoint=False)
    high_w = np.logspace(np.log10(w_max), np.log10(w_max * 100.0), num=30)[1:]

    if extrap_type == "asymptotic":
        # Pente linéaire pour prolonger en affine vers low_w. 
        # Cela éviter d'avoir un résidus constant si on utilisait un modèle constant.
        slope_low = (chi[1] - chi[0]) / (omega[1] - omega[0])
        low_chi = chi[0] + slope_low * (low_w - w_min)

        # Décroissance haute fréquence : 1/w^2 pour un comportement positif = réel,
        # ou 1/w pour un comportement négatif=imag.
        decay_power = 2.0 if np.all(chi >= 0) else 1.0
        high_chi = chi[-1] * (w_max / high_w) ** decay_power
    else:
        return omega, chi

    # Assemble les trois zones (basse, ok, haute) en un seul variable full
    w_full = np.concatenate([low_w, omega, high_w])
    chi_full = np.concatenate([low_chi, chi, high_chi])
    return w_full, chi_full

# Rôle : reconstruit la partie réelle chi'(w) à partir de la partie imaginaire chi''(w).
# Retour : tableau ndarray de la partie réelle reconstruite aux pulsations omega.
# Pourquoi : vérifier si chi'(w) est bien déterminée par chi''(w) selon Kramers-Kronig.
def reconstruct_real_from_imag(
    omega: np.ndarray,
    chi_imag: np.ndarray,
    kk_cfg: KKConfig | None = None,
    extrap_type: Literal["none", "asymptotic"] = "none",
) -> np.ndarray:
    r"""Reconstruit la partie réelle \chi'(\omega) à partir de la partie imaginaire \chi''(\omega).

    Équation VPC avec soustraction de singularité :
    .. math:: \chi'(\omega_0) = \frac{2}{\pi} P.V. \int_{0}^{\infty} \frac{\omega \chi''(\omega) - \omega_0 \chi''(\omega_0)}{\omega^2 - \omega_0^2} d\omega

    Parameters
    ----------
    omega : np.ndarray
        Pulsations en rad/s (triées de façon strictement croissante).
    chi_imag : np.ndarray
        Partie imaginaire mesurée \chi''(\omega).
    kk_cfg : KKConfig | None, optional
        Configuration des options KK.

    Returns
    -------
    np.ndarray
        Partie réelle reconstituée \chi'_{KK}(\omega).
    """
    # Vérifie que les deux vecteurs ont la même longueur et contiennent assez de points.
    if len(omega) != len(chi_imag):
        raise ValueError("omega et chi_imag doivent avoir la même taille.")
    if len(omega) < 3:
        raise ValueError("Au moins 3 points sont nécessaires pour l'intégration KK.")

    # Charge la configuration KK par défaut si aucune n'est fournie.
    if kk_cfg is None:
        kk_cfg = KKConfig()

    # Branche dédiée à l'algorithme de convolution rapide par FFT de Bruzzoni et al. (2002).
    if kk_cfg.integration_method == "bruzzoni_fft":
        gamma = 14#int(getattr(kk_cfg, "fft_gamma", 10))
        return reconstruct_bruzzoni_fft(omega, chi_imag, target="real", gamma=gamma, extrap_type=extrap_type)

    # Branche principale, dédiée à l'algo de base avec cauchy + trapèzes.
    # Prépare la grille d'évaluation et le spectre extrapolé pour les méthodes d'intégration directe.
    w_eval = np.asarray(omega, dtype=np.float64)
    w_int, chi_img_int = _extrapolate_spectrum(w_eval, chi_imag, extrap_type=kk_cfg.extrapolation)


    chi_real_rec = np.zeros_like(w_eval)

    # Calcule la valeur reconstruite pour chaque pulsation cible w0.
    for i, w0 in enumerate(w_eval):# Non vectorisé car trop pénible à faire. 
        #C'est précisément cette boucle qui donne une une complexité en au moins o(omega).
        #Pour avoir de meilleures performances il faudrait vectoriser l'intégrale pour toutes les w0 en même temps, mais c'est pas trivial.
        if kk_cfg.integration_method == "cauchy":
            # Dénominateur w^2 - w0^2 qui s'annule lorsque w == w0 (singularité).
            diff_w2 = w_int**2 - w0**2
            # Masque des points très proches de la singularité w0.
            idx_singular = np.abs(w_int - w0) < kk_cfg.singularity_eps

            # Soustrait w0 * chi''(w0) au numérateur pour lever la singularité en w = w0.
            integrand = (w_int * chi_img_int - w0 * chi_imag[i]) / np.where(diff_w2 == 0, 1e-15, diff_w2)

            # Remplace la zone singulière par la limite continue estimée par dérivée locale.
            if np.any(idx_singular):
                dchi_dw = np.gradient(chi_imag, w_eval)[i]# on peut le faire sortir de la boucle pour des raisons de perf
                limit_val = (chi_imag[i] + w0 * dchi_dw) / (2.0 * w0) if w0 > 0 else 0.0# le if else est pour éviter division par 0
                integrand[idx_singular] = limit_val

            # Intègre par trapèzes avec le facteur -(2/pi)
            chi_real_rec[i] = -(2.0 / np.pi) * trapezoid(integrand, w_int)

        elif kk_cfg.integration_method == "trapezoidal_pv":
            # Exclut l'intervalle [w0 - eps, w0 + eps] autour de la singularité puis intègre par trapèzes.
            mask = np.abs(w_int - w0) >= kk_cfg.singularity_eps
            integrand = (w_int[mask] * chi_img_int[mask]) / (w_int[mask] ** 2 - w0**2)
            chi_real_rec[i] = -(2.0 / np.pi) * trapezoid(integrand, w_int[mask])

    return chi_real_rec


# Rôle : reconstruit la partie imaginaire chi''(w) à partir de la partie réelle chi'(w).
# Retour : tableau ndarray de la partie imaginaire reconstruite aux pulsations omega.
# Pourquoi : vérifier la relation réciproque de Kramers-Kronig.
def reconstruct_imag_from_real(
    omega: np.ndarray,
    chi_real: np.ndarray,
    kk_cfg: KKConfig | None = None,
    extrap_type: Literal["none", "asymptotic"] = "none",
) -> np.ndarray:
    r"""Reconstruit la partie imaginaire \chi''(\omega) à partir de la partie réelle \chi'(\omega).

    Équation VPC :
    .. math:: \chi''(\omega_0) = -\frac{2 \omega_0}{\pi} P.V. \int_{0}^{\infty} \frac{\chi'(\omega) - \chi'(\omega_0)}{\omega^2 - \omega_0^2} d\omega

    Parameters
    ----------
    omega : np.ndarray
        Pulsations en rad/s.
    chi_real : np.ndarray
        Partie réelle mesurée \chi'(\omega).
    kk_cfg : KKConfig | None, optional
        Configuration des options KK.

    Returns
    -------
    np.ndarray
        Partie imaginaire reconstituée \chi''_{KK}(\omega).
    """
    # Vérifie la cohérence des dimensions et le nombre minimal de points.
    if len(omega) != len(chi_real):
        raise ValueError("omega et chi_real doivent avoir la même taille.")
    if len(omega) < 3:
        raise ValueError("Au moins 3 points sont nécessaires pour l'intégration KK.")

    if kk_cfg is None:
        kk_cfg = KKConfig()

    # Branche dédiée à l'algorithme de convolution rapide par FFT de Bruzzoni et al. (2002).
    if kk_cfg.integration_method == "bruzzoni_fft":
        gamma = 14#int(getattr(kk_cfg, "fft_gamma", 10))
        return reconstruct_bruzzoni_fft(omega, chi_real, target="imag", gamma=gamma, extrap_type=extrap_type)

    w_eval = np.asarray(omega, dtype=np.float64)
    w_int, chi_rl_int = _extrapolate_spectrum(w_eval, chi_real, extrap_type=kk_cfg.extrapolation)


    chi_imag_rec = np.zeros_like(w_eval)

    for i, w0 in enumerate(w_eval):
        if kk_cfg.integration_method == "cauchy":
            diff_w2 = w_int**2 - w0**2
            idx_singular = np.abs(w_int - w0) < kk_cfg.singularity_eps

            # Soustrait chi'(w0) au numérateur pour régulariser la singularité en w = w0.
            integrand = (chi_rl_int - chi_real[i]) / np.where(diff_w2 == 0, 1e-15, diff_w2)

            # Estime la limite en w = w0 à partir de la dérivée locale.
            if np.any(idx_singular):
                dchi_dw = np.gradient(chi_real, w_eval)[i]
                limit_val = dchi_dw / (2.0 * w0) if w0 > 0 else 0.0
                integrand[idx_singular] = limit_val

            # Intègre par trapèzes et multiplie par (2 * w0 / pi).
            chi_imag_rec[i] = (2.0 * w0 / np.pi) * trapezoid(integrand, w_int)

        elif kk_cfg.integration_method == "trapezoidal_pv":
            # Exclut la fenêtre [-eps, +eps] autour de w0 puis intègre par trapèzes.
            mask = np.abs(w_int - w0) >= kk_cfg.singularity_eps
            integrand = chi_rl_int[mask] / (w_int[mask] ** 2 - w0**2)
            chi_imag_rec[i] = (2.0 * w0 / np.pi) * trapezoid(integrand, w_int[mask])

    return chi_imag_rec


# Rôle : orchestre la reconstruction KK et calcule les indicateurs d'écart (résidus, RMS, R²).
# Retour : objet KKResult.
def analyze_kramers_kronig(
    data: SpectrumData | tuple[np.ndarray, np.ndarray, np.ndarray],
    target: Literal["real", "imag"] = "real",
    kk_cfg: KKConfig | None = None,
    extrap_type: Literal['none', 'asymptotic'] = "none"
) -> KKResult:
    """Effectue l'analyse complète de Kramers-Kronig et calcule les métriques d'erreur.

    Parameters
    ----------
    data : SpectrumData | tuple[np.ndarray, np.ndarray, np.ndarray]
        Données spectrale (soit un objet SpectrumData, soit un n-uplet (omega, X, Y)).
    target : Literal["real", "imag"], optional
        Composante à reconstruire ("real" => reconstruire X à partir de Y, "imag" => Y à partir de X).
    kk_cfg : KKConfig | None, optional
        Configuration d'intégration.

    Returns
    -------
    KKResult
        Résultat typé contenant omega, orig, recon, résidus, RMS error et R2 score.
    """
    # Accepte soit un objet SpectrumData, soit un tuple brut (omega, X, Y).
    if isinstance(data, SpectrumData):
        omega = data.omega
        chi_real = data.X
        chi_imag = data.Y
    else:
        omega, chi_real, chi_imag = data

    # Lance la reconstruction selon la composante cible choisie ("real" ou "imag").
    if target == "real":
        chi_orig = chi_real
        chi_recon = reconstruct_real_from_imag(omega, chi_imag, kk_cfg=kk_cfg, extrap_type=extrap_type)
    elif target == "imag":
        chi_orig = chi_imag
        chi_recon = reconstruct_imag_from_real(omega, chi_real, kk_cfg=kk_cfg, extrap_type=extrap_type)
    else:
        raise ValueError(f"Cible inconnue : {target}")

    # Écart point par point entre la valeur originale et la valeur reconstruite par KK.
    residuals = chi_orig - chi_recon

    # Erreur quadratique moyenne (RMS) : mesure la magnitude globale des écarts.
    rms_error = float(np.sqrt(np.mean(residuals**2)))

    # Coefficient de détermination R^2 = 1 - (SS_res / SS_tot) : compare l'erreur de reconstruction
    # à la variance totale des données (R^2 proche de 1 => très bon accord).
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((chi_orig - np.mean(chi_orig)) ** 2)
    r2_score = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 1.0

    return KKResult(
        omega=omega,
        chi_original=chi_orig,
        chi_reconstructed=chi_recon,
        residuals=residuals,
        rms_error=rms_error,
        r2_score=r2_score,
        target_component=target,
    )


# Rôle : encapsule KKConfig dans une classe.
# Retour : méthodes verify_real(), verify_imag() et analyze().
# Pourquoi : éviter de repasser kk_cfg à chaque appel...
class KramersKronigAnalyzer:
    """Classe de service orientée objet pour la validation des relations KK."""

    def __init__(self, config: KKConfig | None = None) -> None:
        # Stocke la configuration KK fournie ou utilise la configuration par défaut.
        self.config = config or KKConfig()

    def verify_real(self, omega: np.ndarray, chi_imag: np.ndarray) -> np.ndarray:
        """Reconstruit la partie réelle à partir de la partie imaginaire."""
        # Délègue à reconstruct_real_from_imag avec la configuration de l'instance.
        return reconstruct_real_from_imag(omega, chi_imag, kk_cfg=self.config)

    def verify_imag(self, omega: np.ndarray, chi_real: np.ndarray) -> np.ndarray:
        """Reconstruit la partie imaginaire à partir de la partie réelle."""
        # Délègue à reconstruct_imag_from_real avec la configuration de l'instance.
        return reconstruct_imag_from_real(omega, chi_real, kk_cfg=self.config)

    def analyze(
        self,
        data: SpectrumData | tuple[np.ndarray, np.ndarray, np.ndarray],
        target: Literal["real", "imag"] = "real",
        extrap_type: Literal['none', 'asymptotic'] = "undefined"
    ) -> KKResult:
        """Analyse complète restituant un objet KKResult."""
        if extrap_type == 'undefined' and target == 'real' and self.config.integration_method == 'bruzzoni_fft':
            extrap_type = 'asymptotic'
        elif(extrap_type == 'undefined' and target == 'imag' and self.config.integration_method == 'bruzzoni_fft'):
            extrap_type = 'none'
        # Délègue l'analyse complète à analyze_kramers_kronig avec la configuration de l'instance.
        return analyze_kramers_kronig(data, target=target, kk_cfg=self.config, extrap_type=extrap_type)