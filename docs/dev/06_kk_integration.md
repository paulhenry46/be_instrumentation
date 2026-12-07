## Intégration Cauchy
### Extrapolation

```text
FONCTION _extrapolate_spectrum(
    omega      : vecteur 1D de flottants [taille M],
    chi        : vecteur 1D de flottants [taille M],
    extrap_type: chaîne de caractères ("none" OU "asymptotic", défaut = "asymptotic")
) -> retourne (w_full, chi_full)

    // --- 1. Cas de repli sans extrapolation ---
    // Si l'utilisateur demande "none" ou si `omega` contient moins de 4 points
    // (longueur(omega) < 4), on renvoie directement les entrées telles quelles.
    // Formes conservées : omega [M], chi [M].
    SI extrap_type == "none" OU longueur(omega) < 4 ALORS
        RETOURNER (omega, chi)
    FIN SI

    // --- 2. Bornes fréquentielles observées ---
    // w_min : scalaire flottant, premier élément de `omega` (supposé trié croissant)
    // w_max : scalaire flottant, dernier élément de `omega`
    // ex. : si omega = [1.0, 2.0, ..., 100.0], alors w_min = 1.0 et w_max = 100.0
    w_min <- omega[0]              // scalaire flottant
    w_max <- omega[dernier_indice] // scalaire flottant

    // --- 3. Construction des grilles logarithmiques basses et hautes fréquences ---
    // Échelle logarithmique base 10 : de (w_min / 100) jusqu'à w_min, sur 30 points.
    // `endpoint = FAUX` : exclut la borne supérieure `w_min` pour ne pas la dupliquer
    // avec `omega[0]`.
    // low_w est un vecteur 1D de flottants de taille 30 :
    // [10^(log10(w_min/100)), ..., dernier_point_juste_avant_w_min]
    // ex. : pour w_min = 1.0 -> démarre à 0.01 (10^-2), croît géométriquement vers 1.0.
    low_w <- grille_log10(
        debut = log10(w_min / 100.0),
        fin   = log10(w_min),
        nb_points = 30,
        inclure_fin = FAUX
    )                               

    // Grille log10 de w_max jusqu'à (w_max * 100) sur 30 points, puis on retire le
    // premier élément (`[1:]`) car il vaut `w_max` (déjà présent dans `omega[-1]`).
    // high_w est un vecteur 1D de flottants de taille 29 :
    // [premier_point_juste_apres_w_max, ..., 100 * w_max]
    // ex. : pour w_max = 100.0 -> démarre juste au-dessus de 100.0, monte jusqu'à 10000.0 (10^4).
    high_w <- grille_log10(
        debut = log10(w_max),
        fin   = log10(w_max * 100.0),
        nb_points = 30,
        inclure_fin = VRAI
    )[indice 1 jusqu'à fin]           

    // --- 4. Calcul des valeurs extrapolées de `chi` ---
    SI extrap_type == "asymptotic" ALORS

        // -- 4a. Prolongement basse fréquence (affine / linéaire en omega) --
        // pente_basse : scalaire flottant estimé sur les deux premiers points observés.
        // (Attention : suppose omega[1] != omega[0] et un comportement localement linéaire.)
        pente_basse <- (chi[1] - chi[0]) / (omega[1] - omega[0])   // scalaire flottant

        // (low_w - w_min) est un vecteur 1D de taille 30 (valeurs négatives, s'approchant de 0).
        // pente_basse * (low_w - w_min) est un vecteur 1D de taille 30.
        // chi[0] (scalaire flottant) est ajouté à chaque élément -> low_chi de taille 30.
        // À la limite où low_w -> w_min, low_chi tend continûment vers chi[0].
        low_chi <- chi[0] + pente_basse * (low_w - w_min)          // forme [30], flottant

        // -- 4b. Prolongement haute fréquence (loi de puissance inverse) --
        // tous_positifs : booléen scalaire VRAI si TOUS les éléments de `chi` sont >= 0.0
        tous_positifs <- TOUS_LES_ELEMENTS_DE(chi >= 0.0)           // booléen scalaire

        // exposant_decroissance : scalaire flottant égal à 2.0 si `chi >= 0` partout,
        // sinon 1.0.
        SI tous_positifs ALORS
            exposant_decroissance <- 2.0                             // scalaire flottant
        SINON
            exposant_decroissance <- 1.0                             // scalaire flottant
        FIN SI

        // (w_max / high_w) est un vecteur 1D de taille 29 (valeurs < 1.0, décroissantes).
        // (...) ^ exposant_decroissance est un vecteur 1D de taille 29.
        // Multiplié par le scalaire flottant chi[dernier_indice] -> high_chi de taille 29.
        // Au point le plus proche de w_max, high_chi est proche de chi[dernier_indice] ;
        // vers 100 * w_max, il décroît comme (1/w)^2 ou (1/w)^1.
        high_chi <- chi[dernier_indice] * ( (w_max / high_w) ^ exposant_decroissance )   // forme [29], flottant

    SINON
        // si jamais `extrap_type` a une autre valeur non gérée
        RETOURNER (omega, chi)
    FIN SI

    // --- 5. Concaténation des trois segments ---
    // w_full : vecteur 1D de flottants de taille (30 + M + 29) = (M + 59)
    // Ordre des éléments : [ low_w (30) , omega (M) , high_w (29) ]
    w_full <- concatener_1D([low_w, omega, high_w])                  // forme [M + 59], flottant

    // chi_full : vecteur 1D de flottants de taille (30 + M + 29) = (M + 59)
    // Ordre des éléments : [ low_chi (30) , chi (M) , high_chi (29) ]
    // Chaque valeur de `chi_full` correspond exactement à la pulsation de même indice dans `w_full`.
    chi_full <- concatener_1D([low_chi, chi, high_chi])             // forme [M + 59], flottant

    RETOURNER (w_full, chi_full)
FIN FONCTION

```
### Pseudo-code

```text
FONCTION reconstruire_imaginaire_depuis_reel(omega, chi_real, config_kk = Optionnel):

    # 1. Contrôles de validité des entrées
    SI taille(omega) != taille(chi_real) ALORS
        LEVER ERREUR "omega et chi_real doivent avoir la même taille"
    FIN SI

    SI taille(omega) < 3 ALORS
        LEVER ERREUR "Il faut au moins 3 points pour l'intégration"
    FIN SI

    SI config_kk EST VIDE ALORS
        config_kk = ConfigurationParDefaut()
    FIN SI

    # 2. Cas par FFT  de Bruzzoni 
    SI config_kk.methode_integration == "bruzzoni_fft" ALORS
        gamma = 14   # nb de points 2^gamma
        RETOURNER reconstruire_bruzzoni_fft(omega, chi_real, cible="imag", gamma=gamma)
    FIN SI

    # 3. Préparation des grilles et extrapolation du spectre
    w_eval = convertir_en_flottants(omega)                 # vecteur de taille N
    w_int, chi_rl_int = extrapoler_spectre(                 # vecteurs étendus de taille M
                            w_eval,
                            chi_real,
                            type_extrapolation = config_kk.extrapolation
                        )

    chi_imag_rec = tableau_de_zeros(taille = taille(w_eval))  # résultat final de taille N

    # 4. Boucle sur chaque pulsation cible w0
    POUR CHAQUE indice i, pulsation w0 DANS w_eval FAIRE

        SI config_kk.methode_integration == "cauchy" ALORS
            # Calcule w^2 - w0^2 pour tout le spectre extrapolé (vecteur taille M)
            diff_w2 = (w_int ^ 2) - (w0 ^ 2)

            # Repère les points très proches de la singularité w = w0
            points_singuliers = valeur_absolue(w_int - w0) < config_kk.singularity_eps

            # Régularise le numérateur en soustrayant chi'(w0) ; évite la division par zéro
            denominateur = remplacer_si_nul(diff_w2, par = 1e-15)
            integrande = (chi_rl_int - chi_real[i]) / denominateur

            # Si on est trop près de w0, remplace par la limite
            SI existe_vrai(points_singuliers) ALORS
                derivee_locale = derivee_numerique(chi_real, par_rapport_a = w_eval)[i]
                SI w0 > 0 ALORS
                    valeur_limite = derivee_locale / (2 * w0)
                SINON
                    valeur_limite = 0.0
                FIN SI
                integrande[points_singuliers] = valeur_limite
            FIN SI

            # Intègre par la méthode des trapèzes et applique le préfacteur (2 * w0 / pi)
            chi_imag_rec[i] = (2 * w0 / pi) * integrer_trapezes(integrande, bornes = w_int)

        SINON SI config_kk.methode_integration == "trapezoidal" ALORS
            # Exclut une petite fenêtre [-eps, +eps] autour de w0
            masque_valide = valeur_absolue(w_int - w0) >= config_kk.singularity_eps

            w_filtres = w_int[masque_valide]
            chi_filtres = chi_rl_int[masque_valide]

            integrande = chi_filtres / ((w_filtres ^ 2) - (w0 ^ 2))
            chi_imag_rec[i] = -(2 * w0 / pi) * integrer_trapezes(integrande, w_filtres)
        FIN SI

    FIN POUR

    RETOURNER chi_imag_rec
FIN FONCTION
```
## Bruzo FFT

### Fonction d'interpolation

```text
FONCTION interpoler_grille_fft_uniforme(
    omega : vecteur 1D de flottants [taille M],
    chi   : vecteur 1D de flottants [taille M],
    gamma : entier (défaut = 14)
) -> retourne (omega_grille, chi_interpole)

    // --- 1. Validation des entrées ---
    SI gamma < 1 ALORS
        LEVER ERREUR "gamma doit être >= 1"
    FIN SI

    // Conversion en tableaux 1D de flottants double précision (forme : [M])
    w_source   <- convertir_en_flottants_1D(omega)     
    chi_source <- convertir_en_flottants_1D(chi)    

    SI dimension(w_source) != 1 OU dimension(chi_source) != 1
       OU longueur(w_source) != longueur(chi_source)
       OU longueur(w_source) < 2 ALORS
        LEVER ERREUR "omega et chi doivent être des vecteurs 1D de même taille (>= 2)"
    FIN SI

    // --- 2. Tri par pulsation croissante ---
    // indices_tri est un vecteur 1D d'entiers de taille M donnant l'ordre croissant de w_source
    // ex. : si w_source = [10.0, 1.0, 50.0], indices_tri = [1, 0, 2]
    indices_tri <- trier_indices_croissants(w_source)
    w_source    <- w_source[indices_tri]               // forme [M], trié : [0.0, 1.0, 10.0, 50.0]
    chi_source  <- chi_source[indices_tri]             // forme [M], réordonné de la même façon

    // --- 3. Filtrage des fréquences strictement positives pour ln(omega) ---
    // masque_positifs est un vecteur 1D de booléens de taille M (ex. : [FAUX, VRAI, VRAI, VRAI])
    masque_positifs <- (w_source > 0.0)

    SI nombre_de_vrais(masque_positifs) < 2 ALORS
        LEVER ERREUR "Au moins deux pulsations > 0 sont nécessaires pour la spline en ln(omega)"
    FIN SI

    // w_pos et chi_pos sont des vecteurs 1D de taille P (avec P <= M), ex. : P = 3
    // w_pos   : [1.0, 10.0, 50.0]  (strictement croissants et > 0)
    // chi_pos : [0.8, 0.2,  0.05]
    w_pos   <- w_source[masque_positifs]
    chi_pos <- chi_source[masque_positifs]

    // --- 4. Construction de la grille linéaire uniforme de taille N = 2^gamma ---
    // n_points est un scalaire entier : 2^gamma (avec gamma = 14, n_points = 16384)
    n_points <- 2 ^ gamma

    // w_max est un scalaire flottant : dernière (donc plus grande) pulsation triée (ex. : 50.0)
    w_max <- w_source[dernier_indice]

    // dw est un scalaire flottant : pas fréquentiel constant entre deux points voisins
    // ex. : 50.0 / 16384 ≈ 0.0030517...
    dw <- w_max / n_points

    // omega_grille est un vecteur 1D de flottants de taille N :
    // [0 * dw, 1 * dw, 2 * dw, ..., (N - 1) * dw]
    // Remarque : commence à 0.0 et s'arrête à w_max - dw (PAS exactement w_max)
    omega_grille <- [0, 1, 2, ..., n_points - 1] * dw

    // --- 5. Construction de la spline cubique dans l'espace logarithmique u = ln(omega) ---
    // ln(w_pos) est un vecteur 1D de taille P : [ln(1.0), ln(10.0), ln(50.0)]
    // spline_log est un objet de spline cubique (polynômes de degré 3 par morceaux)
    spline_log <- construire_spline_cubique(x = ln(w_pos), y = chi_pos)

    // --- 6. Évaluation sur omega_grille ---
    // chi_interpole est initialisé comme un vecteur 1D de flottants de taille N,
    // rempli partout avec la valeur chi_pos[0] (scalaire flottant).
    // Cela sert de valeur de seocurs là où omega_grille == 0 (car ln(0) n'existe pas).
    chi_interpole <- vecteur_constant(taille = n_points, valeur = chi_pos[0])   // forme [N]

    // masque_grille_pos est un vecteur 1D de booléens de taille N :
    // FAUX à l'indice 0 (où omega_grille[0] = 0.0), VRAI pour les indices 1..N-1
    masque_grille_pos <- (omega_grille > 0.0)

    // omega_grille[masque_grille_pos] a la forme [N - 1] (toutes les fréquences > 0)
    // ln(...) a la forme [N - 1]
    // spline_log(...) renvoie un vecteur 1D de flottants de forme [N - 1],
    // inséré aux positions où masque_grille_pos est VRAI.
    chi_interpole[masque_grille_pos] <- spline_log( ln( omega_grille[masque_grille_pos] ) )

    // --- 7. Retour ---
    // omega_grille : vecteur 1D de flottants [N]
    // chi_interpole : vecteur 1D de flottants [N]
    RETOURNER (omega_grille, chi_interpole)
FIN FONCTION

```
### Algo de reconstruction


```text
FONCTION reconstruire_bruzzoni_fft(
    omega      : vecteur 1D de flottants [taille M],
    chi        : vecteur 1D de flottants [taille M],
    cible      : string ("real" OU "imag"),
    gamma      : entier (défaut = 14),
    type_extrap: string ("none" OU "asymptotic", défaut = "asymptotic")
) -> retourne chi_reconstruit : vecteur 1D de flottants [taille M]

    w_raw   <- convertir_en_flottants_1D(omega)        // forme [M], type flottant
    chi_raw <- convertir_en_flottants_1D(chi)          // forme [M], type flottant

    // Tri croissant des pulsations pour que l'extrapolation asymptotique identifie
    // correctement les bornes w_min et w_max.
    // `ordre` est un vecteur 1D d'entiers de taille M (indices du tri croissant).
    ordre      <- trier_indices_croissants(w_raw)      // forme [M], type entier
    w_trie     <- w_raw[ordre]                         // forme [M], type flottant (trié croissant)
    chi_trie   <- chi_raw[ordre]                       // forme [M], type flottant (aligné sur w_trie)

    // --- Étape 0 : Extrapolation des bords avant interpolation FFT ---
    // Étend le spectre trié vers les basses et hautes fréquences.
    // Si extrapolé avec "asymptotic" et M >= 4 :
    //   w_ext et chi_ext ont la forme [M + 59] (30 points bas + M points + 29 points hauts).
    // Sinon ("none" ou M < 4) :
    //   w_ext et chi_ext gardent la forme [M].
    (w_ext, chi_ext) <- _extrapolate_spectrum(w_trie, chi_trie, extrap_type = type_extrap)

    // --- Étape i : Interpolation sur grille uniforme de taille N = 2^gamma ---
    // n_points = 2^gamma (scalaire entier, ex. : 16384 pour gamma = 14).
    // omega_grille : vecteur 1D de flottants de taille N [0, dw, 2*dw, ..., (N-1)*dw].
    // chi_interpole : vecteur 1D de flottants de taille N (spline cubique en ln(omega) sur w_ext).
    (omega_grille, chi_interpole) <- interpoler_grille_fft_uniforme(w_ext, chi_ext, gamma)

    // n_points : scalaire entier N 
    // demi_n   : scalaire entier N / 2 avec division entière
    n_points <- longueur(omega_grille)
    demi_n   <- n_points DIV_ENTIER 2

    // --- Étape ii : Première FFT directe sur le signal interpolé ---
    // val_fft est un vecteur 1D de nombres complexes de taille N : [z_0, z_1, ..., z_{N-1}]
    // où z_k = partie_reelle_k + i * partie_imaginaire_k
    val_fft <- FFT_directe(chi_interpole)                // forme [N], type complexe

    // re_part et im_part sontdes vecteurs 1D de flottants de taille N 
    re_part <- np.partie_reelle(val_fft).copier()           // forme [N], type flottant
    im_part <- np.partie_imaginaire(val_fft).copier()       // forme [N], type flottant

    // --- Construction du facteur de signe par demi-spectre ---
    // facteur_signe est un vecteur 1D de flottants de taille N :
    //   - indices [0 .. demi_n - 1]     : +(2 / pi)   (première moitié)
    //   - indices [demi_n .. n_points - 1] : -(2 / pi)  (seconde moitié)
    facteur_signe <- vecteur_constant(taille = n_points, valeur = +(2.0 / pi))  // forme [N]
    facteur_signe[demi_n : fin] <- -(2.0 / pi)

    // --- Étape iii : Combinaison / permutation des composantes réelles et imaginaires ---
    // new_re et new_im seront des vecteurs 1D de flottants de taille N
    SI cible == "real" ALORS
        // Reconstruction de la partie réelle à partir de la partie imaginaire :
        // multiplication élément par élément (vecteur [N] .* vecteur [N] -> vecteur [N])
        new_re <- facteur_signe * im_part               
        new_im <- vecteur_zeros(taille = n_points)     

    SINON SI cible == "imag" ALORS
        // Reconstruction de la partie imaginaire à partir de la partie réelle :
        new_re <- vecteur_zeros(taille = n_points)     // forme [N], flottant (tous à 0.0)
        new_im <- facteur_signe * re_part               // forme [N], flottant

    SINON
        LEVER ERREUR "Cible inconnue pour Bruzzo FFT : " + cible
    FIN SI

    // fft_modifiee est un vecteur 1D complexe de taille N : new_re + i * new_im
    fft_modifiee <- new_re + (1j * new_im)               // forme [N], type complexe

    // --- Étape iv : FFT inverse et mise à l'échelle ---
    // FFT_inverse(fft_modifiee) renvoie un vecteur 1D complexe de taille N
    // (déjà divisé par N par la convention standard de la FFT inverse).
    // Multiplication scalaire par pi -> resultat_conv est un vecteur 1D de flottants de taille N.
    resultat_conv <- partie_reelle( FFT_inverse(fft_modifiee) ) * pi   // forme [N], flottant

    // --- Étape v : Ré-interpolation sur la grille de pulsation d'origine `w_raw`
    // interpolation linéaire 1D de `resultat_conv` (défini sur l'abscisse `omega_grille` de taille N)
    // aux points d'abscisse `w_raw` (de taille M, dans l'ordre initial de `omega`).
    // chi_reconstruit est un vecteur 1D de flottants de taille M.
    chi_reconstruit <- interpoler_lineaire_1D(x_cible = w_raw, x_grille = omega_grille, y_grille = resultat_conv)

    RETOURNER chi_reconstruit                          // forme [M], flottant
FIN FONCTION

```