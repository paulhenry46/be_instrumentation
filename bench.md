## Imag
[1/4] N_freqs = 10 | Écoulé : 0.0s | ETA calcul en cours...
  -> Génération et démodulation de 10 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 5.78 ms | pic 1.76 MB | RMS 2.1641e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 3.04 ms | pic 0.01 MB | RMS 6.0601e-02
  [Fin étape 1/4 en 4.88s]

[2/4] N_freqs = 100 | Écoulé : 4.9s | ETA ~14.6s
  -> Génération et démodulation de 100 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 4.87 ms | pic 1.76 MB | RMS 1.8340e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 20.99 ms | pic 0.02 MB | RMS 1.3622e-03
  [Fin étape 2/4 en 4.99s]

[3/4] N_freqs = 1000 | Écoulé : 9.9s | ETA ~9.9s
  -> Génération et démodulation de 1000 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 5.00 ms | pic 1.79 MB | RMS 1.8534e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 200.92 ms | pic 0.11 MB | RMS 1.2282e-03
  [Fin étape 3/4 en 13.06s]

[4/4] N_freqs = 10000 | Écoulé : 22.9s | ETA ~7.6s
  -> Génération et démodulation de 10000 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 8.03 ms | pic 2.29 MB | RMS 2.6681e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 6283.19 ms | pic 1.01 MB | RMS 1.8554e-02
  [Fin étape 4/4 en 210.46s]

------------------------------------------------------------------------------
 N_freqs | Méthode  | Médiane (ms) | Moyenne (ms) | Pic mém. (MB) |        RMS
------------------------------------------------------------------------------
      10 | Bruzo    |         5.78 |         6.15 |          1.76 | 2.1641e-01
      10 | Cauchy   |         3.04 |         3.16 |          0.01 | 6.0601e-02
     100 | Bruzo    |         4.87 |         4.85 |          1.76 | 1.8340e-01
     100 | Cauchy   |        20.99 |        20.90 |          0.02 | 1.3622e-03
    1000 | Bruzo    |         5.00 |         5.00 |          1.79 | 1.8534e-01
    1000 | Cauchy   |       200.92 |       222.68 |          0.11 | 1.2282e-03
   10000 | Bruzo    |         8.03 |         8.26 |          2.29 | 2.6681e-01
   10000 | Cauchy   |      6283.19 |      6233.50 |          1.01 | 1.8554e-02
------------------------------------------------------------------------------
## Real
(venv) paulhenrys@spci-ldlc:~/Documents/dev/be_instrumentation/src$ python benchmark/execution_time.py

[1/4] N_freqs = 10 | Écoulé : 0.0s | ETA calcul en cours...
  -> Génération et démodulation de 10 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 7.00 ms | pic 1.76 MB | RMS 2.1641e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 3.77 ms | pic 0.01 MB | RMS 6.0601e-02
  [Fin étape 1/4 en 5.49s]

[2/4] N_freqs = 100 | Écoulé : 5.5s | ETA ~16.5s
  -> Génération et démodulation de 100 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 5.59 ms | pic 1.76 MB | RMS 1.8340e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 26.63 ms | pic 0.02 MB | RMS 1.3622e-03
  [Fin étape 2/4 en 5.79s]

[3/4] N_freqs = 1000 | Écoulé : 11.3s | ETA ~11.3s
  -> Génération et démodulation de 1000 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 5.71 ms | pic 1.79 MB | RMS 1.8534e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 221.87 ms | pic 0.11 MB | RMS 1.2282e-03
  [Fin étape 3/4 en 15.34s]

[4/4] N_freqs = 10000 | Écoulé : 26.6s | ETA ~8.9s
  -> Génération et démodulation de 10000 fréquences...
  -> Mesure Bruzo (25 répétitions + warm-up)...
     OK Bruzo : médiane 7.72 ms | pic 2.29 MB | RMS 2.6681e-01
  -> Mesure Cauchy (25 répétitions + warm-up)...
     OK Cauchy : médiane 8029.40 ms | pic 1.01 MB | RMS 1.8554e-02
  [Fin étape 4/4 en 264.26s]

------------------------------------------------------------------------------
 N_freqs | Méthode  | Médiane (ms) | Moyenne (ms) | Pic mém. (MB) |        RMS
------------------------------------------------------------------------------
      10 | Bruzo    |         7.00 |         6.89 |          1.76 | 2.1641e-01
      10 | Cauchy   |         3.77 |         4.44 |          0.01 | 6.0601e-02
     100 | Bruzo    |         5.59 |         5.70 |          1.76 | 1.8340e-01
     100 | Cauchy   |        26.63 |        26.83 |          0.02 | 1.3622e-03
    1000 | Bruzo    |         5.71 |         5.76 |          1.79 | 1.8534e-01
    1000 | Cauchy   |       221.87 |       248.97 |          0.11 | 1.2282e-03
   10000 | Bruzo    |         7.72 |         8.08 |          2.29 | 2.6681e-01
   10000 | Cauchy   |      8029.40 |      8203.04 |          1.01 | 1.8554e-02
------------------------------------------------------------------------------