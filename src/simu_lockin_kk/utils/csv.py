import numpy as np


def load_csv(
    chemin_csv: str,
    delimiter: str = ",",
    skiprows: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Charge un fichier CSV à 3 colonnes et renvoie trois tableaux NumPy."""
  col1, col2, col3 = np.loadtxt(
      chemin_csv,
      delimiter=delimiter,
      skiprows=skiprows,
      unpack=True,
  )
  return col1, col2, col3



#a, b, c = load_csv("donnees.csv", delimiter=",", skiprows=1)