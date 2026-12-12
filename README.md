# BE Instrumentation
Ce repo est destiné à accueillir le code de la chaine expérimentale d'acquisition.
## Installation
Les modules ont été testé avec python 3.14. Nous ne garatissons pas la compatibilité avec python < 3.

Avant l'installation, nous conseillons l'usage d'un environnement virtuel lié à ce projet. Nous utilions dans cet exemple venv.

- `python3 -m venv venv`

- `source venv/bin/activate`

- `pip install -e ".[dev]"`

## Usage
### Analyse et simulation de données
Pour utiliser les modules principaux, i.e. ceux écrits dans `simu_lockin_kk`, il est conseillé de créer un notebook dans le dossier `notebooks` et d'importer les fonctions nécessaires. Les notebooks de demo déjà présents peuvent servir d'exemple.
### Benchmark
Pour réaliser les benchmarks en revanche, nous déconseillons l'usage de Jupyter notebook, dont la gestion de la mémoire peut interférer avec les résultats.

Pour l'exécuter :
- `cd src`
- `python benchmark/execution_time.py`

Pour modifier les fréquences et données utilisées, vous pouvez directement les variables données à `benchmark_test()` de `execution_time.py`.
## Documentation
De la documentation générale se trouve dans `/docs` et la documentation destinée à l'équipe de développement se trouve dans `/docs/dev`.
