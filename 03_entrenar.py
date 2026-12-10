"""Entrena y compara RandomForest y MLP para el abecedario LSM.

Uso:
    python 03_entrenar.py
    python 03_entrenar.py --datos data/abecedario.csv --salida models/clasificador.joblib
    python 03_entrenar.py --seed 123

El entrenamiento excluye etiquetas que no sean letras (A-Z) o NEUTRO, salvo
que se indique --incluir-otras.
"""
from vozenmanos.training import main

if __name__ == "__main__":
    raise SystemExit(main())
