"""Interfaz de escritorio: escribe tu nombre o practica el abecedario LSM.

Uso:
    python 05_interfaz.py
    python 05_interfaz.py --practicar
    python 05_interfaz.py --modelo models/clasificador_demo.joblib

La interfaz incluye las pestañas Escribir, Practicar y Progreso.
"""
from vozenmanos.app import main

if __name__ == "__main__":
    raise SystemExit(main())
