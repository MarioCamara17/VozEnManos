"""Deletreo en vivo con OpenCV: escribe un nombre o practica letras.

Uso:
    python 04_reconocer.py
    python 04_reconocer.py --nombre ANA --voz
    python 04_reconocer.py --modo practicar --letras A,B,C --voz
    python 04_reconocer.py --guardar

Controles: S guardar, Enter pronunciar, F finalizar, C limpiar, Q salir.
En práctica: N nueva letra, C reiniciar puntaje.
"""
from vozenmanos.inference import main

if __name__ == "__main__":
    raise SystemExit(main())
