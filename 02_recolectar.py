"""Recolector del abecedario LSM por persona y sesión.

Uso guiado:
    python 02_recolectar.py --alfabeto --persona p01 --sesion s01
    python 02_recolectar.py --letras ABCD --persona p01 --sesion s01
    python 02_recolectar.py --letras A,B,NEUTRO --persona p01 --sesion s01
    python 02_recolectar.py --etiqueta A --persona p01 --sesion s01 --auto

Controles: S guardar, P pausa, R auto, N saltar (modo guiado), Q salir.
"""
from vozenmanos.collection import main

if __name__ == "__main__":
    raise SystemExit(main())
