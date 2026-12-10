# Guía del abecedario LSM

Este proyecto usa una versión **simplificada** del abecedario de la Lengua de
Señas Mexicana (LSM): las letras **A–Z**. Se retiraron la Ñ y las letras dobles
**LL** y **RR** para reducir el número de clases y facilitar la recolección, el
entrenamiento y la presentación.

La referencia visual es la lámina que el usuario coloca en
`data/referencia/abecedario_lsm.png`.

> Las descripciones son una guía de práctica, no una fuente normativa. Valida
> cada seña con una persona usuaria competente y con material oficial antes de
> recolectar o presentar el proyecto.

## Orden del abecedario

```
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
```

## Letras y pistas

| Letra | Nombre | Pista | Dificultad | Tipo |
| --- | --- | --- | --- | --- |
| A | a | Puño cerrado con el pulgar al costado. | 1 | Estática |
| B | be | Mano abierta, dedos juntos y palma al frente. | 1 | Estática |
| C | ce | Mano curvada formando una C. | 1 | Estática |
| D | de | Índice extendido hacia arriba; el resto en puño. | 1 | Estática |
| E | e | Puño con el pulgar cruzado al frente. | 2 | Estática |
| F | efe | Mano abierta con el pulgar separado. | 2 | Estática |
| G | ge | Índice extendido horizontalmente. | 2 | Estática |
| H | hache | Índice y medio extendidos horizontalmente. | 2 | Estática |
| I | i | Meñique extendido; el resto en puño. | 1 | Estática |
| J | jota | Meñique extendido y traza una J en el aire. | 3 | Movimiento |
| K | ka | Índice y medio arriba, pulgar entre ellos. | 3 | Movimiento |
| L | ele | Índice y pulgar formando una L. | 1 | Estática |
| M | eme | Tres dedos sobre el pulgar. | 3 | Estática |
| N | ene | Dos dedos sobre el pulgar. | 2 | Estática |
| O | o | Dedos curvados formando una O. | 1 | Estática |
| P | pe | Índice y medio hacia abajo; pulgar recogido. | 3 | Estática |
| Q | cu | Pulgar e índice hacia abajo formando un círculo. | 3 | Estática |
| R | erre | Índice y medio cruzados. | 2 | Estática |
| S | ese | Puño cerrado. | 1 | Estática |
| T | te | Puño con el pulgar entre índice y medio. | 2 | Estática |
| U | u | Índice y medio juntos hacia arriba. | 1 | Estática |
| V | uve | Índice y medio separados en V. | 1 | Estática |
| W | uve doble | Índice, medio y anular extendidos. | 1 | Estática |
| X | equis | Índice doblado en gancho. | 3 | Movimiento |
| Y | ye | Pulgar y meñique extendidos. | 2 | Estática |
| Z | zeta | Índice extendido y traza una Z en el aire. | 3 | Movimiento |

La dificultad es orientativa (1 = fácil, 3 = difícil) y se usa solo para la
interfaz.

## Letras estáticas y dinámicas

El modelo es de **pose estática**: recibe una foto de la mano y devuelve una
letra. Las letras marcadas como movimiento incluyen una trayectoria o giro en la
lámina:

- **J**: la pose final se parece a la I.
- **K**: el pulgar y los dedos cambian de posición.
- **X**: el índice se dobla en gancho.
- **Z**: el índice traza una Z.

El modelo puede aprender la pose final, pero no la trayectoria. Por eso la
interfaz las marca con borde ámbar y la documentación no las presenta como
resueltas. Una mejora futura es grabar secuencias y entrenar un modelo temporal.

## Recolectar una letra

```powershell
python 02_recolectar.py --etiqueta A --persona p01 --sesion s01 --auto
```

Controles: **S** guardar, **R** auto, **P** pausa, **Q** salir.

Recomendaciones:

- 30+ muestras por letra y sesión.
- 2+ sesiones por persona.
- Varias personas, con una reservada para prueba externa.
- Variar posición, distancia y ángulo sin cambiar la seña.
- Revisar la pista de la letra antes de grabar.

## Recolectar el abecedario

```powershell
python 02_recolectar.py --alfabeto --persona p01 --sesion s01
python 02_recolectar.py --letras ABCD --persona p01 --sesion s01
python 02_recolectar.py --letras A,B,C --persona p01 --sesion s01
python 02_recolectar.py --alfabeto --faltantes --persona p01 --sesion s02
```

`--faltantes` usa `--minimo 30` por defecto. El modo guiado muestra una cuenta
atrás y guarda automáticamente; **N** salta la letra y **Q** sale.

## Ver cobertura

```powershell
python -m vozenmanos alfabeto
python -m vozenmanos estado
```

La pestaña **Progreso** muestra el conteo por letra y distingue:

- verde: 30+ muestras y letra entrenada;
- ámbar: pocas muestras;
- azul: letra entrenada sin muestras actuales;
- gris: sin datos o sin entrenar.

## Escribir nombres

La app normaliza el nombre:

- mayúsculas;
- sin espacios ni signos;
- los acentos se convierten a la letra base (Á → A);
- la **Ñ se convierte en N** (`MUÑOZ → MUNOZ`).

Por eso `José María` se convierte en `JOSEMARIA`, y `Ñandú` en `NANDU`. Las
letras dobles LL y RR no forman parte del abecedario de esta versión.

## Validación y límites

- La lámina y las pistas no sustituyen a una persona usuaria de LSM.
- La configuración de una seña puede variar por región, escuela o persona.
- El modelo es de una mano y no usa rostro, torso ni contexto.
- Un score alto no es una probabilidad calibrada.
- No presentes el proyecto como traductor automático de LSM.
