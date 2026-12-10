# Datos locales

Este directorio guarda información derivada de la cámara. **No se versiona** en
Git para proteger la privacidad de las personas participantes. No se almacenan
imágenes ni vídeo: solo coordenadas normalizadas de 21 puntos de la mano.

## Archivos

| Ruta | Contenido |
| --- | --- |
| `abecedario.csv` | Dataset principal del juego: letras A–Z y `NEUTRO` (sin Ñ, LL ni RR) |
| `abecedario_original_con_letras_retiradas.csv` | Respaldo local del dataset anterior, conserva Ñ/LL/RR; no se usa para entrenar |
| `muestras.csv` | Dataset antiguo de la versión 0.4; se conserva para migrarlo |
| `demo/abecedario_demo.csv` | Dataset de demo migrado (A, D, NEUTRO) |
| `referencia/abecedario_lsm.png` | Lámina de referencia que aporta el usuario |
| `transcripciones/` | Nombres y textos exportados por la interfaz o la CLI |

## Esquema del CSV

Cada fila tiene 66 columnas:

| Columna | Contenido |
| --- | --- |
| `etiqueta` | Letra (`A`–`Z`) o `NEUTRO` |
| `persona` | Identificador anonimizado, por ejemplo `p01` |
| `sesion` | Identificador de sesión, por ejemplo `s01` |
| `p0_x`, `p0_y`, `p0_z` … `p20_z` | 63 coordenadas normalizadas de la mano |

Las 35 características geométricas del modelo (extensión de dedos, ángulos,
distancias entre puntas) se calculan al entrenar y al predecir; no se guardan en
el CSV.

## Recolección

```powershell
python 02_recolectar.py --alfabeto --persona p01 --sesion s01
python 02_recolectar.py --letras ABCD --persona p01 --sesion s01
python 02_recolectar.py --etiqueta A --persona p01 --sesion s01 --auto
```

- Graba varias sesiones por persona y varias personas por letra.
- Reserva al menos una persona completa para una prueba externa; no la uses para
  entrenar ni para ajustar umbrales.
- Varía posición, distancia y ángulo sin cambiar la configuración de la seña.
- No registres `NEUTRO` sin mano: el recolector solo guarda si detecta una mano.

## Etiquetas retiradas

El vocabulario actual es **A–Z + NEUTRO**. La Ñ y las letras dobles LL y RR ya no
se recolectan ni se entrenan. Al escribir un nombre, la Ñ se convierte en N
(`MUÑOZ → MUNOZ`).

Si tienes un CSV antiguo con esas etiquetas:

- el entrenamiento las excluye automáticamente y las informa por consola;
- `doctor` y `estado` las muestran como etiquetas fuera del abecedario;
- el respaldo `abecedario_original_con_letras_retiradas.csv` conserva las filas
  originales por si necesitas consultarlas;
- puedes limpiar el CSV principal con el filtro de `VALID_LABELS` o migrarlo a
  un archivo nuevo.

## Migración del dataset antiguo

El archivo `muestras.csv` **no se borra**. Para copiarlo al esquema nuevo:

```powershell
python -m vozenmanos migrar --mapa PUNO_CERRADO=A --mapa INDICE_ARRIBA=D
```

El comando escribe `data/abecedario.csv` y descarta, informando, las etiquetas
que no sean letras o `NEUTRO`. Si el destino ya existe, usa `--forzar` solo
después de hacer una copia de seguridad.

La demo usa un destino separado para no mezclar el modelo de prueba con el
modelo completo:

```powershell
python -m vozenmanos demo --solo-preparar
```

## Lámina de referencia

Guarda la imagen en `referencia/abecedario_lsm.png`. La pestaña **Progreso** la
muestra si existe. La imagen no se versiona; revisa su licencia y cita la
fuente. No copies material sin autorización.

## Privacidad

Las coordenadas son datos de movimiento y pueden ser sensibles. Pide
consentimiento informado, anonimiza personas, controla el acceso y define un plan
de eliminación. No publiques el CSV ni las transcripciones sin revisar
privacidad, licencias y consentimiento.
