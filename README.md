# VozEnManos AI — Juego de deletreo LSM (v0.6.0)

Prototipo académico en Python para **deletrear nombres con el abecedario de la
Lengua de Señas Mexicana (LSM)** frente a la cámara. El sistema reconoce poses
estáticas de una mano, las convierte en letras y las acumula en texto; incluye
un reto de nombre, un modo de práctica con puntaje y una vista de progreso.

> **Alcance:** demo educativa y experimental. No traduce la LSM completa ni
> sustituye a intérpretes profesionales. Algunas letras de la lámina incluyen
> movimiento (J, K, X, Z); un modelo estático puede confundirlas con su pose
> final. Valida cada seña con una persona usuaria competente antes de entrenar
> o presentar el proyecto.

## Abecedario simplificado

Esta versión usa **solo A–Z** para facilitar la recolección y la demo:

- se retiraron la **Ñ** y las letras dobles **LL** y **RR**;
- la **Ñ se escribe como N** al capturar un nombre (`MUÑOZ → MUNOZ`);
- las letras con movimiento se limitan a **J, K, X y Z**;
- el modelo incluido reconoce las 26 letras + `NEUTRO` (27 clases).

Los datos antiguos con Ñ, LL o RR se conservan en un respaldo local y ya no se
usan para entrenar.

## Lo nuevo en esta versión

- **Modelo listo para usar:** el repositorio incluye
  `models/clasificador.joblib` y `models/hand_landmarker.task`, así que tu
  compañero puede clonar, instalar dependencias y jugar sin reentrenar.
- **Umbrales más cómodos:** confianza `0.45`, retención `0.40 s` y gracia
  `0.30 s`. La seña se confirma antes y con menos exigencia que en v0.5.0.
- **Arranque guiado:** `iniciar.ps1` crea el entorno, instala dependencias,
  descarga el modelo de manos si falta y abre el juego.
- **Abecedario A–Z:** menos clases, menos confusiones y una cuadrícula más
  simple en la pestaña Progreso.
- **Modelo comprimido:** el `.joblib` pasó de ~66 MB a ~5.5 MB para poder
  compartirlo por GitHub sin Git LFS.

## Requisitos

- Windows 11, webcam y Python **3.11 x64** (recomendado).
- Conexión a Internet solo para instalar paquetes y descargar el modelo de manos.
- El detector y el clasificador se ejecutan localmente.
- No se guardan imágenes ni vídeo: solo coordenadas normalizadas.

## Instalación rápida desde GitHub

```powershell
git clone https://github.com/TU_USUARIO/VozEnManos_AI_Starter.git
cd VozEnManos_AI_Starter
.\iniciar.ps1
```

El script hace todo lo necesario y abre la interfaz. Si PowerShell bloquea la
ejecución de scripts:

```powershell
powershell -ExecutionPolicy Bypass -File .\iniciar.ps1
```

### Instalación manual

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python descargar_modelo.py
python -m vozenmanos doctor
python 06_jugar.py
```

Si Windows bloquea la activación de scripts, usa el Python del entorno
directamente:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe descargar_modelo.py
.\.venv\Scripts\python.exe -m vozenmanos doctor
.\.venv\Scripts\python.exe 06_jugar.py
```

Si ya tienes **opencv-python** y **opencv-contrib-python** instalados a la vez,
conserva solo el paquete `contrib` para evitar conflictos:

```powershell
python -m pip uninstall opencv-python
```

## Cómo se juega

### Pestaña Escribir

1. Escribe un nombre en el campo de reto (por ejemplo `ANA`, `JOSE`, `MARIA`) y
   pulsa **Comenzar reto**. También puedes elegir **Modo libre**.
2. La app muestra la siguiente letra esperada.
3. Haz la seña frente a la cámara y mantenla hasta que la barra de retención se
   complete.
4. Si la letra es correcta, avanza; si no, la app te dice cuál esperaba.
5. Al completar el nombre, aparece una celebración con confeti y se guarda una
   transcripción en `data/transcripciones/`.

Para repetir una letra seguida (por ejemplo la A de `ANA`), suelta la mano o
pasa por `NEUTRO` antes de volver a hacer la seña. La app no escribe `NEUTRO`.

Atajos: **Espacio** pausa la cámara, **Ctrl+Z** borra, **Ctrl+L** limpia y
**Ctrl+Enter** pronuncia el texto.

### Pestaña Practicar

Muestra una letra objetivo con su nombre, pista y consejo. Cada acierto suma
puntos y aumenta la racha; cada error reinicia la racha. Puedes cambiar de letra
con **Siguiente letra** o elegir una desde la cuadrícula de progreso. Las letras
con movimiento se marcan con un borde ámbar y la etiqueta **CON MOVIMIENTO**.

### Pestaña Progreso

Resume el modelo actual, las letras entrenadas, el número de muestras por letra
y los avisos del dataset. La cuadrícula usa colores:

- **Verde:** 30+ muestras y letra entrenada.
- **Ámbar:** pocas muestras.
- **Azul:** letra entrenada sin muestras actuales.
- **Gris:** letra sin datos o sin entrenar.

Si tu compañero clona el repositorio sin el CSV de muestras, la pestaña
Progreso mostrará el modelo y la cuadrícula sin conteos. El juego sigue
funcionando con el modelo incluido.

## Flujo completo con tu propio abecedario

### 1. Verificar el entorno

```powershell
python -m vozenmanos doctor
```

Si la cámara no responde, prueba otro índice: `--camara 1`.

### 2. Validar las señas

Antes de recolectar, contrasta cada letra con la lámina y, idealmente, con una
persona usuaria de LSM. Documenta la fuente. El
[Glosario Digital LSM de INDISCAPACIDAD CDMX](https://lsm.indiscapacidad.cdmx.gob.mx/)
es un punto de partida; revisa licencias y consentimiento.

### 3. Recolectar letras

Recorre todo el abecedario:

```powershell
python 02_recolectar.py --alfabeto --persona p01 --sesion s01
```

Solo algunas letras:

```powershell
python 02_recolectar.py --letras ABCD --persona p01 --sesion s01
python 02_recolectar.py --letras A,B,C --persona p01 --sesion s01
```

Solo las letras que tienen menos de 30 muestras:

```powershell
python 02_recolectar.py --alfabeto --faltantes --persona p01 --sesion s02
```

Una sola letra:

```powershell
python 02_recolectar.py --etiqueta A --persona p01 --sesion s01 --auto
```

Controles durante la recolección:

- **S** o **Espacio**: guardar una muestra.
- **P**: pausar o reanudar el auto-guardado.
- **R**: activar/desactivar auto-guardado (modo de una letra).
- **N**: saltar la letra (modo guiado).
- **Q** o **ESC**: salir.

Repite con otra persona y sesión. La unidad de evaluación es
`persona__sesion`; nunca se mezcla una sesión entre entrenamiento y prueba.
Varía posición, distancia y ángulo sin cambiar la configuración de la seña.

### 4. Entrenar y evaluar

```powershell
python 03_entrenar.py
```

El script:

1. Valida el CSV y muestra avisos de calidad y cobertura.
2. Excluye etiquetas que no sean letras A–Z o `NEUTRO` (salvo
   `--incluir-otras`).
3. Construye pliegues agrupados por `persona__sesion`.
4. Compara RandomForest y MLP.
5. Reporta exactitud media, exactitud agregada, matriz de confusión y las
   confusiones más frecuentes.
6. Reentrena el mejor modelo con todas las muestras y guarda
   `models/clasificador.joblib` (comprimido) + `models/clasificador.json`.

Opciones útiles:

```powershell
python 03_entrenar.py --salida models/prueba.joblib
python 03_entrenar.py --seed 123
```

### 5. Jugar

```powershell
python 06_jugar.py
python 06_jugar.py --practicar
python 05_interfaz.py --modelo models/clasificador.joblib
```

## Umbrales y sensibilidad

El filtro de estabilidad tiene tres parámetros:

| Parámetro | Valor por defecto | Qué controla |
| --- | --- | --- |
| `--umbral` | `0.45` | Confianza mínima para aceptar una predicción |
| `--estabilidad` | `0.40` | Segundos que hay que mantener la seña |
| `--gracia` | `0.30` | Tolerancia ante pérdidas breves de mano |

Los valores son operativos, no una probabilidad calibrada. Si en tu cámara o
con tu iluminación la app confirma letras falsas, sube el umbral o la
estabilidad:

```powershell
python 06_jugar.py --umbral 0.55 --estabilidad 0.50
```

Si tarda demasiado, bájalos:

```powershell
python 06_jugar.py --umbral 0.40 --estabilidad 0.35
```

## Modo OpenCV (sin interfaz)

```powershell
python 04_reconocer.py --nombre ANA --voz
python 04_reconocer.py --modo practicar --letras A,B,C --voz
python 04_reconocer.py --guardar
```

Controles en escritura: **S** guardar, **Enter** pronunciar, **F** finalizar,
**C** limpiar, **Retroceso** borrar, **Q/ESC** salir. En práctica: **N** nueva
letra, **C** reiniciar puntaje, **Enter** pronunciar la letra objetivo.

## Comandos de la CLI

| Comando | Para qué sirve |
| --- | --- |
| `python -m vozenmanos` | Menú interactivo |
| `python -m vozenmanos doctor` | Dependencias, dataset, modelo y cámara |
| `python -m vozenmanos detectar` | Probar cámara y landmarks |
| `python -m vozenmanos recolectar --persona p01 --sesion s01 --alfabeto` | Grabar letras |
| `python -m vozenmanos entrenar` | Comparar modelos y guardar el mejor |
| `python -m vozenmanos escribir --nombre ANA --voz` | Deletrear en OpenCV |
| `python -m vozenmanos practicar --letras A,B,C` | Practicar en OpenCV |
| `python -m vozenmanos interfaz` | Abrir la interfaz de escritorio |
| `python -m vozenmanos alfabeto` | Ver cobertura del abecedario |
| `python -m vozenmanos demo` | Demo rápida A/D/NEUTRO (requiere datos locales) |
| `python -m vozenmanos migrar` | Migrar un dataset antiguo |
| `python -m vozenmanos descargar` | Descargar el modelo de MediaPipe |
| `python -m vozenmanos estado` | Ver dataset y modelo actuales |

Los scripts numerados siguen funcionando como accesos directos:

```powershell
python 01_detectar.py
python 02_recolectar.py --alfabeto --persona p01 --sesion s01
python 03_entrenar.py
python 04_reconocer.py --nombre ANA --voz
python 05_interfaz.py
python 06_jugar.py
```

## Dataset y migración

El dataset vive en `data/abecedario.csv` y conserva el esquema de 66 columnas:

| Columna | Contenido |
| --- | --- |
| `etiqueta` | Letra (`A`–`Z`) o `NEUTRO` |
| `persona` | Identificador anonimizado, por ejemplo `p01` |
| `sesion` | Identificador de sesión, por ejemplo `s01` |
| `p0_x`, `p0_y`, `p0_z` … `p20_z` | 63 coordenadas normalizadas de la mano |

Las 35 características geométricas se calculan al entrenar y al predecir; no se
duplican en el CSV. El archivo antiguo `data/muestras.csv` **se conserva**. Para
migrarlo:

```powershell
python -m vozenmanos migrar --mapa PUNO_CERRADO=A --mapa INDICE_ARRIBA=D
```

La demo usa un destino separado (`data/demo/abecedario_demo.csv`) y un modelo
separado (`models/clasificador_demo.joblib`) para no confundirlos con el modelo
completo.

### Datos que no se versionan

Por privacidad, el repositorio **no incluye** `data/abecedario.csv` ni las
transcripciones. Sí incluye el modelo ya entrenado y el modelo oficial de
MediaPipe. Si quieres publicar el dataset, revisa consentimiento, anonimización
y licencias.

## Cómo funciona

```
webcam
  └─ espejo horizontal
      └─ MediaPipe Hand Landmarker (21 puntos)
          └─ normalización: trasladar a la muñeca y escalar por palma
              └─ 63 coordenadas
                  └─ 35 características geométricas (dedos, ángulos, puntas)
                      └─ 98 características
                          └─ RandomForest o MLP
                              └─ suavizado de probabilidades
                                  └─ filtro de estabilidad
                                      └─ letra confirmada
                                          └─ reto de nombre / práctica / voz
```

La normalización reduce diferencias de posición y tamaño, pero no elimina toda
la variación de perspectiva o rotación ni equivale a 3D métrico. El modelo es de
una mano y pose estática.

## Evaluación y honestidad

- La métrica principal es la **exactitud media por pliegue** dejando una sesión
  completa fuera. También se muestra la exactitud agregada y la matriz de
  confusión.
- El modelo final se reentrena con todo el dataset después de comparar. Por eso
  el número no debe interpretarse como una prueba externa.
- Con una sola persona en el dataset, los resultados **no demuestran
  generalización**. Reserva una persona completa para evaluación externa.
- Los scores de `predict_proba` pueden no estar calibrados. El umbral es
  operativo, no una promesa de exactitud.
- Las letras con movimiento se aprenden como pose estática; su precisión será
  menor y no deben presentarse como traducción completa de la LSM.
- La demo migrada alcanza métricas altas porque las clases son muy distintas y
  provienen de una sola persona; no es evidencia de un abecedario completo.

## Estructura

```
VozEnManos_AI_Starter/
  iniciar.ps1             # instalación y arranque en un paso
  01_detectar.py          # cámara + landmarks
  02_recolectar.py        # recolección guiada del abecedario
  03_entrenar.py          # entrenamiento y evaluación
  04_reconocer.py         # deletreo/práctica en OpenCV
  05_interfaz.py          # interfaz de escritorio
  06_jugar.py             # abre el juego con el mejor modelo disponible
  descargar_modelo.py     # descarga el modelo oficial de manos
  vozenmanos/
    cli.py                # menú y comandos unificados
    letters.py            # abecedario A-Z, nombres, pistas y validación
    features.py           # 63 coordenadas + 35 características geométricas
    dataset.py            # validación, resumen, escritura y migración
    collection.py         # recolección guiada
    training.py           # comparación y evaluación agrupada
    recognition.py        # predictor, suavizado y estabilidad
    spelling.py           # reto de nombre, práctica y escritura
    inference.py          # modo OpenCV
    app.py                # interfaz CustomTkinter
    demo.py               # migración y modelo de demo
    vision.py             # cámara, MediaPipe, features y HUD
    speech.py             # TTS en hilo secundario
    doctor.py             # diagnóstico y estado
    download.py           # descarga atómica del modelo
    config.py             # rutas y constantes
  data/                   # datos locales (no versionados)
  models/                 # modelo entrenado + MediaPipe (sí versionados)
  docs/                   # arquitectura, plan, abecedario y demo
  tests/                  # pruebas unitarias
```

## Pruebas

```powershell
python -m unittest discover -s tests -v
```

Opcional, con el entorno de desarrollo:

```powershell
python -m pip install -r requirements-dev.txt
pytest
ruff check .
```

## Solución de problemas

| Síntoma | Qué revisar |
| --- | --- |
| No abre la cámara | Prueba `--camara 1`; cierra otras apps que usen la webcam; revisa permisos de Windows |
| `Falta models/hand_landmarker.task` | Ejecuta `python descargar_modelo.py` o vuelve a correr `iniciar.ps1` |
| `Falta models/clasificador.joblib` | Ejecuta `python 03_entrenar.py` o `python -m vozenmanos demo` |
| El modelo no contiene letras | El modelo antiguo usa etiquetas viejas; usa el modelo incluido o reentrena |
| El nombre no avanza | Comprueba que la letra esperada esté entrenada; revisa `Progreso` |
| La misma letra no se repite | Suelta la mano o pasa por `NEUTRO` antes de repetirla |
| Error al importar `mediapipe` | Usa Python 3.11 x64 y reinstala `requirements.txt` |
| Ruido/conflicto con OpenCV | Conserva solo `opencv-contrib-python`; desinstala `opencv-python` |
| TTS no disponible | Comprueba `pyttsx3` y las voces de Windows; el resto sigue funcionando |
| PowerShell bloquea scripts | Usa `powershell -ExecutionPolicy Bypass -File .\iniciar.ps1` |
| La letra se confirma demasiado rápido | Sube `--umbral 0.55 --estabilidad 0.50` |

## Datos, privacidad y uso responsable

- No se almacenan imágenes ni vídeo, solo coordenadas normalizadas.
- Las coordenadas siguen siendo datos de movimiento: pide consentimiento,
  anonimiza personas y custodia el dataset.
- No entrenes con señas no verificadas ni publiques datos de participantes sin
  autorización.
- Separa participantes y sesiones de evaluación para no inflar el desempeño.
- Uso educativo/prototipo; no sustituye a intérpretes profesionales.

## Próximos pasos

- Completar el abecedario con varias personas y 2+ sesiones por letra.
- Reservar una persona completa para prueba externa.
- Validar cada seña con personas usuarias de LSM.
- Añadir un modelo temporal para J, K, X y Z.
- Calibrar probabilidades y ajustar el umbral con validación.
- Extender a dos manos, movimiento y contexto facial/corporal.

## Documentación y fuentes

- [Guía del abecedario](docs/ABECEDARIO.md)
- [Guía de la demo](docs/DEMO.md)
- [Plan de trabajo](docs/PLAN.md)
- [Arquitectura](docs/ARQUITECTURA.md)
- [Historial de cambios](CHANGELOG.md)
- [Guía de datos](data/README.md)
- [Guía de modelos](models/README.md)
- [Guía oficial MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python)
- [Modelo oficial](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)
- [Glosario LSM INDISCAPACIDAD](https://lsm.indiscapacidad.cdmx.gob.mx/)
