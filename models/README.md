# Modelos locales

Para que el proyecto se pueda descargar y ejecutar en otra computadora, este
repositorio **sí versiona** el clasificador principal y el modelo oficial de
MediaPipe. Los datasets y las transcripciones siguen fuera de Git.

| Archivo | Origen | Tamaño aproximado |
| --- | --- | --- |
| `hand_landmarker.task` | Descargado de Google MediaPipe con `python descargar_modelo.py` | 7.8 MB |
| `clasificador.joblib` | Generado por `python 03_entrenar.py` (comprimido) | 5.5 MB |
| `clasificador.json` | Métricas, clases, letras y fecha del entrenamiento | 27 KB |
| `clasificador_demo.joblib` | Generado por `python -m vozenmanos demo` (A/D/NEUTRO); no se versiona | 0.3 MB |
| `clasificador_demo.json` | Metadatos del modelo de demo; no se versiona | 5 KB |
| `clasificador_v0.3.joblib` | Copia de compatibilidad de la versión anterior; no se versiona | 0.3 MB |

El modelo principal incluido reconoce **A–Z + NEUTRO** (27 clases). Fue
entrenado con el dataset local de tres personas y evaluación agrupada por
`persona__sesion` (LOSO). El número de exactitud del JSON es una referencia
interna, no una prueba externa.

## Esquemas de características

- **v1 (63):** solo coordenadas normalizadas. Es el esquema de la versión 0.4.
- **v2 (98):** 63 coordenadas + 35 medidas geométricas de la mano. Es el
  esquema actual.

`GesturePredictor` acepta 63 coordenadas crudas y las expande si el modelo
espera 98. El JSON de metadatos guarda `n_features` y `esquema_features` para
auditar qué esquema usa cada modelo.

## Modelo de demo

El modelo de demo solo reconoce las letras migradas de `data/muestras.csv`
(A, D y `NEUTRO`). Se guarda separado para no confundirlo con el abecedario
completo. Si el modelo principal no contiene letras, `06_jugar.py` usa la demo
automáticamente.

## Regenerar el modelo

```powershell
python 03_entrenar.py
```

El comando escribe `clasificador.joblib` comprimido y actualiza
`clasificador.json`. Antes de subir un modelo nuevo, comprueba:

```powershell
python -m vozenmanos doctor --sin-camara
python -m vozenmanos estado
```

## Advertencia de seguridad

No cargues modelos de fuentes no confiables: `joblib`/pickle puede ejecutar
código al deserializar. Entrena tus propios modelos o revisa el origen del
archivo.
