# Arquitectura · VozEnManos AI v0.6.0

## Objetivo

Convertir una imagen de webcam en letras del abecedario LSM para **escribir un
nombre** o **practicar letras**. El diseño prioriza que el flujo sea auditable,
que la evaluación no se infle mezclando sesiones y que el juego sea utilizable
sin ocultar las limitaciones del modelo estático.

## Flujo de datos

```
Cámara
  │  frame BGR
  ▼
Espejo horizontal
  ▼
MediaPipe Hand Landmarker (1 mano, 21 puntos)
  │  landmarks normalizados por MediaPipe
  ▼
features(): restar muñeca + dividir por tamaño de palma
  │  63 coordenadas
  ▼
expand_features(): 35 medidas geométricas de la mano
  │  98 características
  ▼
Modelo local (RandomForest / MLP)
  │  etiqueta + probabilidades
  ▼
ProbabilitySmoother: promedio móvil de probabilidades
  ▼
StabilityFilter: umbral + duración + gracia
  │  letra confirmada (Commit)
  ▼
LetterTyper: evita repetir la misma letra sin soltar la mano
  ▼
NameGame / PracticeGame / TTS / transcripción
```

## Módulos

| Módulo | Responsabilidad |
| --- | --- |
| `config.py` | Rutas y constantes únicas (features, CSV, modelos, demo) |
| `letters.py` | Abecedario A–Z; nombres, pistas, validación y HUD ASCII |
| `features.py` | Expansión de 63 coordenadas a 98 características geométricas |
| `vision.py` | Cámara, MediaPipe, normalización, dibujo y HUD |
| `core.py` | Compatibilidad con imports antiguos `vozenmanos.core` |
| `dataset.py` | Validación, lectura, resumen, escritura incremental y migración |
| `training.py` | Pliegues agrupados, comparación de modelos y metadatos |
| `recognition.py` | Carga del modelo, predicción, suavizado y estabilidad |
| `spelling.py` | Reto de nombre, práctica con puntaje y escritura de letras |
| `speech.py` | pyttsx3 en un hilo separado, sin bloquear la UI |
| `collection.py` | Recolección guiada por letra/persona/sesión |
| `inference.py` | Deletreo y práctica en ventana OpenCV |
| `app.py` | Interfaz CustomTkinter con pestañas Escribir/Practicar/Progreso |
| `demo.py` | Migración de muestras antiguas y modelo de demo A/D/NEUTRO |
| `doctor.py` | Diagnóstico de entorno, dataset, modelo y cámara |
| `download.py` | Descarga atómica del modelo oficial |
| `cli.py` | Menú y comandos unificados |

Los scripts `01_...` a `06_...` son envoltorios finos: mantienen la experiencia
de la entrega original y evitan duplicar lógica.

## Abecedario y limitación estática

`letters.py` define el orden de la lámina:

```
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
```

Esta versión usa solo A–Z más `NEUTRO` (27 clases). Se retiraron la Ñ y las
letras dobles LL y RR para reducir el vocabulario y simplificar la recolección y
la demo. Al escribir un nombre, la Ñ se convierte en N (`MUÑOZ → MUNOZ`).

Cada letra tiene nombre oral, pista, consejo y dificultad. Las letras
`J, K, X, Z` se marcan como dinámicas porque en la lámina incluyen movimiento o
giro. El proyecto reconoce **poses estáticas**: puede aprender la pose final,
pero no modela la trayectoria. Por eso:

- la interfaz muestra un aviso y un borde ámbar;
- los metadatos registran `letras_dinamicas`;
- la documentación no presenta el resultado como traducción completa de LSM.

`parse_letters()` acepta `ABCD`, `A,B,C` o `A,NEUTRO`; las etiquetas retiradas
(Ñ, LL, RR) se rechazan con un mensaje explícito. `normalize_label()` unifica
mayúsculas y espacios.

## Dataset

`data/abecedario.csv` tiene 66 columnas:

- `etiqueta`, `persona`, `sesion`.
- `p0_x`, `p0_y`, `p0_z` … `p20_z`: 63 coordenadas normalizadas.

`SampleWriter` valida que la etiqueta sea una letra o `NEUTRO`, que persona y
sesión no contengan comas/saltos y que el vector tenga 63 valores finitos.
`load_dataset()` comprueba encabezado, valores vacíos y números finitos.
`letter_progress()` cuenta muestras por letra e incluye las letras con cero.

El dataset antiguo `data/muestras.csv` se conserva. `migrate_dataset()` copia
filas a un destino nuevo aplicando un mapa de etiquetas, conserva las letras
válidas y descarta (informando) las etiquetas desconocidas. El destino no se
sobrescribe sin `force=True`.

La demo usa un destino separado:

```
data/demo/abecedario_demo.csv
models/clasificador_demo.joblib
```

## Características geométricas

`features.py` calcula, a partir de las 63 coordenadas:

- Por cada dedo (pulgar, índice, medio, anular, meñique):
  - extensión relativa punta/muñeca;
  - ángulo MCP y PIP;
  - distancia punta–centro de palma;
  - altura de la punta respecto a la muñeca.
- Diez distancias entre las cinco puntas de los dedos.

Total: 5 × 5 + 10 = **35** características adicionales. El vector del modelo
tiene **98** valores. Las medidas se calculan siempre desde el CSV, de modo que
el esquema de almacenamiento no cambia y no se duplican datos.

`GesturePredictor` detecta si el modelo espera 63 o 98 características. Si
espera 98 y recibe 63 coordenadas crudas, expande automáticamente. Esto mantiene
compatibilidad con modelos antiguos y con llamadas que pasan el vector ya
expandido.

## Evaluación

La unidad de agrupación es `persona__sesion`. `build_evaluation_folds()`:

1. Intenta dejar una sesión completa fuera (leave-one-group-out).
2. Acepta un pliegue si el entrenamiento conserva al menos dos clases; las
   clases ausentes se anotan en el pliegue para que la evaluación sea honesta.
3. Si no hay suficientes grupos, intenta un holdout agrupado.
4. Si no es posible, falla con un mensaje que indica recolectar más sesiones.

Se comparan dos familias:

- **RandomForest**: robusto en datasets pequeños, con `class_weight="balanced"`.
- **MLP**: pipeline con `StandardScaler` y dos capas ocultas.

El mejor modelo por exactitud media se reentrena con todo el dataset. El JSON
adyacente guarda pliegues, comparación, clases, letras entrenadas/faltantes,
confusiones frecuentes, huella SHA-256 del dataset, fecha y advertencias. Esa
separación permite auditar el resultado sin abrir el binario.

## Juego y confirmación de letras

`StabilityFilter` no es un modelo probabilístico: exige que la misma etiqueta
supere un umbral durante un tiempo mínimo y tolera pérdidas breves (gracia).
Los valores por defecto son `threshold=0.45`, `duration=0.40` y `grace=0.30`,
pensados para una demo fluida: la seña se confirma antes y con menos exigencia
que en v0.5.0. Siguen siendo parámetros operativos, no probabilidades calibradas.

`LetterTyper` convierte predicciones estables en `Commit`:

- no repite la misma letra mientras siga siendo la última confirmada;
- `NEUTRO` limpia el último commit;
- soltar la mano durante `grace` segundos también lo limpia;
- las etiquetas desconocidas no se escriben.

`NameGame` implementa el reto:

- con objetivo, solo avanza si la letra coincide con la siguiente;
- los errores aumentan el contador y reinician la racha;
- al completar, marca `complete` y permite celebrar;
- en modo libre, cualquier letra válida se añade al texto.

`PracticeGame` elige una letra objetivo, valida la seña, suma puntos
(`10 + 2 × (racha − 1)`) y cambia de letra tras un acierto.

## Estabilidad y voz

La voz se encola en un hilo propio. Si `pyttsx3` falla, la aplicación sigue
mostrando vídeo y texto. Se prefiere una voz en español si el sistema tiene una
instalada. Las transcripciones se guardan en `data/transcripciones/` solo cuando
el usuario lo pide o al completar un nombre en la interfaz.

## Interfaz de escritorio

`app.py` usa CustomTkinter y comparte la lógica de juego con OpenCV:

- **Escribir:** reto de nombre, modo libre, texto acumulado, progreso, voz,
  copiar, deshacer y limpiar.
- **Practicar:** letra objetivo, pista, consejo, puntaje, racha y celebración.
- **Progreso:** estado del modelo, cuadrícula de muestras por letra, avisos del
  dataset y lámina de referencia.

La cámara corre en el bucle de Tk con `after()`; el filtro de estabilidad y el
modelo se cargan al iniciar. Si falta el modelo, la cámara sigue visible y la
interfaz explica cómo entrenar.

## Puntos de extensión

- **Dos manos**: cambiar `num_hands` y ampliar el vector a 126 coordenadas (o
  diseñar una representación relacional).
- **Movimiento**: secuencias de landmarks + modelo temporal (LSTM/Transformer)
  para J, K, X y Z.
- **Rostro/cuerpo**: añadir landmarks faciales/pose y un esquema de fusión.
- **Calibración**: `CalibratedClassifierCV` o regresión de Platt con un conjunto
  de validación separado.
- **Voz a texto**: módulo independiente que genere texto y lo combine con el
  flujo de gestos.
- **Exportación**: transcripciones y reportes de métricas para evidencias.

## Decisiones deliberadas

- Modelos locales y ligeros para que el MVP funcione sin GPU ni nube.
- Datos derivados (coordenadas) en lugar de imágenes para reducir exposición.
- Separación por sesión, no por muestra, para evitar fuga de información.
- Esquema CSV estable; las características nuevas se calculan en memoria.
- Modelo de demo separado para no fingir que A/D/NEUTRO es el abecedario.
- Mensajes y límites explícitos: el proyecto no afirma traducir LSM completa.
