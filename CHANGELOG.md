# Historial de cambios

## [0.6.0] — 2026-12-09

### Añadido

- Modelo `A–Z + NEUTRO` listo para usar en `models/clasificador.joblib`
  (comprimido, ~5.5 MB) y modelo oficial de manos, para que otra persona pueda
  clonar el repositorio y jugar sin reentrenar.
- `iniciar.ps1`: crea el entorno virtual, instala dependencias, descarga el
  modelo de MediaPipe si falta, ejecuta el diagnóstico y abre el juego.
- Guía de instalación rápida desde GitHub y tabla de solución de problemas
  actualizada para equipos nuevos.

### Cambiado

- Abecedario simplificado a **A–Z + NEUTRO** (27 clases). Se retiraron la Ñ y
  las letras dobles LL y RR del vocabulario, de la interfaz y de la
  documentación.
- La Ñ se escribe como N al capturar un nombre (`MUÑOZ → MUNOZ`). Las filas
  antiguas con Ñ/LL/RR se excluyen al entrenar y quedan en un respaldo local.
- Umbrales por defecto más cómodos para la demo: confianza `0.45`, retención
  `0.40 s` y gracia `0.30 s`.
- El clasificador se guarda con compresión (`compress=3`) para reducir el
  binario de ~66 MB a ~5.5 MB y poder versionarlo sin Git LFS.
- `.gitignore` permite versionar el clasificador y el modelo de manos, pero
  mantiene fuera los datos personales, transcripciones y modelos de demo.
- La detección de MediaPipe y la clasificación pasan a un hilo de trabajo: el
  hilo de Tk solo recoge el último resultado y dibuja. Se publica un único
  resultado (el más reciente) para no acumular frames atrasados, sin reutilizar
  landmarks de otros frames.
- El HUD cachea la tira del abecedario como capa, las rampas del degradado y el
  recorte de textos. El render con guía bajó de ~13 ms a ~6 ms por fotograma.
- La interfaz se adapta al tamaño de ventana disponible: ancho lateral limitado,
  cuadrícula de letras dinámica, textos con ajuste real y barras de desplazamiento
  más visibles.
- El video se muestra centrado y sin deformar en un escenario 16:9, con el HUD
  dibujado dentro del frame para mantener la lectura en ventanas pequeñas.
- La cámara usa un hilo productor con MJPG a 960×540/30 fps y detección a 640 px.
  La clasificación en vivo se limita a ~16 Hz con inferencia de un solo hilo,
  manteniendo video y landmarks fluidos.

### Corregido

- El FPS de la interfaz pasó de ~11–12 a ~29–30 sostenidos, incluso en el tamaño
  mínimo de ventana.
- Se eliminaron las caídas puntuales de ~10 FPS: MediaPipe ya no bloquea el bucle
  de Tkinter cuando busca una mano ni cuando se redibuja el HUD completo.
- Se evitó el recorte de etiquetas, botones y pestañas al usar la ventana mínima
  y al redimensionar en vivo.
- Los atajos de teclado, F11 y la pausa de cámara con doble clic respetan el foco
  de las entradas de texto.
- El diagnóstico ya no marca como error las etiquetas retiradas que aún existan
  en un dataset antiguo: las informa como excluidas del entrenamiento.

## [0.5.0] — 2026-11-21

### Añadido

- Juego de deletreo del abecedario LSM: reto de nombre, modo libre, progreso,
  celebración con confeti, voz local y transcripciones.
- Modo de práctica con letra objetivo, pista, consejo, puntaje, racha, aciertos
  y errores.
- Interfaz de escritorio con pestañas **Escribir**, **Practicar** y **Progreso**.
- Abecedario A–Z, Ñ, LL y RR en `vozenmanos/letters.py`, con nombres orales,
  pistas, dificultad y clasificación estática/dinámica.
- 35 características geométricas (extensión de dedos, ángulos MCP/PIP,
  distancias punta–palma y entre puntas); el modelo usa 98 características.
- Recolección guiada con `--alfabeto`, `--letras`, `--faltantes`, cuenta atrás y
  auto-guardado. `NEUTRO` también puede incluirse en `--letras` para capturarlo
  con objetivo automático y mantener el dataset equilibrado.
- Migración no destructiva de `data/muestras.csv` al nuevo esquema.
- Comando `demo` y modelo separado `clasificador_demo.joblib` para probar el
  juego con A, D y NEUTRO.
- Comandos `escribir`, `practicar`, `alfabeto`, `migrar` y `demo` en la CLI.
- Acceso directo `06_jugar.py`, con selección automática del modelo de demo si
  el modelo principal aún no contiene letras.
- Documentación del abecedario, la demo, la arquitectura y el plan actualizados.
- Pruebas de letras, características expandidas, juegos, migración y predictor
  con 98 características.

### Cambiado

- El dataset principal pasa a `data/abecedario.csv`; `data/muestras.csv` se
  conserva para migración.
- El entrenamiento filtra etiquetas que no sean letras o `NEUTRO` y reporta
  letras faltantes, letras dinámicas y confusiones frecuentes.
- El mejor modelo se elige por exactitud agregada en lugar de la media de
  pliegues, para que un pliegue pequeño no decida el ganador.
- El filtro de estabilidad usa valores más responsivos: umbral 0.60, duración
  0.55 s y gracia 0.30 s.
- La interfaz y la ventana OpenCV comparten la lógica de `NameGame`,
  `PracticeGame` y `LetterTyper`.
- La voz prefiere una voz en español si el sistema tiene una instalada.
- La recolección de una sola letra y la guiada comparten el mismo módulo.
- El HUD de OpenCV muestra la tira del abecedario y la letra confirmada.
- `.gitignore` cubre datasets anidados, demo, transcripciones y referencia.

### Corregido

- El HUD de texto del modo OpenCV no se dibujaba en la ventana.
- El filtro de estabilidad podía repetir la misma letra sin soltar la mano;
  ahora `LetterTyper` exige `NEUTRO` o una pausa de detección.
- La interfaz no explicaba cuando el modelo cargado no contenía letras del
  abecedario.
- Los modelos antiguos de 63 características siguen cargando; el predictor
  expande automáticamente cuando el modelo espera 98.
- Se mantiene una copia del modelo anterior como `clasificador_v0.3.*`.
- El HUD acepta colores hexadecimales de la interfaz y los convierte a BGR;
  se evita el error de OpenCV `Scalar value for argument 'color' is longer
  than 4` al mostrar mensajes de acierto o error.

## [0.4.0] — 2026-11-12

### Añadido

- Paquete `vozenmanos` con módulos de configuración, visión, dataset,
  entrenamiento, reconocimiento, voz, diagnóstico y CLI.
- Menú interactivo y comandos `doctor`, `detectar`, `recolectar`, `entrenar`,
  `reconocer`, `interfaz`, `descargar` y `estado`.
- Validación de dataset con avisos de calidad (personas, sesiones, clases).
- Evaluación leave-one-group-out por `persona__sesion`, comparación de modelos,
  exactitud media/agregada y metadatos auditables con huella del dataset.
- Diagnóstico de dependencias, OpenCV duplicado, cámara, modelo y metadatos.
- Pruebas unitarias de features, filtro de estabilidad, dataset, pliegues y
  cargador de modelo.
- Documentación de arquitectura, datos, modelos y plan actualizado.
- Interfaz: copiar texto, atajos de teclado, avisos de estado y mejor resumen
  del modelo.

### Cambiado

- Los scripts `01_...` a `05_...` ahora son envoltorios de módulos reutilizables.
- La recolección valida etiquetas/persona/sesión y comprueba el encabezado del
  CSV existente.
- La salida de consola usa un panel translúcido legible y muestra FPS.
- El entrenamiento final se reentrena con todo el dataset tras comparar modelos.
- `requirements.txt` usa `opencv-contrib-python` (dependencia real de MediaPipe)
  e incluye `customtkinter` y `pillow`.

### Corregido

- Dependencias de interfaz ausentes en `requirements.txt`.
- Lógica de estabilidad duplicada entre `04_reconocer.py` y `05_interfaz.py`.
- Falta de salida amigable cuando no hay dataset, modelo o cámara.
- Descarga del modelo sin escritura atómica ni validación de tamaño.
- Arranque de la interfaz con CustomTkinter 6.x: el bucle de cámara podía quedar
  atrapado en la fase de inicialización de `mainloop`; ahora la ventana arranca
  de forma estable y permite reintentar si falla la cámara o el modelo.
- Se conservó una copia del modelo anterior como `clasificador_v0.3.*` al
  regenerar el modelo principal con la evaluación agrupada.

## [0.3.0] — versión base

- Detección con MediaPipe, recolección de landmarks, entrenamiento
  RandomForest/MLP, reconocimiento con TTS e interfaz CustomTkinter.
