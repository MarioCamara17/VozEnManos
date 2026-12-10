# Plan de trabajo · diciembre 2026

## Estado actual (v0.6.0)

Completado:

- [x] Entorno reproducible con Python 3.11 y `requirements.txt`.
- [x] Detección de una mano con 21 landmarks y HUD de cámara.
- [x] Abecedario simplificado A–Z + NEUTRO (sin Ñ, LL ni RR) con nombres,
  pistas y clasificación estática/dinámica.
- [x] Dataset del abecedario con validación y avisos de cobertura.
- [x] Recolección guiada: abecedario completo, subconjunto o letras faltantes.
- [x] Migración no destructiva de `data/muestras.csv` y demo A/D/NEUTRO.
- [x] 98 características (63 coordenadas + 35 medidas geométricas).
- [x] Comparación RandomForest/MLP con pliegues agrupados por `persona__sesion`.
- [x] Modelo + metadatos auditables (`clasificador.json`).
- [x] Filtro de estabilidad, suavizado de probabilidades y voz opcional.
- [x] Juego de escritura de nombres con reto, modo libre y celebración.
- [x] Práctica con letra objetivo, puntaje, racha y errores.
- [x] Interfaz de escritorio con pestañas Escribir, Practicar y Progreso.
- [x] Modo OpenCV para escribir y practicar.
- [x] Menú/CLI unificada, `doctor`, `alfabeto`, `migrar`, `demo` y `06_jugar.py`.
- [x] Pruebas unitarias del núcleo, dataset, features, juegos y migración.
- [x] Documentación de arquitectura, abecedario, demo, datos, modelos y límites.
- [x] Modelo comprimido incluido en el repositorio (~5.5 MB) y arranque guiado
  con `iniciar.ps1` para otra computadora.
- [x] Umbrales de demo más cómodos: confianza 0.45, retención 0.40 s y gracia
  0.30 s.

## Próximos hitos

1. **Completar el dataset**
   - Reclutar al menos 3–5 personas adicionales.
   - Grabar 2+ sesiones por persona y letra.
   - Reservar una persona completa para prueba externa (no usarla en train).
   - Priorizar primero las letras estáticas y luego las dinámicas.

2. **Validación de señas**
   - Contrastar cada letra con la lámina y con una persona usuaria competente
     en LSM.
   - Documentar variantes regionales, contexto y movimiento.
   - Revisar especialmente J, K, X y Z.

3. **Evaluación externa**
   - Medir exactitud con la persona reservada.
   - Reportar matriz de confusión, latencia y fallos por iluminación/fondo.
   - Medir precisión por letra, no solo exactitud global.

4. **Modelo temporal**
   - Grabar secuencias para las letras con movimiento.
   - Probar un modelo temporal (LSTM/Transformer) o características de
     trayectoria.
   - Comparar contra la pose final estática.

5. **Calibración y umbral**
   - Ajustar el umbral con datos de validación, no con el conjunto de prueba.
   - Evaluar calibración de `predict_proba`.

6. **Demo y entrega**
   - Vídeo corto del flujo completo.
   - Guion de demo con gestos y explicación de límites.
   - Capturas del HUD, del reporte y de la matriz de confusión.
   - Guía de la demo: [DEMO.md](DEMO.md).

## Criterios de aceptación del MVP

- El comando `doctor` termina sin fallos en el equipo de demo.
- El detector mantiene una mano con FPS utilizables en la webcam objetivo.
- La demo A/D/NEUTRO permite completar un nombre corto sin recolectar todo el
  abecedario.
- El dataset completo tiene al menos 2 clases + `NEUTRO`, 2 sesiones por clase y
  30+ muestras por clase.
- El entrenamiento separa sesiones y muestra métricas reproducibles con semilla.
- La interfaz confirma una letra estable, la acumula en el nombre y la pronuncia.
- La documentación declara límites y no presenta el score como probabilidad
  calibrada.

## Evidencias académicas

- Capturas del seguimiento de manos y de la interfaz.
- Dataset documentado: letras, cantidad, origen, participantes y sesiones.
- Métodos de preprocesamiento (63 + 35 características) y clasificación.
- Matriz de confusión, métricas y protocolo de prueba.
- Prueba con personas nuevas y análisis de errores.
- Vídeo de demostración y lista de límites.

## Riesgos y mitigaciones

| Riesgo | Mitigación |
| --- | --- |
| Dataset de una sola persona | Añadir participantes y separar evaluación externa |
| Fuga entre frames parecidos | Agrupar por persona+sesión, nunca por fila |
| Letras dinámicas mal aprendidas | Marcarlas, documentarlas y añadir modelo temporal |
| Señas mal validadas | Revisión con fuente confiable y persona usuaria |
| Scores no calibrados | Tratar el umbral como operativo y calibrar con validación |
| Cambios de iluminación/fondo | Probar escenarios y documentar fallos |
| Hardware/cámara distinta | `doctor`, índice de cámara configurable y pruebas locales |
| Expectativa de traducir LSM completa | Mensajes explícitos en UI, README y demo |

## Registro de incidencias

Anotar fecha, versión de Python/paquetes, comando, error y ajuste aplicado.
Incluir si el fallo ocurrió en el equipo de demo o en otro entorno.
