# Guía de la demo

Esta guía permite mostrar el juego en pocos minutos. El repositorio ya incluye
un modelo entrenado con **A–Z + NEUTRO**, así que no hace falta reentrenar para
la presentación. La demo antigua (migrar `PUNO_CERRADO → A` e `INDICE_ARRIBA → D`)
sigue disponible como respaldo si no hay dataset local.

## 1. Preparar el entorno

```powershell
.\.venv\Scripts\python.exe -m vozenmanos doctor
```

Comprueba que la cámara y `models/hand_landmarker.task` estén disponibles.

## 2. Preparar la demo

```powershell
.\.venv\Scripts\python.exe -m vozenmanos demo --solo-preparar
```

El comando:

1. Migra `data/muestras.csv` a `data/demo/abecedario_demo.csv`.
2. Entrena `models/clasificador_demo.joblib` con A, D y NEUTRO.
3. Guarda las métricas en `models/clasificador_demo.json`.

Si ya existe un dataset con letras en `data/abecedario.csv`, la demo lo usa en
lugar del archivo antiguo.

## 3. Abrir el juego

```powershell
.\.venv\Scripts\python.exe -m vozenmanos demo
```

o, si la demo ya está preparada:

```powershell
.\.venv\Scripts\python.exe 06_jugar.py
```

`06_jugar.py` usa el modelo principal si contiene letras; si no, usa la demo.
La selección automática también aplica a `python -m vozenmanos interfaz`,
`escribir` y `practicar` cuando no se pasa `--modelo`.

## 4. Guion sugerido para la presentación

1. **Presenta el objetivo:** deletrear un nombre con señas estáticas de una
   mano, no traducir LSM completa.
2. **Muestra la pestaña Progreso:** explica el abecedario, las letras con
   movimiento y el estado del dataset.
3. **Ve a Escribir:** escribe `ANA` y pulsa **Comenzar reto**.
4. **Haz la A:** mantén la seña hasta que la barra se complete. La app avanza a
   la N.
5. **Haz la N:** la app avanza a la A.
6. **Repite la A:** suelta la mano o pasa por `NEUTRO` antes de repetirla.
7. **Celebra:** al completar `ANA`, aparece el confeti y se guarda una
   transcripción.
8. **Prueba Practicar:** pulsa **Siguiente letra**, haz la seña y muestra el
   puntaje y la racha.
9. **Explica límites:** el modelo incluido reconoce A–Z + NEUTRO, pero sigue
   siendo una demo con tres personas; las letras dinámicas no están modeladas y
   los scores no están calibrados.

## 5. Frases útiles

- "El modelo incluido reconoce las 26 letras y NEUTRO; no hay que recolectar
  nada para la demo de hoy."
- "El modelo real se entrena con `03_entrenar.py` y separa sesiones completas
  para no inflar la evaluación."
- "Las letras J, K, X y Z necesitan un modelo temporal; aquí solo
  aprenderíamos su pose final."
- "El score es un umbral operativo, no una probabilidad calibrada."

## 6. Problemas frecuentes

| Síntoma | Solución |
| --- | --- |
| No hay cámara | Prueba `--camara 1`; cierra otras apps |
| No aparece el modelo | Ejecuta `python -m vozenmanos demo --solo-preparar` |
| La letra no avanza | Mantén la seña; revisa el umbral y la barra de retención |
| La misma letra no se repite | Suelta la mano o pasa por `NEUTRO` |
| El nombre tiene letras no entrenadas | La app avisa; usa `ANA` o recolecta esas letras |

## 7. Después de la demo

Para construir el abecedario real:

```powershell
python 02_recolectar.py --alfabeto --persona p01 --sesion s01
python 03_entrenar.py
python 06_jugar.py
```

Consulta [ABECEDARIO.md](ABECEDARIO.md) para las pistas y la recolección guiada.
