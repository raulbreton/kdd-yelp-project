# Fase 1 MVP: Base del Repositorio, Contrato MVP y Split Estratificado 80/20

---

## Qué hace cada fichero

* **`src/config.py`**: Define el contrato común del proyecto para evitar discrepancias entre nosotros o fuga de datos. Establece las rutas (`pathlib.Path`), la semilla de reproducibilidad (`RANDOM_STATE = 42`), el tamaño de prueba (`TEST_SIZE = 0.20`), el número de pliegues de validación (`N_SPLITS = 5`), el umbral `stars >= 4.0` para la variable objetivo `excelencia`, `business_id` como identificador de trazabilidad y `name_clean` como grupo (`GroupKFold`). También separa explícitamente **Set A («Nuevo Negocio»)** (sin `review_count` ni `is_open`) frente a **Set B («Modelo Completo»)** (con `review_count` e `is_open`), y excluye columnas problemáticas o de fuga (`stars`, `name`, `name_clean`, `address`, `business_id`, `excelencia`) de los predictores.
* **`src/cleaning.py`**: Ejecuta la limpieza base y la partición estratificada **antes** de cualquier imputación, codificación o escalado. Lee `data/raw/yelp_business_chunk.csv` (con `postal_code` como texto), recorta espacios en `name` (`name_clean`) y `city` (`city_clean`), construye el target binario `excelencia` (`1` si `stars >= 4.0`, `0` en caso contrario), fija `business_id` como índice, separa `stars` y `excelencia` de `X`, divide el dataset en `80 %` *train* y `20 %` *test* estratificado por `y`, y guarda los ficheros resultantes.
* **`data/raw/yelp_business_chunk.csv`**: Dataset original de 10.000 negocios de Yelp. Se mantiene **intacto** (nunca se sobrescribe).
* **`requirements.txt` y `.gitignore`**: Fijan las dependencias mínimas del MVP (`pandas`, `numpy`, `scikit-learn`, `matplotlib`) y excluyen de Git el entorno virtual (`.venv/`), cachés (`__pycache__/`), checkpoints de Jupyter y los CSV generados en `data/processed/`.
* **`.vscode/settings.json`**, **`notebooks/`**, **`reports/figures/`** y **`reports/stage2/`**: Preparan la estructura de trabajo en VS Code, las carpetas de experimentación y las carpetas donde iremos guardando gráficos y el borrador/PDF de Stage 2.

---

## Dónde están los resultados

* **Particiones estratificadas 80/20** en `data/processed/` (generadas al ejecutar `python -m src.cleaning`):
  * `data/processed/X_train.csv` (8.000 filas, indexadas por `business_id`)
  * `data/processed/y_train.csv` (8.000 etiquetas; ~50,58 % con `excelencia = 1`)
  * `data/processed/X_test.csv` (2.000 filas, indexadas por `business_id`)
  * `data/processed/y_test.csv` (2.000 etiquetas; ~50,60 % con `excelencia = 1`)
* **Contrato y lógica base** en `src/config.py` y `src/cleaning.py` (versionados en Git).

---

## Cómo reproducirlo en local

```bash
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m src.cleaning
```[cite: 1, 2, 4, 5, 6]

---

# M2 + M3: Modelado, validación cruzada agrupada y evaluación

* **`src/models.py`**: catálogo de modelos (2 benchmarks `DummyClassifier` + regresión logística, árbol, Random Forest, HistGradientBoosting, KNN y SVM), cada uno dentro de un `Pipeline` con el preprocesamiento de la Fase 2. La CV es `StratifiedGroupKFold` por `name_clean`, para que una cadena no esté a la vez en entrenamiento y validación.
* **`src/m2_benchmark.py`**: compara todos los modelos en Set A y Set B con CV de 5 folds y mide el efecto de agrupar por cadena.
* **`src/m3_tuning.py`**: búsqueda de hiperparámetros (`RandomizedSearchCV`) de LR, RF y HGB; tabla de evolución iterativa; evaluación única en el test; Set A frente a Set B con IC 95 % (bootstrap); importancia por permutación.
* **Resultados**: tablas en `reports/tables/`, figuras `m2_*.png` y `m3_*.png` en `reports/figures/`, y el resumen para el informe en `reports/stage2/m2_m3_resultados.md`.

```bash
python -m src.cleaning
python -m src.m2_benchmark   # ~2 min
python -m src.m3_tuning      # ~5 min
```
