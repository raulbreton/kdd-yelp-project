# M2 + M3: modelado, validación y resultados (handoff para el informe de Stage 2)

Resumen de lo que hacen `src/m2_benchmark.py` y `src/m3_tuning.py`, con los números y las figuras que el informe puede citar.
Todas las cifras salen de `reports/tables/` y se regeneran con:

```bash
python -m src.cleaning        # split 80/20 (Fase 1)
python -m src.m2_benchmark    # ~2 min
python -m src.m3_tuning       # ~5 min
```

## 1. Diseño de la evaluación

- **Datos:** 8.000 negocios de train y 2.000 de test, del split estratificado 80/20 de la Fase 1 (`RANDOM_STATE = 42`).
  El test **solo se usa una vez**, al final del M3.
- **Preprocesamiento:** el pipeline de la Fase 2 (`build_preprocessor`) va dentro de cada modelo. La imputación, el one-hot,
  el Top-15 de categorías y el escalado se ajustan solo con los datos de entrenamiento de cada fold, así que no hay fuga.
- **Validación cruzada:** 5 folds, **estratificada y agrupada por cadena** (`StratifiedGroupKFold` por `name_clean`).
  En el train hay cadenas repetidas (47 McDonald's, 32 Starbucks, 27 Subway…). Agrupar evita que una misma cadena esté a
  la vez en entrenamiento y validación.
- **Métricas:** accuracy, precision, recall, F1 y ROC-AUC (media ± desviación en los 5 folds). Las clases están
  equilibradas (50,6 % / 49,4 %), así que accuracy es interpretable; ROC-AUC se usa para elegir hiperparámetros.
- **Dos conjuntos de variables** (definidos en `src/config.py`):
  - **Set A, "Nuevo Negocio"**: servicios, precio, categorías, horarios y ubicación. Sin `review_count` ni `is_open`.
  - **Set B, "Modelo Completo"**: Set A + `log(1 + review_count)` + `is_open`.

## 2. M2: benchmark y familias de algoritmos (`m2_cv_results.csv`, `m2_cv_comparison.png`)

| Modelo | Set A acc | Set A AUC | Set B acc | Set B AUC |
|---|---|---|---|---|
| Dummy (most_frequent), benchmark | 0,506 | 0,500 | 0,506 | 0,500 |
| Dummy (stratified) | 0,509 | 0,509 | 0,509 | 0,509 |
| Regresión logística | 0,638 | 0,690 | 0,640 | 0,696 |
| Árbol de decisión (prof. 8) | 0,624 | 0,666 | 0,628 | 0,670 |
| Random Forest (300 árboles) | 0,644 | 0,708 | 0,662 | 0,725 |
| **HistGradientBoosting** | **0,655** | **0,713** | **0,663** | **0,726** |
| KNN (k = 25) | 0,606 | 0,656 | 0,616 | 0,672 |
| SVM (RBF) | 0,645 | 0,699 | 0,659 | 0,717 |

Desviaciones típicas entre folds de 0,006–0,018 (ver CSV). Se cubren las familias del calendario: lineal (LR), árboles y
bagging (DT, RF), boosting (HGB) y basados en distancia o kernel (KNN, SVM).

- **Todos los modelos superan al benchmark** con claridad: unos 15 puntos de accuracy y 0,21 de AUC el mejor.
- Los modelos de árboles (RF, HGB) son los mejores. Los basados en distancia (KNN) son los peores: con 59–61 variables, la
  mayoría binarias, la distancia euclídea discrimina poco.
- **Efecto de agrupar por cadena** (`m2_grouping_effect.csv`): sin agrupar, la accuracy sube ~0,4–0,5 puntos. Es poco,
  pero confirma que las cadenas repetidas inflan ligeramente las métricas si no se controlan.

## 3. M3: búsqueda de hiperparámetros (`m3_tuning_results.csv`, `m3_iterations.csv`)

`RandomizedSearchCV` (20 combinaciones, la misma CV agrupada, optimizando ROC-AUC) para LR, RF y HGB en los dos sets.
Como los folds son los mismos que en el M2, la mejora frente a los parámetros por defecto se contrasta con una **prueba t
pareada** por fold.

**Tabla de evolución iterativa (CV, media ± desviación):**

| Set | Iteración | Modelo | Accuracy | ROC-AUC |
|---|---|---|---|---|
| A | 0. Benchmark | Dummy | 0,506 | 0,500 |
| A | 1. Mejor por defecto (M2) | HGB | 0,655 ± 0,006 | 0,713 ± 0,011 |
| A | 2. Mejor ajustado (M3) | HGB | 0,660 ± 0,006 | 0,720 ± 0,012 |
| B | 0. Benchmark | Dummy | 0,506 | 0,500 |
| B | 1. Mejor por defecto (M2) | HGB | 0,663 ± 0,008 | 0,726 ± 0,009 |
| B | 2. Mejor ajustado (M3) | HGB | 0,666 ± 0,007 | 0,734 ± 0,008 |

- Mejores hiperparámetros de HGB (en ambos sets): `learning_rate = 0.1`, `max_leaf_nodes = 15`, `min_samples_leaf = 50`,
  `l2_regularization = 0.1`, `max_iter = 100`. Es decir, árboles más pequeños y regularizados que los de por defecto.
- El ajuste mejora el AUC de HGB de forma **pequeña pero consistente** (+0,007 en A, p = 0,008; +0,008 en B, p = 0,002).
  En RF la mejora solo es significativa en el Set A (p = 0,04), y en LR es nula. Todos los modelos superan al benchmark con
  p < 0,001.
- Caveat estadístico: la prueba t con 5 folds es orientativa, porque los folds comparten datos de entrenamiento y no son
  independientes.

## 4. Evaluación final en el test reservado (`m3_test_results.csv`, `m3_test_evaluation.png`)

Mejor modelo de cada set (HGB ajustado), reentrenado con los 8.000 negocios y evaluado **una sola vez** en los 2.000 del test:

| Set | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| A (Nuevo Negocio) | 0,656 | 0,660 | 0,657 | 0,659 | 0,710 |
| B (Modelo Completo) | 0,660 | 0,663 | 0,666 | 0,664 | 0,719 |

- Los resultados del test son coherentes con los de la CV: la accuracy difiere menos de 1 punto y el AUC queda entre 1 y
  1,5 puntos por debajo (el máximo de la CV es algo optimista porque esos mismos folds sirvieron para elegir los
  hiperparámetros). **No hay señal de sobreajuste** en la selección de modelos.
- **Respuesta a la pregunta de negocio:** con solo la oferta de servicios, la categoría, el horario y la ubicación (Set A)
  se predice la excelencia con un ~66 % de acierto, frente al 51 % del benchmark. Añadir `review_count` e `is_open` (Set B)
  sube el AUC solo **0,009, con un IC 95 % de [−0,002, 0,020]** (bootstrap pareado sobre el test). **La diferencia no es
  significativa**: la información de un negocio nuevo predice casi igual de bien que el modelo completo.
- **Cadenas vistas frente a no vistas:** el split de la Fase 1 no está agrupado, así que 268 negocios del test pertenecen
  a cadenas que también están en el train. En ellos el acierto es mayor (0,72 en A y 0,76 en B) que en los 1.732 negocios
  de cadenas nuevas (0,645 en A y 0,644 en B). **La estimación honesta para un negocio realmente nuevo es ~0,645.**

## 5. Importancia de variables (`m3_permutation_importance_set_*.csv`, `m3_permutation_importance.png`)

Importancia por permutación en el test: cuánto cae el ROC-AUC al desordenar cada variable (10 repeticiones).

| # | Set A | Caída de AUC | Set B | Caída de AUC |
|---|---|---|---|---|
| 1 | `hours_days_count` (días con horario) | 0,065 | `hours_days_count` | 0,059 |
| 2 | `has_hours` (tiene horario publicado) | 0,033 | `has_hours` | 0,032 |
| 3 | `price_range_missing` (sin rango de precio) | 0,031 | `log_review_count` | 0,025 |
| 4 | `cat_food` | 0,014 | `price_range_missing` | 0,025 |
| 5 | `parking_any_yes` | 0,014 | `delivery_true` | 0,015 |

**Interpretación (importante para el informe):** las variables más importantes no son servicios concretos, sino
**cuánta información tiene publicada el negocio** (si tiene horario, cuántos días, si declara un rango de precio).
El modelo aprende en gran parte la *completitud del perfil*, que probablemente actúa como proxy de lo activo o cuidado
que está el negocio en Yelp. Es una **asociación, no causalidad**: rellenar el horario no hace que un negocio tenga
mejores valoraciones.

## 6. Limitaciones y posibles mejoras (para el análisis crítico)

- **Techo de rendimiento modesto (~66 %):** con las variables actuales, los modelos más complejos apenas superan a la
  regresión logística (2–3 puntos de accuracy). El límite lo ponen los datos, no el algoritmo.
- **Variables de la Fase 2 todavía MVP:** faltan horas semanales totales, apertura en fin de semana, Ambience, GoodForMeal
  y ciudad. Son la mejora con más margen para una siguiente iteración.
- **Split de test no agrupado** (sección 4): para el informe final convendría rehacer el split con `GroupShuffleSplit`.
- **Pruebas estadísticas sobre 5 folds:** orientativas (folds no independientes).
- **Muestra no aleatoria** (ya mencionado en el Stage 1): los resultados describen esta muestra de 10.000 negocios.

## Figuras para el informe

- `reports/figures/m2_cv_comparison.png`: accuracy y AUC en CV de los 8 modelos, Set A frente a Set B.
- `reports/figures/m3_test_evaluation.png`: matrices de confusión y curvas ROC en el test.
- `reports/figures/m3_permutation_importance.png`: top 15 variables por importancia, en los dos sets.
