# selective_forgetting
Repository of project of course EL7024: Selective Forgetting via Information Theoretic Measures

Código con métodos de estimación de información mútua que se pueden usar:

- KSG mixto: https://github.com/jannisteunissen/mutual_information

usar implementación sklearn.feature_selection.mutual_info_classif https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html

- MINE mixto: https://github.com/tdemin16/group-robust_machine_unlearning/blob/main/method/approaches/miu.py

Arquitectura a usar: MLP (se puede variar número de neuronas y capas).

Link de overleaf a informe: https://www.overleaf.com/project/6ab0585e66eec1d9c494ee01

## Instalación

```bash
pip install -r requirements.txt
pip install --no-deps torch-mist==0.2.17
```

## Orden de ejecución

La activación que se analiza se elige con `ACTIVATION_FUNC` (`"relu"` o `"gelu"`) en
`mutual_information.py`. `prune.py`, `fairness_prune.py`, `evaluate_prune.py` y
`score_final.py` la importan de ahí, así que los pasos 3 a 7 se repiten para cada activación.

| Paso | Script | Qué hace | Salidas |
|---|---|---|---|
| 1 | `main.py` | Entrena el MLP (64, 32, 16) con ReLU y GELU, 5 semillas cada una. | `lightning_logs/activation_<act>/version_<semilla>/` |
| 2 | `results.py` | Calcula métricas de prueba usando las 5 runs de entrenamiento (Tabla I del informe), curvas de entrenamiento y matrices de confusión. | `report/figures/*_<act>.pdf` |
| 3 | `mutual_information.py` | Sobre el modelo `version_0`: MI por neurona (KSG) y por capa (MINE) en train y test, métricas del modelo y MI entre las variables del dataset (solo si no existe). Si ya están las dos activaciones, también el gráfico MINE con ambas. **Lento (MINE).** | `experiments/mi_*_<act>.csv`, `experiments/metrics_<act>.json`, `experiments/figures/` |
| 4 | `prune.py` | Poda el modelo con la grilla atributo × λ × p, usando la MI de train del paso 3. | `pruned_models/<act>/weights/*/` |
| 5 | `fairness_prune.py` | Evalúa en test el original y los 48 modelos podados: exactitud, exactitud balanceada, F1 macro y brechas por grupo. | `pruned_models/<act>/fairness_metrics.csv`, `pruned_models/<act>/graphs/heatmap_*.pdf`, matrices de confusión |
| 6 | `evaluate_prune.py` | MI por neurona y por capa (test) de cada modelo podado. Si se interrumpe, al volver a correrlo salta los modelos ya evaluados. | `pruned_models/<act>/weights/*/mi_*.csv` |
| 7 | `score_final.py` | SFPS y RMIV de cada modelo podado. Necesita los pasos 5 y 6. | `pruned_models/<act>/scores.csv`, `pruned_models/<act>/graphs/<atributo>/` |

Ejemplo para la activación ReLU:

```bash
python main.py               # 1 (entrena ambas activaciones)
python results.py            # 2 (ambas activaciones)
python mutual_information.py # 3  con ACTIVATION_FUNC = "relu"
python prune.py              # 4
python fairness_prune.py     # 5
python evaluate_prune.py     # 6
python score_final.py        # 7
```

Las figuras que usa el informe se copian desde `experiments/figures/` y
`pruned_models/<act>/graphs/` a `report/figures/` (las de los modelos podados con el
prefijo `poda_<act>_`).
