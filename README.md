# Alerta temprana de clientes insatisfechos

ACA N.° 1 de Aprendizaje Automático, Especialización en Inteligencia Artificial, CUN. Docente: Hamilton Rivera Flor.

El proyecto compara tres modelos (regresión logística, LightGBM y red neuronal con embeddings) para predecir qué clientes de comercio electrónico calificarán su compra con 1 o 2 estrellas. La predicción se hace el día en que se envía la encuesta, con datos reales de Olist: 9 tablas y 1,55 millones de registros.

## Resultados en prueba (14.495 pedidos, julio y agosto de 2018)

| Modelo | PR-AUC | ROC-AUC | F1 | Insatisfechos alcanzados al contactar el 10 % |
|---|---|---|---|---|
| Regresión logística | 0,392 | 0,735 | 0,406 | 40,6 % |
| **LightGBM** | **0,441** | **0,753** | 0,446 | **42,6 %** |
| Red neuronal | 0,435 | 0,750 | **0,448** | **42,6 %** |

Un modelo al azar tendría PR-AUC de 0,110 y alcanzaría al 10 % de los insatisfechos.

## Ejecutar la app

Requiere Python 3.12 o 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Reproducir el entrenamiento

```bash
pip install -r requirements-notebook.txt
jupyter notebook notebooks/ACA1_modelado_comparativo.ipynb
```

El notebook descarga los datos del [repositorio público de Olist](https://github.com/olist/work-at-olist-data) (unos 120 MB) y vuelve a generar `modelos/`, `figuras/` y `datos/`. Tarda unos minutos en CPU. Si reentrena con otra versión de scikit-learn, actualice esa versión en `requirements.txt`.

## Estructura

| Ruta | Contenido |
|---|---|
| `notebooks/` | Notebook con integración, limpieza, entrenamiento y evaluación |
| `app.py`, `inferencia.py` | App de Streamlit y carga de modelos |
| `modelos/` | Modelos entrenados y metadatos |
| `datos/` | Pedidos de prueba con las predicciones |
| `figuras/` | Gráficos del notebook |
