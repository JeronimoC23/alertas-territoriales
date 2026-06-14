# alertas-territoriales

Detector de **alertas territoriales/ambientales** en el Boletín Oficial de la
República Argentina, a partir de las publicaciones procesadas por
[entrelín[IA]s](https://entrelinias.vercel.app/).

Proyecto de práctica pre-profesional — Ciencia de Datos.
Estudiante: **Jerónimo Clinaz** · Empresa: **Cooperativa de Trabajo Lawal** ·
Profesora: **Silvina Scime**.

> Estado: **pipeline implementado y funcionando**. La ingesta, el etiquetado por
> reglas, el feature engineering, el entrenamiento y la evaluación están completos
> en `src/` y corren end-to-end contra Postgres. Pendiente: notebooks de
> presentación e informe técnico final.

## Objetivo

Desarrollar y evaluar un **modelo de clasificación de texto** que, a partir del
**título, extracto, tags y texto original** de una publicación del Boletín Oficial,
identifique si debe generar una **alerta territorial/ambiental** para comunidades
patagónicas. El modelo funciona como **primer filtro** para priorizar la revisión
humana y futuras alertas por Telegram/WhatsApp.

- **Tipo de problema:** clasificación binaria (`es_alerta_territorial`) + análisis
  exploratorio.
- **Métrica principal:** F1-score de la clase "alerta".
- **Meta:** **F1 ≥ 0.70** y **recall ≥ 0.80**, superando un **baseline por reglas**.
- **Métricas adicionales:** accuracy, matriz de confusión, precisión por clase.

Ver objetivo SMART completo en [`docs/objetivo_smart.md`](docs/objetivo_smart.md).

## Datos

El dataset se construye **reusando las publicaciones ya procesadas por entrelín[IA]s**
(proyecto `boletin_oficial`): los archivos JSON de `data/articulos/` y `data/noticias/`.
Se normalizan a un esquema propio (ver [`db/schema.sql`](db/schema.sql)) y se etiquetan.

Campos de entrada del modelo: `titulo`, `extracto`, `resumen`, `tags`, `texto_original`.
Etiqueta objetivo: `es_alerta_territorial` (booleano), con `temas_alerta`
(ambiente, territorio, recursos naturales, energía, minería, agro, presupuesto).

## Stack

- **Lenguaje:** Python 3.11+
- **Base de datos:** PostgreSQL (Supabase)
- **Librerías:** pandas, scikit-learn, SQLAlchemy, psycopg2, matplotlib, Jupyter

## Estructura del repo

```
docs/        objetivo SMART y documentación de referencia
db/          schema.sql (DDL Postgres) + guía de Supabase
data/        raw → interim → processed (datos versionados/exportados)
src/         pipeline: ingest, labeling, features, train, evaluate
notebooks/   01_eda · 02_features · 03_modelado_evaluacion
reports/     informe técnico + figuras
```

## Puesta en marcha

El pipeline (ingesta → etiquetado → features → entrenamiento → evaluación) está
**implementado** en `src/`. Funciona contra cualquier Postgres (Supabase o local).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # completar DATABASE_URL y BOLETIN_OFICIAL_DATA_DIR

# Aplicar el esquema (tablas publicaciones/etiquetas + vista dataset_modelo)
psql "$DATABASE_URL" -f db/schema.sql

# Pipeline completo
python -m src.ingest          # JSON (data/raw/) → tabla publicaciones
python -m src.labeling        # reglas → tabla etiquetas (target es_alerta_territorial)
python -m src.train           # CV de modelos, selección y guardado en models/
python -m src.evaluate        # métricas, comparación vs baseline y figuras
```

> Los JSON de origen están copiados en `data/raw/` (88 archivos). Con una base
> Postgres local basta `DATABASE_URL=postgresql+psycopg2://<usuario>@/alertas_territoriales`
> (peer auth por socket, sin password). Resultados actuales: ver más abajo.

### Resultados (validación cruzada 5-fold, clase *alerta*)

| Sistema | F1 | Recall | Precisión | Accuracy |
|---------|---:|-------:|----------:|---------:|
| **logreg (umbral 0.45)** | **0.845** | **0.833** | 0.857 | 0.864 |
| naive_bayes | 0.831 | 0.750 | 0.931 | 0.864 |
| logreg (umbral 0.5) | 0.800 | 0.722 | 0.897 | 0.840 |
| linear_svc | 0.788 | 0.722 | 0.867 | 0.827 |
| baseline por reglas | 0.780 | 0.639 | 1.000 | 0.840 |
| random_forest | 0.528 | 0.389 | 0.824 | 0.691 |

Modelo seleccionado **logreg con umbral 0.45**: cumple las metas **F1 ≥ 0.70** y
**recall ≥ 0.80**, superando al baseline por reglas. Dataset: 81 publicaciones
(36 alerta / 45 no-alerta).

## Cronograma (MVP — 4 semanas)

| Etapa | Descripción | Fechas |
|------:|-------------|--------|
| 1 | Obtención y limpieza de datos | 11–14/05 |
| 2 | Análisis exploratorio (EDA) | 15–18/05 |
| 3 | Feature engineering | 19–21/05 |
| 4 | Entrenamiento de modelos | 22–25/05 |
| 5 | Evaluación y selección | 26–27/05 |
| 6 | Documentación y visualizaciones | 28–29/05 |
| 7 | Presentación final | 30/05 |

Fecha límite de entrega: **05/06/2026**.

## Entregables

- [ ] Jupyter Notebook con código comentado
- [ ] Dataset limpio y procesado
- [ ] Informe técnico con metodología y resultados ([`reports/informe_tecnico.md`](reports/informe_tecnico.md))
- [ ] Visualizaciones claras y profesionales
- [ ] Presentación de resultados (slides)

> Idea final: publicar el repo con los modelos entrenados.
