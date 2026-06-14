# Objetivo SMART — Detector de alertas territoriales en el Boletín Oficial

> Transcripción de referencia del documento de declaración de objetivo.
> Proyecto en https://entrelinias.vercel.app/

- **Estudiante:** Jerónimo Clinaz
- **Empresa:** Cooperativa de Trabajo Lawal
- **Profesora:** Silvina Scime
- **Fecha:** 1/5/2026

## Declaración del objetivo

Desarrollar y evaluar un **modelo de clasificación de texto** que, a partir del
**título, extracto, tags y texto original** de publicaciones del Boletín Oficial
procesadas por entrelín[IA]s, identifique si una publicación debe generar una
**alerta territorial/ambiental** para comunidades patagónicas. El modelo será
evaluado con métricas de clasificación y servirá como **primer filtro para priorizar
revisión humana** y futuras alertas por Telegram o WhatsApp.

## S — Específico

Identificar automáticamente publicaciones relevantes para comunidades afectadas por
decisiones sobre **ambiente, territorio, recursos naturales, energía, minería, agro
o presupuesto**.

Tipo de análisis: **Clasificación + análisis exploratorio**.

## M — Medible

- **Métrica principal:** F1-score para la clase "alerta territorial/ambiental".
- **Valor objetivo:** **F1 ≥ 0.70** y **recall ≥ 0.80**.
- **Métricas adicionales:** accuracy, matriz de confusión, precisión por clase,
  comparación contra un **baseline por reglas**.

## A — Alcanzable

- **Dataset:** archivos JSON de `boletin_oficial/data/noticias` y
  `boletin_oficial/data/articulos`.
- **Tamaño:** en crecimiento, actualmente cerca de **100 registros**.
- **Fuente:** Boletín Oficial de la República Argentina, procesado por entrelín[IA]s.
- **Calidad:** buena; requiere limpieza.
- **Herramientas:** Python, SQL.
- **Librerías:** Pandas, Scikit-learn.
- **Conocimientos:** programación avanzada; estadística intermedia; ML intermedio.
- **Tiempo:** 3 horas/semana durante 4 semanas.

## R — Relevante

Resuelve una parte real del producto: **reducir el volumen de lectura manual** y
priorizar normas importantes para alertas ciudadanas.

Habilidades a desarrollar: data cleaning, feature engineering, model selection.

## T — Temporal

| Etapa | Descripción | Inicio | Fin | Horas |
|------:|-------------|--------|-----|------:|
| 1 | Obtención y limpieza de datos | 11/05/2026 | 14/05/2026 | 4 |
| 2 | Análisis exploratorio (EDA) | 15/05/2026 | 18/05/2026 | 4 |
| 3 | Feature engineering | 19/05/2026 | 21/05/2026 | 3 |
| 4 | Entrenamiento de modelos | 22/05/2026 | 25/05/2026 | 3 |
| 5 | Evaluación y selección del mejor modelo | 26/05/2026 | 27/05/2026 | 3 |
| 6 | Documentación y visualizaciones | 28/05/2026 | 29/05/2026 | 1 |
| 7 | Presentación final | 30/05/2026 | 30/05/2026 | 1 |

**Fecha límite de entrega:** 05/06/2026.

## Entregables

- Jupyter Notebook con código comentado
- Dataset limpio y procesado
- Reporte técnico con metodología y resultados
- Visualizaciones claras y profesionales
- Presentación de resultados (slides)

## Riesgos y plan de contingencia

| Riesgo | Probabilidad | Plan de contingencia |
|--------|--------------|----------------------|
| Datos de mala calidad | Baja | Acceso al proceso de generación de datos para mejorarlo |
| Modelo con bajo rendimiento | Media | Probar distintos modelos para mejorar el rendimiento |
| Falta de tiempo | Alta | Apoyo del equipo de desarrollo actual |
| Problemas técnicos | Baja | Simplificar resultados para llegar al deadline |
