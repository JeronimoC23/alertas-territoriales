# Informe técnico — Detector de alertas territoriales en el Boletín Oficial

> Plantilla. Se completa al avanzar las etapas del proyecto.

## 1. Introducción y objetivo

- Problema, contexto (entrelín[IA]s / Cooperativa Lawal) y objetivo SMART.
- Ver [`docs/objetivo_smart.md`](../docs/objetivo_smart.md).

## 2. Datos

- Fuente: publicaciones del Boletín Oficial procesadas por entrelín[IA]s.
- Esquema del dataset (tablas `publicaciones` + `etiquetas`): ver [`db/schema.sql`](../db/schema.sql).
- Tamaño, balance de clases y criterio de etiquetado (reglas → revisión humana).

## 3. Metodología

- Limpieza y normalización.
- Análisis exploratorio (resumen de hallazgos).
- Feature engineering (TF-IDF + categóricas).
- Modelos evaluados y estrategia de validación.

## 4. Resultados

| Modelo | F1 (alerta) | Recall | Precisión | Accuracy |
|--------|------------:|-------:|----------:|---------:|
| Baseline por reglas | – | – | – | – |
| … | – | – | – | – |

- Meta: **F1 ≥ 0.70** y **recall ≥ 0.80**.
- Matriz de confusión del mejor modelo (figura en `reports/figures/`).

## 5. Conclusiones

- Modelo seleccionado y justificación.
- Limitaciones (tamaño del dataset, sesgos).
- Próximos pasos (más datos, alertas Telegram/WhatsApp, repo público de modelos).
