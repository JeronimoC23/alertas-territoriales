"""alertas-territoriales — pipeline de datos y modelado.

Módulos:
    config    Carga de entorno y conexión a la base.
    ingest    JSON de entrelin[IA]s -> esquema propio -> Postgres.
    labeling  Pre-etiquetado por reglas (baseline) y soporte de revisión.
    features  Feature engineering de texto (TF-IDF, etc.).
    train     Entrenamiento de modelos de clasificación.
    evaluate  Métricas (F1, recall, matriz de confusión) y comparación vs baseline.
"""

__version__ = "0.1.0"
