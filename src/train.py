"""Entrenamiento de modelos de clasificación.

Etapa 4.

Modelos candidatos para el MVP (clasificación binaria es_alerta_territorial):
    - Regresión logística sobre TF-IDF (baseline ML fuerte y explicable).
    - Naive Bayes multinomial.
    - LinearSVC y RandomForest (comparación).

Consideraciones:
    - Clase positiva minoritaria -> class_weight='balanced' donde aplica.
    - Split estratificado; con ~80 registros se usa validación cruzada k-fold
      estratificada para estimar F1/recall de forma estable.
    - El preprocesamiento (TF-IDF + one-hot) va DENTRO del Pipeline para evitar
      fuga de datos entre folds.
"""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config, features
from .features import COL_PATAGONIA, COL_TEMA, COL_TEXTO

RANDOM_STATE = 42

# Definición de los modelos candidatos (nombre -> estimador).
MODELOS = {
    "logreg": LogisticRegression(max_iter=1000, class_weight="balanced",
                                 random_state=RANDOM_STATE),
    "naive_bayes": MultinomialNB(),
    "linear_svc": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
    "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=RANDOM_STATE),
}


def cargar_dataset() -> pd.DataFrame:
    """Lee la vista `dataset_modelo` de Postgres a un DataFrame de pandas.

    Filtra filas sin etiqueta (es_alerta_territorial NULL).
    """
    engine = config.get_engine()
    # ORDER BY id: Postgres no garantiza orden de filas; fijarlo hace que los
    # folds de la validación cruzada sean reproducibles entre corridas.
    df = pd.read_sql(
        "SELECT * FROM dataset_modelo WHERE es_alerta_territorial IS NOT NULL "
        "ORDER BY id",
        engine,
    )
    return df


def split(df: pd.DataFrame, test_size: float = 0.25):
    """Split estratificado train/test sobre el DataFrame ya preparado."""
    df = features.preparar_dataframe(df)
    X = df[[COL_TEXTO, COL_TEMA, COL_PATAGONIA]]
    y = df["es_alerta_territorial"].astype(int)
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )


def construir_pipeline(modelo: str = "logreg") -> Pipeline:
    """Pipeline completo: preprocesador (features) + clasificador."""
    if modelo not in MODELOS:
        raise ValueError(f"Modelo desconocido: {modelo}. Opciones: {list(MODELOS)}")
    return Pipeline([
        ("pre", features.construir_preprocesador()),
        ("clf", MODELOS[modelo]),
    ])


def entrenar(X, y, modelo: str = "logreg") -> Pipeline:
    """Entrena el modelo indicado y lo devuelve ya fiteado."""
    pipe = construir_pipeline(modelo)
    pipe.fit(X, y)
    return pipe


def evaluar_cv(df: pd.DataFrame, n_splits: int = 5) -> tuple[pd.DataFrame, dict]:
    """Validación cruzada estratificada de todos los modelos.

    Devuelve (tabla de métricas por modelo, dict de predicciones OOF por modelo).
    Usar predicciones out-of-fold permite una matriz de confusión honesta con
    todo el dataset pese al tamaño chico.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

    df = features.preparar_dataframe(df)
    X = df[[COL_TEXTO, COL_TEMA, COL_PATAGONIA]]
    y = df["es_alerta_territorial"].astype(int)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    filas, oof = [], {}
    for nombre in MODELOS:
        pipe = construir_pipeline(nombre)
        y_pred = cross_val_predict(pipe, X, y, cv=cv)
        oof[nombre] = y_pred
        filas.append({
            "modelo": nombre,
            "f1_alerta": f1_score(y, y_pred, pos_label=1, zero_division=0),
            "recall_alerta": recall_score(y, y_pred, pos_label=1, zero_division=0),
            "precision_alerta": precision_score(y, y_pred, pos_label=1, zero_division=0),
            "accuracy": accuracy_score(y, y_pred),
        })
    tabla = pd.DataFrame(filas).sort_values("f1_alerta", ascending=False).reset_index(drop=True)
    return tabla, oof


def oof_proba(df: pd.DataFrame, modelo: str = "logreg", n_splits: int = 5):
    """Probabilidades out-of-fold de la clase positiva (para ajuste de umbral).

    Devuelve (y_true, probas). Solo para modelos con predict_proba (logreg/NB/RF).
    """
    df = features.preparar_dataframe(df)
    X = df[[COL_TEXTO, COL_TEMA, COL_PATAGONIA]]
    y = df["es_alerta_territorial"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    pipe = construir_pipeline(modelo)
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return y, proba


def umbral_para_recall(y_true, proba, recall_min: float = 0.80) -> float:
    """Menor umbral que logra recall >= recall_min maximizando F1 entre los válidos.

    Si ninguno alcanza el recall objetivo, devuelve el umbral de mayor recall.
    """
    from sklearn.metrics import f1_score, recall_score

    candidatos = sorted(set(round(float(p), 4) for p in proba))
    mejor_umbral, mejor_f1, mejor_recall = 0.5, -1.0, -1.0
    for u in candidatos:
        pred = (proba >= u).astype(int)
        r = recall_score(y_true, pred, pos_label=1, zero_division=0)
        f = f1_score(y_true, pred, pos_label=1, zero_division=0)
        if r >= recall_min and f > mejor_f1:
            mejor_umbral, mejor_f1, mejor_recall = u, f, r
    if mejor_f1 < 0:  # ninguno alcanzó el recall objetivo -> el de mayor recall
        for u in candidatos:
            pred = (proba >= u).astype(int)
            r = recall_score(y_true, pred, pos_label=1, zero_division=0)
            if r > mejor_recall:
                mejor_umbral, mejor_recall = u, r
    return mejor_umbral


def guardar_modelo(modelo, ruta: str) -> None:
    """Persiste el modelo entrenado (joblib) en models/."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta)


META_F1 = 0.70
META_RECALL = 0.80


def main() -> None:
    """Entrena/evalúa por CV, elige el mejor que cumple las metas y lo persiste.

    El modelo se guarda como dict {pipeline, umbral, modelo} para que la
    inferencia aplique el mismo umbral de decisión que se evaluó.
    """
    from sklearn.metrics import f1_score, recall_score

    df = cargar_dataset()
    print(f"Dataset: {len(df)} filas | positivos={int(df['es_alerta_territorial'].sum())}")

    tabla, _ = evaluar_cv(df)
    print("\n=== Validación cruzada (5-fold estratificada) ===")
    print(tabla.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Variante logreg con umbral ajustado para favorecer recall.
    y_lr, proba_lr = oof_proba(df, "logreg")
    umbral = umbral_para_recall(y_lr, proba_lr, recall_min=META_RECALL)
    pred_u = (proba_lr >= umbral).astype(int)
    f1_u = f1_score(y_lr, pred_u, pos_label=1, zero_division=0)
    rec_u = recall_score(y_lr, pred_u, pos_label=1, zero_division=0)
    print(f"\nlogreg con umbral={umbral:.2f} -> F1={f1_u:.3f}  recall={rec_u:.3f}")

    # Selección: preferir un sistema que cumpla AMBAS metas.
    candidatos = [
        {"modelo": "logreg", "umbral": umbral, "f1": f1_u, "recall": rec_u},
    ]
    for _, r in tabla.iterrows():
        candidatos.append({"modelo": r["modelo"], "umbral": 0.5,
                           "f1": r["f1_alerta"], "recall": r["recall_alerta"]})
    cumplen = [c for c in candidatos if c["f1"] >= META_F1 and c["recall"] >= META_RECALL]
    elegido = max(cumplen or candidatos, key=lambda c: c["f1"])
    print(f"\nModelo seleccionado: {elegido['modelo']} (umbral={elegido['umbral']:.2f}) "
          f"| metas cumplidas: {'SÍ' if elegido in cumplen else 'NO'}")

    # Re-entrenar el elegido con TODO el dataset y persistir con su umbral.
    df_prep = features.preparar_dataframe(df)
    X = df_prep[[COL_TEXTO, COL_TEMA, COL_PATAGONIA]]
    y = df_prep["es_alerta_territorial"].astype(int)
    pipe = entrenar(X, y, elegido["modelo"])

    ruta = config.MODELS_DIR / "modelo_alertas.joblib"
    guardar_modelo({"pipeline": pipe, "umbral": elegido["umbral"],
                    "modelo": elegido["modelo"]}, ruta)
    print(f"Modelo guardado en: {ruta}")


if __name__ == "__main__":
    main()
