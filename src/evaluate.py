"""Evaluación y selección del mejor modelo.

Etapa 5.

Reporta, para la clase "alerta territorial/ambiental":
    - F1-score (métrica principal; meta >= 0.70)
    - Recall (meta >= 0.80)
    - Accuracy, precisión por clase, matriz de confusión
    - Comparación contra el baseline por reglas (labeling.predecir_baseline)

Genera figuras en reports/figures/ para el informe técnico.
"""

from __future__ import annotations

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")  # headless en scripts; respeta el backend de Colab/Jupyter
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from . import config, labeling, train

META_F1 = 0.70
META_RECALL = 0.80


def metricas(y_true, y_pred) -> dict:
    """Devuelve F1, recall, precision, accuracy de la clase positiva (alerta=1)."""
    return {
        "f1_alerta": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_alerta": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision_alerta": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def matriz_confusion(y_true, y_pred, ruta_fig: str | None = None, titulo: str = "Matriz de confusión"):
    """Calcula (y opcionalmente grafica) la matriz de confusión."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if ruta_fig:
        etiquetas = ["no-alerta", "alerta"]
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=etiquetas)
        ax.set_yticks([0, 1], labels=etiquetas)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(titulo)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=14)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_fig, dpi=120)
        plt.close(fig)
    return cm


def comparar_vs_baseline(y_true, y_pred_modelo, y_pred_baseline) -> pd.DataFrame:
    """Tabla comparativa modelo vs baseline por reglas."""
    filas = [
        {"sistema": "baseline_reglas", **metricas(y_true, y_pred_baseline)},
        {"sistema": "modelo", **metricas(y_true, y_pred_modelo)},
    ]
    return pd.DataFrame(filas)


def reporte(modelo, X_test, y_test) -> dict:
    """Evaluación de un modelo ya fiteado sobre un set de test; imprime y devuelve."""
    y_pred = modelo.predict(X_test)
    m = metricas(y_test, y_pred)
    print("  " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
    return m


def _grafico_comparacion(tabla: pd.DataFrame, ruta_fig: str) -> None:
    """Barras de F1/recall/precision por sistema (baseline + modelos)."""
    metr = ["f1_alerta", "recall_alerta", "precision_alerta"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(tabla))
    ancho = 0.25
    for i, met in enumerate(metr):
        ax.bar([p + i * ancho for p in x], tabla[met], width=ancho, label=met)
    ax.set_xticks([p + ancho for p in x], labels=tabla["sistema"], rotation=20, ha="right")
    ax.axhline(META_F1, color="gray", ls="--", lw=1, label=f"meta F1={META_F1}")
    ax.axhline(META_RECALL, color="red", ls=":", lw=1, label=f"meta recall={META_RECALL}")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (clase alerta)")
    ax.set_title("Comparación de sistemas — clase alerta")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_fig, dpi=120)
    plt.close(fig)


def main() -> None:
    """Evaluación completa: CV de modelos + baseline, figuras y selección."""
    df = train.cargar_dataset()
    y_true = df["es_alerta_territorial"].astype(int).to_numpy()

    # Exportar el dataset limpio y etiquetado (entregable: data/processed/).
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.PROCESSED_DIR / "dataset_modelo.csv"
    df.to_csv(ruta_csv, index=False)
    print(f"Dataset procesado exportado: {ruta_csv}  ({len(df)} filas)\n")

    # Baseline por reglas (simple, solo por `tema`).
    y_base = [int(b) for b in labeling.predecir_baseline(df.to_dict("records"))]
    m_base = metricas(y_true, y_base)

    # Modelos por validación cruzada (predicciones out-of-fold).
    tabla_cv, oof = train.evaluar_cv(df)

    # Tabla unificada: baseline + modelos, ordenada por F1.
    filas = [{"sistema": "baseline_reglas", **m_base}]
    for _, r in tabla_cv.iterrows():
        filas.append({
            "sistema": r["modelo"],
            "f1_alerta": r["f1_alerta"],
            "recall_alerta": r["recall_alerta"],
            "precision_alerta": r["precision_alerta"],
            "accuracy": r["accuracy"],
        })
    tabla = pd.DataFrame(filas)

    # Variante con umbral ajustado para favorecer recall (logreg da probabilidades).
    y_lr, proba_lr = train.oof_proba(df, "logreg")
    umbral = train.umbral_para_recall(y_lr, proba_lr, recall_min=META_RECALL)
    y_umbral = (proba_lr >= umbral).astype(int)
    m_umbral = metricas(y_lr, y_umbral)
    filas.append({"sistema": f"logreg_umbral={umbral:.2f}", **m_umbral})
    oof[f"logreg_umbral={umbral:.2f}"] = y_umbral
    tabla = pd.DataFrame(filas).sort_values("f1_alerta", ascending=False).reset_index(drop=True)

    print("=== Resultados (clase alerta) — modelos por CV 5-fold ===")
    print(tabla.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Mejor sistema que CUMPLE ambas metas (F1>=0.70 y recall>=0.80); si ninguno,
    # el de mayor F1.
    cumplen = tabla[(tabla["f1_alerta"] >= META_F1) & (tabla["recall_alerta"] >= META_RECALL)]
    if len(cumplen):
        mejor = cumplen.iloc[0]["sistema"]
    else:
        mejor = tabla.iloc[0]["sistema"]
    y_mejor = oof[mejor]
    fila_mejor = tabla[tabla["sistema"] == mejor].iloc[0]
    print(f"\nModelo seleccionado: {mejor}")
    cumple = (fila_mejor["f1_alerta"] >= META_F1 and fila_mejor["recall_alerta"] >= META_RECALL)
    print(f"Cumple metas (F1>={META_F1} y recall>={META_RECALL}): {'SÍ' if cumple else 'NO'} "
          f"(F1={fila_mejor['f1_alerta']:.3f}, recall={fila_mejor['recall_alerta']:.3f})")

    # Figuras.
    fig_cm = config.FIGURES_DIR / f"matriz_confusion_{mejor}.png"
    matriz_confusion(y_true, y_mejor, str(fig_cm), titulo=f"Matriz de confusión — {mejor} (OOF)")
    fig_cmp = config.FIGURES_DIR / "comparacion_modelos.png"
    _grafico_comparacion(tabla, str(fig_cmp))
    print(f"\nFiguras guardadas en: {config.FIGURES_DIR}")
    print(f"  - {fig_cm.name}")
    print(f"  - {fig_cmp.name}")

    # Comparación explícita mejor modelo vs baseline.
    print("\n=== Mejor modelo vs baseline por reglas ===")
    print(comparar_vs_baseline(y_true, y_mejor, y_base).to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
