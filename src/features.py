"""Feature engineering de texto.

Etapa 3.

Entrada: campos de texto de `dataset_modelo` (titulo, extracto, resumen,
texto_original, tags) + señales (tema, es_patagonia).

Salida: un `ColumnTransformer` de scikit-learn que combina:
    - TF-IDF (uni+bigramas) sobre el texto curado limpio,
    - one-hot de `tema`,
    - flag numérico `es_patagonia`.

Se entrega como transformer (no como matriz pre-computada) para que el
`TfidfVectorizer` se fitee DENTRO de la validación cruzada y no haya fuga de datos.
`construir_matriz` queda como conveniencia para EDA / notebooks.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

# Stopwords en español (lista compacta; sklearn no trae stopwords ES).
STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "ella", "ellas", "ellos", "en", "entre", "era", "es", "esa", "ese",
    "eso", "esta", "estas", "este", "esto", "estos", "ha", "hace", "hacia",
    "han", "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas", "me",
    "mi", "mis", "mucho", "muy", "nada", "ni", "no", "nos", "o", "otra", "otras",
    "otro", "otros", "para", "pero", "poco", "por", "porque", "que", "se", "sea",
    "segun", "ser", "si", "sin", "sobre", "solo", "son", "su", "sus", "tambien",
    "tanto", "te", "tiene", "todo", "todos", "tras", "tu", "tus", "un", "una",
    "uno", "unos", "y", "ya", "fue", "esta", "estan", "este", "asi", "cada",
    "puede", "pueden", "debe", "deben", "sera", "seran", "art", "articulo",
    "resolucion", "decreto", "boletin", "oficial",
}

# Campos curados que componen el texto del modelo (texto_original se omite por
# ruidoso, igual que en el etiquetado).
CAMPOS_TEXTO = ["titulo", "extracto", "resumen"]
COL_TEXTO = "texto_limpio"
COL_TEMA = "tema"
COL_PATAGONIA = "es_patagonia"


def construir_texto(fila: dict) -> str:
    """Concatena los campos de texto curados + tags en un solo string."""
    partes = [fila.get(c) for c in CAMPOS_TEXTO]
    tags = fila.get("tags")
    if isinstance(tags, (list, tuple)):
        partes.append(" ".join(str(t) for t in tags))
    elif isinstance(tags, str):
        partes.append(tags)
    return " ".join(str(p) for p in partes if p)


def limpiar(texto: str) -> str:
    """Normaliza: minúsculas, sin acentos/puntuación/números, sin stopwords ES."""
    if not texto:
        return ""
    nfkd = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in nfkd if not unicodedata.combining(c))
    texto = re.sub(r"[^a-zñ\s]", " ", texto)          # solo letras
    tokens = [t for t in texto.split() if len(t) > 2 and t not in STOPWORDS_ES]
    return " ".join(tokens)


def construir_vectorizador() -> TfidfVectorizer:
    """Devuelve un TfidfVectorizer configurado (uni+bigramas)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )


def preparar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega `texto_limpio` y normaliza `tema`/`es_patagonia` para el preprocesador."""
    df = df.copy()
    df[COL_TEXTO] = df.apply(lambda fila: limpiar(construir_texto(fila)), axis=1)
    df[COL_TEMA] = df[COL_TEMA].fillna("desconocido").astype(str)
    df[COL_PATAGONIA] = df[COL_PATAGONIA].fillna(False).astype(int)
    return df


def construir_preprocesador() -> ColumnTransformer:
    """ColumnTransformer: TF-IDF(texto) + one-hot(tema) + es_patagonia numérico."""
    return ColumnTransformer(
        transformers=[
            ("texto", construir_vectorizador(), COL_TEXTO),
            ("tema", OneHotEncoder(handle_unknown="ignore"), [COL_TEMA]),
            ("patagonia", "passthrough", [COL_PATAGONIA]),
        ],
        remainder="drop",
    )


def construir_matriz(df: pd.DataFrame):
    """De un DataFrame -> (X, y) ya transformados (conveniencia para EDA).

    OJO: fitea el vectorizador sobre TODO el df; para entrenar usar el
    preprocesador dentro de un Pipeline con validación cruzada (ver train.py).
    """
    df = preparar_dataframe(df)
    y = df["es_alerta_territorial"].astype(int).to_numpy()
    pre = construir_preprocesador()
    X = pre.fit_transform(df[[COL_TEXTO, COL_TEMA, COL_PATAGONIA]])
    return X, y, pre
