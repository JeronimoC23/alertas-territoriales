"""Etiquetado: baseline por reglas + soporte de revisión humana.

Etapa 1/4.

La pre-etiqueta por reglas cumple DOBLE función:
    - Punto de partida del etiquetado (luego revisable a mano -> label_source='manual').
    - **Baseline por reglas** contra el que se compara el modelo (objetivo del docx).

Para que la comparación modelo-vs-baseline NO sea trivial usamos DOS heurísticas
de distinta fuerza:

    - `etiquetar_por_reglas` (ground truth): regla RICA. Marca alerta si el `tema`
      del Boletín es de alerta **o** si aparecen >=2 sub-temas territoriales/
      ambientales por keyword en los campos *curados* (título+extracto+resumen+tags,
      NO el texto legal completo, que es demasiado ruidoso). Es el target del modelo.

    - `predecir_baseline`: regla SIMPLE. Marca alerta solo por `tema`. Es el
      "primer filtro ingenuo" que el modelo debería superar (sobre todo en recall).

Así el modelo tiene señal real para aprender (las keywords de los campos curados)
por encima del baseline. Con esta definición el balance es ~45% positivos.

NOTA metodológica: las etiquetas se derivan por reglas sobre el mismo texto que ve
el modelo (decisión del proyecto: label_source='regla'). Por eso el techo del modelo
es alto; el valor real está en (a) generalizar el patrón vía TF-IDF más allá de las
keywords exactas y (b) superar al baseline por-tema. Para producción conviene migrar
a label_source='manual'/'llm' (la tabla `etiquetas` ya lo soporta).
"""

from __future__ import annotations

import json as _json

from sqlalchemy import text

from . import config
from .ingest import _strip_accents

# Temas (metadata.tema del Boletín) que, a priori, disparan alerta.
TEMAS_ALERTA = {
    "medio-ambiente", "energia", "mineria", "agro", "recursos-naturales", "presupuesto",
}

# Palabras clave por sub-tema (para temas_alerta y para el etiquetado rico).
KEYWORDS = {
    "ambiente": ["ambiental", "contaminacion", "residuos", "glaciar", "bosque", "fauna",
                 "emision", "clima"],
    "territorio": ["tierras", "territorio", "comunidad", "indigena", "expropiacion",
                   "originario", "mapuche"],
    "recursos-naturales": ["agua", "rio", "cuenca", "pesca", "hidrocarburo", "acuifero"],
    "energia": ["energia", "gas", "petroleo", "represa", "electrica", "vaca muerta",
                "renovable"],
    "mineria": ["mineria", "minera", "litio", "yacimiento", "extraccion", "cobre"],
    "agro": ["agro", "ganaderia", "desmonte", "suelo", "agropecuario", "riego"],
    "presupuesto": ["presupuesto", "partida", "subsidio", "fondo"],
}

# Sub-temas considerados "de alerta" (presupuesto es informativo: cuenta para
# temas_alerta pero, por sí solo, no fuerza alerta vía keyword).
SUBTEMAS_ALERTA = {"ambiente", "territorio", "recursos-naturales", "energia", "mineria", "agro"}


def _texto_concatenado(pub: dict) -> str:
    """Une los campos *curados* + tags para el matching de keywords.

    Se excluye `texto_original` a propósito: el texto legal completo dispara casi
    todas las keywords ("fondo", "agua", "suelo"...) y degenera la etiqueta.
    """
    tags = pub.get("tags") or []
    if isinstance(tags, str):  # puede venir serializado como JSON string
        try:
            tags = _json.loads(tags)
        except (ValueError, TypeError):
            tags = [tags]
    tags_txt = " ".join(str(t) for t in tags)
    campos = [pub.get("titulo"), pub.get("extracto"), pub.get("resumen"), tags_txt]
    return _strip_accents(" ".join(c for c in campos if c))


def subtemas_detectados(pub: dict) -> list[str]:
    """Sub-temas cuyas keywords aparecen en el texto de la publicación."""
    texto = _texto_concatenado(pub)
    detectados = []
    for subtema, palabras in KEYWORDS.items():
        if any(p in texto for p in palabras):
            detectados.append(subtema)
    return detectados


def etiquetar_por_reglas(pub: dict) -> dict:
    """Aplica la heurística RICA y devuelve un registro de `etiquetas`.

    es_alerta = (tema ∈ TEMAS_ALERTA) OR (algún sub-tema de alerta por keyword).
    """
    tema = (pub.get("tema") or "").strip().lower()
    por_tema = tema in TEMAS_ALERTA

    subtemas = subtemas_detectados(pub)
    # Señal por keyword: requiere >=2 sub-temas de alerta para evitar falsos positivos.
    n_alerta = sum(1 for s in subtemas if s in SUBTEMAS_ALERTA)
    por_keyword = n_alerta >= 2

    es_alerta = bool(por_tema or por_keyword)

    # Confianza: máxima si ambas señales coinciden; intermedia si solo una.
    if por_tema and por_keyword:
        confidence = 1.0
    elif por_tema or por_keyword:
        confidence = 0.7
    else:
        confidence = 0.9  # negativo claro (sin tema ni keyword de alerta)

    return {
        "publicacion_id": pub["id"],
        "es_alerta_territorial": es_alerta,
        "label_source": "regla",
        "label_confidence": confidence,
        "temas_alerta": subtemas,
        "revisado_por_humano": False,
    }


def predecir_baseline(publicaciones: list[dict]) -> list[bool]:
    """Baseline por reglas SIMPLE (solo por `tema`) para comparar contra el modelo."""
    preds = []
    for pub in publicaciones:
        tema = (pub.get("tema") or "").strip().lower()
        preds.append(tema in TEMAS_ALERTA)
    return preds


import json as _json

_UPSERT_SQL = text(
    """
    INSERT INTO etiquetas (
        publicacion_id, es_alerta_territorial, label_source, label_confidence,
        temas_alerta, revisado_por_humano
    ) VALUES (
        :publicacion_id, :es_alerta_territorial, :label_source, :label_confidence,
        CAST(:temas_alerta AS JSONB), :revisado_por_humano
    )
    ON CONFLICT (publicacion_id) DO UPDATE SET
        es_alerta_territorial = EXCLUDED.es_alerta_territorial,
        label_source = EXCLUDED.label_source,
        label_confidence = EXCLUDED.label_confidence,
        temas_alerta = EXCLUDED.temas_alerta,
        revisado_por_humano = EXCLUDED.revisado_por_humano,
        updated_at = now()
    """
)


def persistir_etiquetas(etiquetas: list[dict]) -> int:
    """Inserta/upsert en la tabla `etiquetas`. Devuelve cantidad afectada."""
    if not etiquetas:
        return 0
    filas = []
    for e in etiquetas:
        fila = dict(e)
        fila["temas_alerta"] = _json.dumps(e.get("temas_alerta") or [], ensure_ascii=False)
        filas.append(fila)
    engine = config.get_engine()
    with engine.begin() as conn:
        conn.execute(_UPSERT_SQL, filas)
    return len(filas)


def _leer_publicaciones() -> list[dict]:
    """Lee `publicaciones` de Postgres como lista de dicts."""
    engine = config.get_engine()
    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT id, tema, titulo, extracto, resumen, texto_original, tags "
                 "FROM publicaciones")
        ).mappings().all()
    return [dict(r) for r in rows]


def main() -> None:
    """Etiqueta todas las publicaciones por reglas y persiste en `etiquetas`."""
    publicaciones = _leer_publicaciones()
    print(f"Publicaciones a etiquetar: {len(publicaciones)}")
    etiquetas = [etiquetar_por_reglas(p) for p in publicaciones]
    positivos = sum(1 for e in etiquetas if e["es_alerta_territorial"])
    print(f"Etiqueta (regla rica)  -> alerta: {positivos} | no-alerta: {len(etiquetas) - positivos}")
    base = predecir_baseline(publicaciones)
    print(f"Baseline (regla simple) -> alerta: {sum(base)} | no-alerta: {len(base) - sum(base)}")
    afectadas = persistir_etiquetas(etiquetas)
    print(f"Upsert en `etiquetas`: {afectadas} filas.")


if __name__ == "__main__":
    main()
