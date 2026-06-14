"""Ingesta: JSON de entrelin[IA]s -> esquema propio -> Postgres.

Etapa 1 (Obtención y limpieza).

Fuente:
    boletin_oficial/data/articulos/*.json   (un archivo por publicación, completo)
    boletin_oficial/data/noticias/AAAA-MM-DD.json  (feed diario con extracto/tags)

Estrategia:
    1. Leer y unir ambas fuentes por `id` (con fallback a `slug`): los articulos
       traen texto_original y resumen; las noticias traen extracto y seccionBoletin.
    2. Mapear al esquema de la tabla `publicaciones` (ver db/schema.sql).
    3. Derivar `provincia` / `es_patagonia` por señal geográfica (keywords).
    4. Upsert en Postgres.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from sqlalchemy import text

from . import config

# Provincias patagónicas para la señal geográfica (es_patagonia).
# clave normalizada (sin acentos, minúsculas) -> nombre canónico.
PATAGONIA = {
    "neuquen": "Neuquén",
    "rio negro": "Río Negro",
    "chubut": "Chubut",
    "santa cruz": "Santa Cruz",
    "tierra del fuego": "Tierra del Fuego",
    "la pampa": "La Pampa",
}
# Topónimos/keywords adicionales que también indican Patagonia.
PATAGONIA_EXTRA = ["patagonia", "patagonico", "patagonica", "comahue", "bariloche"]


def _strip_accents(texto: str) -> str:
    """Normaliza a minúsculas sin acentos para matching robusto."""
    nfkd = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def cargar_articulos(data_dir: Path) -> list[dict]:
    """Lee data/articulos/*.json y devuelve una lista de registros crudos."""
    archivos = sorted((data_dir / "articulos").glob("*.json"))
    registros = []
    for f in archivos:
        with f.open(encoding="utf-8") as fh:
            registros.append(json.load(fh))
    return registros


def cargar_noticias(data_dir: Path) -> list[dict]:
    """Lee data/noticias/*.json (feeds diarios) y aplana los items.

    Cada archivo tiene {fecha, edicionBoletin, noticias: [...]}. Se anota la
    `seccionBoletin` y la edición a nivel item para el join posterior.
    """
    archivos = sorted((data_dir / "noticias").glob("*.json"))
    items = []
    for f in archivos:
        with f.open(encoding="utf-8") as fh:
            feed = json.load(fh)
        edicion = feed.get("edicionBoletin")
        for noticia in feed.get("noticias", []):
            noticia.setdefault("numeroEdicion", edicion)
            items.append(noticia)
    return items


def _texto_original(articulo: dict) -> str:
    """Concatena encabezado + contenido de cada artículo de textoOriginal."""
    bloque = articulo.get("textoOriginal") or {}
    partes = []
    if bloque.get("encabezado"):
        partes.append(bloque["encabezado"])
    for art in bloque.get("articulos", []) or []:
        cabecera = " ".join(p for p in (art.get("numero"), art.get("titulo")) if p)
        cuerpo = art.get("contenido", "")
        partes.append(f"{cabecera}: {cuerpo}".strip(": ").strip())
    return "\n".join(p for p in partes if p)


def detectar_provincia(texto: str) -> str | None:
    """Devuelve el nombre canónico de la primera provincia patagónica mencionada."""
    norm = _strip_accents(texto)
    for clave, canonico in PATAGONIA.items():
        if clave in norm:
            return canonico
    return None


def detectar_patagonia(texto: str) -> bool:
    """Heurística: True si el texto menciona una provincia/lugar patagónico."""
    norm = _strip_accents(texto)
    if any(clave in norm for clave in PATAGONIA):
        return True
    return any(extra in norm for extra in PATAGONIA_EXTRA)


def normalizar(articulo: dict, noticia: dict | None) -> dict:
    """Combina un articulo y su noticia en una fila de `publicaciones`."""
    meta = articulo.get("metadata") or {}
    contenido = articulo.get("contenidoIA") or {}
    noticia = noticia or {}

    titulo = contenido.get("titulo") or noticia.get("titulo") or articulo.get("slug", "")
    extracto = noticia.get("extracto")
    resumen = contenido.get("resumen")
    texto_original = _texto_original(articulo)

    # Señal geográfica sobre todo el texto disponible.
    texto_geo = " ".join(
        p for p in (titulo, extracto, resumen, texto_original) if p
    )
    provincia = detectar_provincia(texto_geo)
    es_patagonia = bool(provincia) or detectar_patagonia(texto_geo)

    return {
        "id": articulo["id"],
        "slug": articulo.get("slug") or noticia.get("slug") or articulo["id"],
        "fecha_boletin": meta.get("fechaBoletinOficial") or None,
        "numero_edicion": meta.get("numeroEdicion") or noticia.get("numeroEdicion"),
        "seccion_boletin": noticia.get("seccionBoletin"),
        "tipo_documento": meta.get("tipoDocumento") or noticia.get("tipoDocumento"),
        "numero_documento": meta.get("numeroDocumento") or noticia.get("numeroDocumento"),
        "organismo_emisor": meta.get("organismoEmisor"),
        "categoria": meta.get("categoria") or noticia.get("categoria"),
        "tema": meta.get("tema") or noticia.get("tema"),
        "titulo": titulo,
        "extracto": extracto,
        "resumen": resumen,
        "texto_original": texto_original or None,
        "tags": json.dumps(articulo.get("tags") or noticia.get("tags") or [], ensure_ascii=False),
        "provincia": provincia,
        "es_patagonia": es_patagonia,
        "url_original": meta.get("urlOriginal") or noticia.get("urlOriginal"),
    }


def construir_filas(data_dir: Path) -> list[dict]:
    """Une articulos + noticias y devuelve filas normalizadas para `publicaciones`."""
    articulos = cargar_articulos(data_dir)
    noticias = cargar_noticias(data_dir)

    # Índice de noticias por id y por slug para el join.
    noti_por_id = {n["id"]: n for n in noticias if n.get("id")}
    noti_por_slug = {n["slug"]: n for n in noticias if n.get("slug")}

    # Dedup por id (hay slugs distintos que comparten id en el origen):
    # se conserva la fila con texto_original más completo.
    por_id: dict[str, dict] = {}
    for art in articulos:
        noticia = noti_por_id.get(art.get("id")) or noti_por_slug.get(art.get("slug"))
        fila = normalizar(art, noticia)
        previa = por_id.get(fila["id"])
        if previa is None or len(fila.get("texto_original") or "") > len(previa.get("texto_original") or ""):
            por_id[fila["id"]] = fila
    return list(por_id.values())


_UPSERT_SQL = text(
    """
    INSERT INTO publicaciones (
        id, slug, fecha_boletin, numero_edicion, seccion_boletin, tipo_documento,
        numero_documento, organismo_emisor, categoria, tema, titulo, extracto,
        resumen, texto_original, tags, provincia, es_patagonia, url_original
    ) VALUES (
        :id, :slug, :fecha_boletin, :numero_edicion, :seccion_boletin, :tipo_documento,
        :numero_documento, :organismo_emisor, :categoria, :tema, :titulo, :extracto,
        :resumen, :texto_original, CAST(:tags AS JSONB), :provincia, :es_patagonia,
        :url_original
    )
    ON CONFLICT (id) DO UPDATE SET
        slug = EXCLUDED.slug,
        fecha_boletin = EXCLUDED.fecha_boletin,
        numero_edicion = EXCLUDED.numero_edicion,
        seccion_boletin = EXCLUDED.seccion_boletin,
        tipo_documento = EXCLUDED.tipo_documento,
        numero_documento = EXCLUDED.numero_documento,
        organismo_emisor = EXCLUDED.organismo_emisor,
        categoria = EXCLUDED.categoria,
        tema = EXCLUDED.tema,
        titulo = EXCLUDED.titulo,
        extracto = EXCLUDED.extracto,
        resumen = EXCLUDED.resumen,
        texto_original = EXCLUDED.texto_original,
        tags = EXCLUDED.tags,
        provincia = EXCLUDED.provincia,
        es_patagonia = EXCLUDED.es_patagonia,
        url_original = EXCLUDED.url_original
    """
)


def upsert(filas: list[dict]) -> int:
    """Inserta/actualiza filas en `publicaciones`. Devuelve cantidad afectada."""
    if not filas:
        return 0
    engine = config.get_engine()
    with engine.begin() as conn:
        conn.execute(_UPSERT_SQL, filas)
    return len(filas)


def main() -> None:
    """Punto de entrada: ejecuta la ingesta completa."""
    data_dir = config.get_boletin_data_dir()
    print(f"Leyendo JSON desde: {data_dir}")
    filas = construir_filas(data_dir)
    n_patagonia = sum(1 for f in filas if f["es_patagonia"])
    print(f"Filas normalizadas: {len(filas)}  (con señal patagónica: {n_patagonia})")
    afectadas = upsert(filas)
    print(f"Upsert en `publicaciones`: {afectadas} filas.")


if __name__ == "__main__":
    main()
