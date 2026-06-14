-- ============================================================================
-- alertas-territoriales — esquema del dataset (PostgreSQL / Supabase)
-- ----------------------------------------------------------------------------
-- Diseño propio. Conserva todo lo necesario para (a) regenerar la noticia y
-- (b) entrenar el clasificador de alertas territoriales/ambientales.
-- Aplicar con:  psql "$DATABASE_URL" -f db/schema.sql
-- ============================================================================

-- ----------------------------------------------------------------------------
-- publicaciones: una fila por publicación del Boletín Oficial (procesada por
-- entrelin[IA]s). Fuente: data/articulos/*.json + data/noticias/*.json.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS publicaciones (
    id                TEXT PRIMARY KEY,            -- ej. 'bora-339518'
    slug              TEXT NOT NULL,
    fecha_boletin     DATE,
    numero_edicion    TEXT,
    seccion_boletin   TEXT,                        -- primera | segunda | tercera
    tipo_documento    TEXT,                        -- decreto | resolucion | dnu | ...
    numero_documento  TEXT,
    organismo_emisor  TEXT,
    categoria         TEXT,                        -- nacional | ...
    tema              TEXT,                        -- medio-ambiente | energia | ...

    -- Texto que consume el modelo / genera la noticia
    titulo            TEXT NOT NULL,
    extracto          TEXT,
    resumen           TEXT,
    texto_original    TEXT,                        -- concatenación de textoOriginal.articulos
    tags              JSONB DEFAULT '[]'::jsonb,

    -- Señal geográfica para el foco patagónico
    provincia         TEXT,
    es_patagonia      BOOLEAN,

    url_original      TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_publicaciones_tema          ON publicaciones (tema);
CREATE INDEX IF NOT EXISTS idx_publicaciones_fecha         ON publicaciones (fecha_boletin);
CREATE INDEX IF NOT EXISTS idx_publicaciones_es_patagonia  ON publicaciones (es_patagonia);

-- ----------------------------------------------------------------------------
-- etiquetas: label objetivo del modelo, separado para trazar su origen.
-- Una fila por publicación (relación 1:1; se permite re-etiquetar via label_source).
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS etiquetas (
    publicacion_id        TEXT PRIMARY KEY
                          REFERENCES publicaciones (id) ON DELETE CASCADE,

    es_alerta_territorial BOOLEAN NOT NULL,        -- *** TARGET del clasificador ***

    -- Origen de la etiqueta: 'regla' (baseline) | 'manual' | 'llm'
    label_source          TEXT NOT NULL DEFAULT 'regla'
                          CHECK (label_source IN ('regla', 'manual', 'llm')),
    label_confidence      REAL,                    -- [0,1], opcional

    -- Sub-temas que motivan la alerta (multi-etiqueta informativa)
    -- ej. ["ambiente","mineria","territorio"]
    temas_alerta          JSONB DEFAULT '[]'::jsonb,

    revisado_por_humano   BOOLEAN NOT NULL DEFAULT false,
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_etiquetas_target  ON etiquetas (es_alerta_territorial);
CREATE INDEX IF NOT EXISTS idx_etiquetas_source  ON etiquetas (label_source);

-- ----------------------------------------------------------------------------
-- Vista de conveniencia: dataset plano listo para pandas / scikit-learn.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW dataset_modelo AS
SELECT
    p.id,
    p.titulo,
    p.extracto,
    p.resumen,
    p.texto_original,
    p.tags,
    p.tema,
    p.organismo_emisor,
    p.es_patagonia,
    e.es_alerta_territorial,
    e.temas_alerta,
    e.label_source,
    e.revisado_por_humano
FROM publicaciones p
LEFT JOIN etiquetas e ON e.publicacion_id = p.id;
