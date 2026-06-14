# Base de datos (Supabase / PostgreSQL)

El dataset vive en una base PostgreSQL servida por **Supabase**.

## 1. Crear el proyecto

1. Crear un proyecto en [supabase.com](https://supabase.com).
2. **Project Settings → Database → Connection string (URI)** y copiar la cadena.
3. Pegarla en `.env` como `DATABASE_URL` (ver `.env.example`).
   - Puerto **5432** (conexión directa): para aplicar migraciones/`schema.sql`.
   - Puerto **6543** (pooler): para scripts del pipeline.

## 2. Aplicar el esquema

```bash
psql "$DATABASE_URL" -f db/schema.sql
```

Crea las tablas `publicaciones` y `etiquetas`, los índices y la vista
`dataset_modelo` (dataset plano para pandas/scikit-learn).

> Alternativa: pegar el contenido de `schema.sql` en el **SQL Editor** de Supabase.

## 3. Modelo de datos

- **`publicaciones`** — una fila por publicación del Boletín (texto + metadata).
- **`etiquetas`** — `es_alerta_territorial` (target) + trazabilidad del origen de
  la etiqueta (`regla` / `manual` / `llm`) y revisión humana.
- **`dataset_modelo`** (vista) — join listo para entrenar.

Ver el detalle de cada campo en [`schema.sql`](schema.sql).
