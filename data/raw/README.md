# `data/raw/` — Fuentes Primarias y Secundarias del Puquina (`puq`)

Este directorio almacena las fuentes documentales sin procesar (PDFs, transcripciones diplomáticas y glosarios reconstruidos) que alimentan el pipeline de `puquina-nlp-legacy`.

## Fuentes esperadas

Coloca en este directorio los archivos fuente originales antes de ejecutar `make extract`:

1. ***The Puquina Corpus* (Language Science Press / ediciones académicas digitales)**
   - Archivo sugerido: `the_puquina_corpus.pdf`
   - Contiene transcripciones críticas, alineaciones paralelas y notas filológicas modernas.

2. ***Rituale seu Manuale Peruanum* — Fray Luis Jerónimo de Oré (Nápoles, 1607)**
   - Archivo sugerido: `ore_1607_rituale.pdf`
   - Fuente colonial primaria que contiene los textos litúrgicos paralelos en cuatro lenguas:
     - Puquina (`puq`)
     - Español (`es`)
     - Quechua (`qu`)
     - Aimara (`ay`)
   - Secciones clave: *Pater Noster*, *Ave Maria*, *Credo*, *Salve Regina*, *Confiteor*, *Mandamientos*, *Artículos de la Fe* y fórmulas sacramentales (Bautismo, Matrimonio, Extremaunción).

3. **Glosarios y reconstrucciones morfológicas**
   - Archivo sugerido: `puquina_glossary.csv` o `puquina_glossary.json`
   - Basados en estudios de referencia (e.g., Torero 2002; Adelaar & van de Kerke 2009; Cerrón-Palomino 2013; Moulian et al.).

## Archivo semilla (incluido)

- [`sample_ore_1607.json`](sample_ore_1607.json): Muestra verificada con 3 versículos del *Pater Noster* de Oré (1607) alineados en las 4 lenguas con segmentación morfémica y glosas IGT (Leipzig Glossing Rules), permitiendo ejecutar y probar todo el pipeline inmediatamente.

## Política de derechos y reproducibilidad

- Los PDFs bajo licencia restrictiva no deben subirse a Git (`.gitignore` excluye `*.pdf` en `data/raw/`).
- Cada registro extraído conserva trazabilidad exacta mediante `source_id`, `folio_or_page`, `liturgical_section` y `line_number`.
