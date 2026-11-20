-- Keep the expression in sync with the keyword query in app/qa/service.py.
CREATE INDEX chunk_text_fts ON chunk USING gin (to_tsvector('english'::regconfig, text));
