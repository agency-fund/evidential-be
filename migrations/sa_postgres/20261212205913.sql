-- The rows are a cache. Delete them so that the NOT NULL column can be added, and so that no stored string values
-- remain; summaries are recomputed on request.
DELETE FROM "public"."datasource_fields_inspected";
-- Modify "datasource_fields_inspected" table
ALTER TABLE "public"."datasource_fields_inspected" ADD COLUMN "max_distinct" integer NOT NULL;
