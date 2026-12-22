-- Modify "datasources" table
ALTER TABLE "public"."datasources" ADD COLUMN "enable_field_summaries" boolean NOT NULL DEFAULT false;
-- Create "datasource_fields_inspected" table
CREATE TABLE "public"."datasource_fields_inspected" (
  "datasource_id" character varying NOT NULL,
  "table_name" character varying NOT NULL,
  "field_name" character varying NOT NULL,
  "encrypted_response" character varying NOT NULL,
  "data_type" character varying NULL,
  "response_last_updated" timestamptz NOT NULL,
  "max_distinct" integer NOT NULL,
  PRIMARY KEY ("datasource_id", "table_name", "field_name"),
  CONSTRAINT "datasource_fields_inspected_datasource_id_fkey" FOREIGN KEY ("datasource_id") REFERENCES "public"."datasources" ("id") ON UPDATE NO ACTION ON DELETE CASCADE
);
