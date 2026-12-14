-- Create "datasource_fields_inspected" table
CREATE TABLE "public"."datasource_fields_inspected" (
  "datasource_id" character varying NOT NULL,
  "table_name" character varying NOT NULL,
  "field_name" character varying NOT NULL,
  "response" jsonb NOT NULL,
  "computed_at" timestamptz NOT NULL,
  PRIMARY KEY ("datasource_id", "table_name", "field_name"),
  CONSTRAINT "datasource_fields_inspected_datasource_id_fkey" FOREIGN KEY ("datasource_id") REFERENCES "public"."datasources" ("id") ON UPDATE NO ACTION ON DELETE CASCADE
);
