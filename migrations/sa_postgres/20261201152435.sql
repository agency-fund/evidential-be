-- Create "feedback" table
CREATE TABLE "public"."feedback" (
  "id" character varying NOT NULL,
  "organization_id" character varying NOT NULL,
  "user_id" character varying NULL,
  "text" character varying(5000) NOT NULL,
  "tags" character varying(64)[] NOT NULL DEFAULT '{}',
  "resolved_at" timestamptz NULL,
  "created_at" timestamptz NOT NULL DEFAULT now(),
  "updated_at" timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY ("id"),
  CONSTRAINT "feedback_organization_id_fkey" FOREIGN KEY ("organization_id") REFERENCES "public"."organizations" ("id") ON UPDATE NO ACTION ON DELETE CASCADE,
  CONSTRAINT "feedback_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "public"."users" ("id") ON UPDATE NO ACTION ON DELETE SET NULL
);
-- Create index "ix_feedback_org_created" to table: "feedback"
CREATE INDEX "ix_feedback_org_created" ON "public"."feedback" ("organization_id", "created_at");
