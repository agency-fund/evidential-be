-- Create "bandit_arm_outcome_stats" table
CREATE TABLE "public"."bandit_arm_outcome_stats" (
  "arm_id" character varying(36) NOT NULL,
  "population" integer NOT NULL DEFAULT 0,
  "outcome_squared" double precision NOT NULL DEFAULT 0,
  "context_outcome" double precision[] NOT NULL,
  "context_outer_product" double precision[] NOT NULL,
  PRIMARY KEY ("arm_id"),
  CONSTRAINT "bandit_arm_outcome_stats_arm_id_fkey" FOREIGN KEY ("arm_id") REFERENCES "public"."arms" ("id") ON UPDATE NO ACTION ON DELETE CASCADE
);
