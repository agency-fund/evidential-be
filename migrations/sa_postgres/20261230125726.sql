-- Create "bandit_arm_outcome_stats" table
CREATE TABLE "public"."bandit_arm_outcome_stats" (
  "arm_id" character varying(36) NOT NULL,
  "population" integer NOT NULL DEFAULT 0,
  "mean_outcome" double precision NOT NULL DEFAULT 0,
  "sum_squared_deviations" double precision NOT NULL DEFAULT 0,
  PRIMARY KEY ("arm_id"),
  CONSTRAINT "bandit_arm_outcome_stats_arm_id_fkey" FOREIGN KEY ("arm_id") REFERENCES "public"."arms" ("id") ON UPDATE NO ACTION ON DELETE CASCADE
);
