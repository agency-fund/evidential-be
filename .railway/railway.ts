import { defineRailway, github, project, service } from "railway/iac";

export const partial = "evidential-be";

const WORKER_DRAINING_SECONDS = 120; // checked by src/xngin/apiserver/worker/test_cli.py

export default defineRailway(() => {
  const evidentialBe = github("agency-fund/evidential-be", { branch: "main", checkSuites: true });

  const evidentialWorker = service("evidential-worker", {
    source: evidentialBe,
    build: { buildEnvironment: "V3", builder: "DOCKERFILE", dockerfilePath: "Dockerfile.worker.railway", watchPatterns: [".dockerignore", ".gitignore", "Dockerfile.worker.railway", "atlas.hcl", "migrations/**", "pyproject.toml", "src/**", "static/**", "uv.lock"] },
    replicas: { "us-west2": 1 },
    deploy: { drainingSeconds: WORKER_DRAINING_SECONDS, restartPolicyType: "ALWAYS", limitOverride: { containers: { cpu: 6, memoryBytes: 16000000000 } } },
    networking: { privateNetworkEndpoint: "xngin-snapshots" },
  });
  const evidentialBe2 = service("evidential-be", {
    source: evidentialBe,
    build: { buildEnvironment: "V3", builder: "DOCKERFILE", dockerfilePath: "Dockerfile.railway", watchPatterns: [".dockerignore", ".gitignore", "Dockerfile.railway", "atlas.hcl", "migrations/**", "pyproject.toml", "src/**", "static/**", "uv.lock"] },
    healthcheck: "/_healthchecks/db?ref=railway",
    preDeploy: "/bin/sh -c \"exec ./atlas migrate apply --env sa_postgres --url \\\"$DATABASE_URL\\\"\"",
    replicas: { "europe-west4-drams3a": 3 },
    deploy: { drainingSeconds: 120, limitOverride: { containers: { cpu: 32, memoryBytes: 16000000000 } } },
    domains: [{ domain: "api.evidential.dev", port: 8000 }],
    networking: { privateNetworkEndpoint: "xngin" },
  });

  return project("xngin", {
    variables: { managed: false },
    resources: [evidentialWorker, evidentialBe2],
  });
});
