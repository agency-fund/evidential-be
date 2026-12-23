import { bucket, database, defineRailway, github, group, image, postgres, project, service, volume } from "railway/iac";

export default defineRailway(() => {
  const evidentialBe = github("agency-fund/evidential-be", { branch: "main", checkSuites: true });

  const Postgres = postgres("Postgres", { region: "asia-southeast1-eqsg3a", volume: { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, backupSchedules: ["DAILY", "WEEKLY"], region: "asia-southeast1-eqsg3a", sizeMB: 50000 } });
  Postgres.deploy = { multiRegionConfig: { "asia-southeast1-eqsg3a": { numReplicas: 1 } } };
  Postgres.networking = { privateNetworkEndpoint: "postgres-28ab76fb" };
  const appPg = database("app-pg", "postgres", { image: "ghcr.io/railwayapp-templates/postgres-ssl:18", region: "europe-west4-drams3a", volume: { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, backupSchedules: ["DAILY", "MONTHLY", "WEEKLY"], region: "europe-west4-drams3a", sizeMB: 50000 } });
  appPg.deploy = { limitOverride: { containers: { cpu: 32 } }, multiRegionConfig: { "europe-west4-drams3a": { numReplicas: 1 } } };
  appPg.networking = { privateNetworkEndpoint: "postgres-p851" };
  const tailscaleForwarderVolume = volume("tailscale-forwarder-volume", { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, region: "asia-southeast1-eqsg3a", sizeMB: 50000 });
  const PostgresPITR = bucket("Postgres-PITR", { region: "ams" });
  const evidentialWorker = service("evidential-worker", {
    source: evidentialBe,
    build: { buildEnvironment: "V3", builder: "DOCKERFILE", dockerfilePath: "Dockerfile.worker.railway", watchPatterns: [".dockerignore", ".gitignore", "Dockerfile.worker.railway", "atlas.hcl", "migrations/**", "pyproject.toml", "railway.worker.json", "src/**", "static/**", "uv.lock"] },
    replicas: { "us-west2": 1 },
    deploy: { limitOverride: { containers: { cpu: 6, memoryBytes: 16000000000 } } },
    networking: { privateNetworkEndpoint: "xngin-snapshots" },
  });
  const eviMetabase = service("evi-metabase", {
    source: image("metabase/metabase:v0.64.14.x", { autoUpdates: { schedule: [{ day: 0, endHour: 24, startHour: 0 }, { day: 1, endHour: 24, startHour: 0 }, { day: 2, endHour: 24, startHour: 0 }, { day: 3, endHour: 24, startHour: 0 }, { day: 4, endHour: 24, startHour: 0 }, { day: 5, endHour: 24, startHour: 0 }, { day: 6, endHour: 24, startHour: 0 }], type: "patch" } }),
    build: { builder: "RAILPACK" },
    healthcheck: "/api/health",
    replicas: { "asia-southeast1-eqsg3a": 1 },
    networking: { privateNetworkEndpoint: "metabase" },
  });
  const evidentialBe2 = service("evidential-be", {
    source: evidentialBe,
    build: { buildEnvironment: "V3", builder: "DOCKERFILE", dockerfilePath: "Dockerfile.railway", watchPatterns: [".dockerignore", ".gitignore", "Dockerfile.railway", "atlas.hcl", "migrations/**", "pyproject.toml", "railway.json", "src/**", "static/**", "uv.lock"] },
    healthcheck: "/_healthchecks/db?ref=railway",
    preDeploy: "/bin/sh -c \"exec ./atlas migrate apply --env sa_postgres --url \\\"$DATABASE_URL\\\"\"",
    replicas: { "europe-west4-drams3a": 3 },
    deploy: { limitOverride: { containers: { cpu: 32, memoryBytes: 16000000000 } } },
    domains: [{ domain: "api.evidential.dev", port: 8000 }],
    networking: { privateNetworkEndpoint: "xngin" },
  });
  const TailscaleForwarder = service("Tailscale Forwarder", {
    source: image("ghcr.io/brody192/tailscale-forwarder:latest", { autoUpdates: { schedule: [{ day: 0, endHour: 6, startHour: 2 }, { day: 1, endHour: 6, startHour: 2 }, { day: 2, endHour: 6, startHour: 2 }, { day: 3, endHour: 6, startHour: 2 }, { day: 4, endHour: 6, startHour: 2 }, { day: 5, endHour: 6, startHour: 2 }, { day: 6, endHour: 6, startHour: 2 }], type: "patch" } }),
    build: { buildEnvironment: "V3", builder: "RAILPACK" },
    replicas: { "asia-southeast1-eqsg3a": 1 },
    networking: { privateNetworkEndpoint: "tailscale-forwarder" },
    volumeMounts: { "/data": tailscaleForwarderVolume },
  });
  const evidentialFe = service("evidential-fe", {
    source: github("agency-fund/evidential-fe", { branch: "main", checkSuites: true, rootDirectory: "/" }),
    build: { buildEnvironment: "V3", builder: "NIXPACKS" },
    replicas: { "europe-west4-drams3a": 1 },
    deploy: { limitOverride: { containers: { cpu: 4, memoryBytes: 4000000000 } } },
    domains: ["app.evidential.dev"],
    networking: { privateNetworkEndpoint: "xngin-dash" },
  });
  const Metabase = group("Metabase", [Postgres, eviMetabase]);

  return project("xngin", {
    variables: { managed: false },
    resources: [evidentialWorker, evidentialBe2, appPg, TailscaleForwarder, evidentialFe, tailscaleForwarderVolume, PostgresPITR, Metabase],
  });
});
