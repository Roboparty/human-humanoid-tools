import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (!specifier.startsWith("@/")) return nextResolve(specifier, context);
    const extension = specifier.endsWith(".ts") ? "" : ".ts";
    const url = new URL(`../src/${specifier.slice(2)}${extension}`, import.meta.url);
    return nextResolve(url.href, context);
  },
});

const { retarget: runH2rRetarget, retargetExportUrl } = await import(
  "../src/features/h2r/api.ts"
);
const { runR2rRetarget, r2rExportUrl } = await import("../src/features/r2r/api.ts");
const { runHumanBatch, runR2rBatch } = await import("../src/features/batch/api.ts");
const { validateExportOptions } = await import("../src/features/result/model.ts");

test("H2R retarget forwards frax_profile and use_refined_object_poses only for FRAX", async () => {
  const bodies: Array<Record<string, unknown>> = [];
  const fetcher: typeof fetch = async (input, init) => {
    if (String(input) === "/api/retarget") {
      bodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      return Response.json({ job_id: "h2r-job" });
    }
    return Response.json({
      id: "h2r-job",
      kind: "retarget",
      status: "done",
      result: {
        trajectory: { frames: [] },
        export_token: "tok",
        num_frames: 4,
        has_refined_object_poses: true,
        use_refined_object_poses: true,
        execution_provenance: { backend: "frax" },
      },
    });
  };

  await runH2rRetarget(
    {
      robot: "rp1",
      motion_token: "m1",
      reference: "smpl",
      backend: "frax",
      frax_profile: "emr",
      use_refined_object_poses: true,
      window_repair: true,
    },
    { fetcher },
  );
  assert.equal(bodies[0]?.frax_profile, "emr");
  assert.equal(bodies[0]?.use_refined_object_poses, true);
  assert.equal(bodies[0]?.window_repair, true);

  await runH2rRetarget(
    {
      robot: "rp1",
      motion_token: "m1",
      reference: "smpl",
      backend: "newton",
      frax_profile: "emr",
      use_refined_object_poses: true,
      window_repair: true,
    },
    { fetcher },
  );
  assert.equal("frax_profile" in (bodies[1] ?? {}), false);
  assert.equal("use_refined_object_poses" in (bodies[1] ?? {}), false);
  assert.equal("window_repair" in (bodies[1] ?? {}), false);
});

test("R2R retarget forwards frax_profile only when backend is FRAX", async () => {
  const bodies: Array<Record<string, unknown>> = [];
  const fetcher: typeof fetch = async (input, init) => {
    if (String(input) === "/api/r2r/retarget") {
      bodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      return Response.json({ job_id: "r2r-job" });
    }
    return Response.json({
      id: "r2r-job",
      kind: "r2r_retarget",
      status: "done",
      result: {
        trajectory: { frames: [] },
        export_token: "tok",
        stem: "clip",
        num_frames: 4,
        source_fps: 30,
        execution_provenance: { backend: "frax" },
      },
    });
  };

  await runR2rRetarget(
    {
      target: "h2",
      source: "rp1",
      sourceToken: "s1",
      backend: "frax",
      fraxProfile: "emr",
      useRefinedObjectPoses: true,
      windowRepair: true,
    },
    { fetcher, pollIntervalMs: 0 },
  );
  assert.equal(bodies[0]?.frax_profile, "emr");
  assert.equal(bodies[0]?.use_refined_object_poses, true);
  assert.equal(bodies[0]?.window_repair, true);

  await runR2rRetarget(
    {
      target: "h2",
      source: "rp1",
      sourceToken: "s1",
      backend: "newton",
      fraxProfile: "emr",
      useRefinedObjectPoses: true,
      windowRepair: true,
    },
    { fetcher, pollIntervalMs: 0 },
  );
  assert.equal("frax_profile" in (bodies[1] ?? {}), false);
  assert.equal("use_refined_object_poses" in (bodies[1] ?? {}), false);
  assert.equal("window_repair" in (bodies[1] ?? {}), false);
});

test("Batch APIs serialize frax_profile and use_refined_object_poses", async () => {
  const bodies: Array<Record<string, unknown>> = [];
  const makeFetcher = (kind: string): typeof fetch => async (input, init) => {
    if (String(input).endsWith("/retarget")) {
      bodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      return Response.json({ job_id: `${kind}-job` });
    }
    return Response.json({
      id: `${kind}-job`,
      kind,
      status: "done",
      result: {
        written: [],
        errors: [],
        failures: [],
        format: "csv",
        download_name: "out.zip",
        artifact_path: "/tmp/out.zip",
      },
    });
  };

  await runHumanBatch(
    {
      robot: "rp1",
      entries: [{ source_path: "/motions/box.npz", reference: "smplx" }],
      reference: "smplx",
      backend: "frax",
      out_dir: "out",
      format: "csv",
      csv_header: true,
      foot_clamp_anti_penetration: false,
      frax_profile: "emr",
      use_refined_object_poses: true,
      window_repair: true,
    },
    { fetcher: makeFetcher("batch"), pollIntervalMs: 0 },
  );
  assert.equal(bodies[0]?.frax_profile, "emr");
  assert.equal(bodies[0]?.use_refined_object_poses, true);
  assert.equal(bodies[0]?.window_repair, true);

  await runR2rBatch(
    {
      source: "rp1",
      target: "h2",
      entries: [{ source_path: "/motions/traj.csv" }],
      backend: "frax",
      out_dir: "out",
      format: "csv",
      csv_header: true,
      frax_profile: "emr",
      use_refined_object_poses: true,
      window_repair: true,
    },
    { fetcher: makeFetcher("r2r_batch"), pollIntervalMs: 0 },
  );
  assert.equal(bodies[1]?.frax_profile, "emr");
  assert.equal(bodies[1]?.use_refined_object_poses, true);
  assert.equal(bodies[1]?.window_repair, true);

  // Non-FRAX batch calls must strip FRAX-only options at the API boundary.
  await runHumanBatch(
    {
      robot: "rp1",
      entries: [{ source_path: "/motions/box.npz", reference: "smplx" }],
      reference: "smplx",
      backend: "newton",
      out_dir: "out",
      format: "csv",
      csv_header: true,
      foot_clamp_anti_penetration: false,
      frax_profile: "emr",
      use_refined_object_poses: true,
      window_repair: true,
    },
    { fetcher: makeFetcher("batch"), pollIntervalMs: 0 },
  );
  assert.equal("frax_profile" in (bodies[2] ?? {}), false);
  assert.equal("use_refined_object_poses" in (bodies[2] ?? {}), false);
  assert.equal("window_repair" in (bodies[2] ?? {}), false);

  await runR2rBatch(
    {
      source: "rp1",
      target: "h2",
      entries: [{ source_path: "/motions/traj.csv" }],
      backend: "newton",
      out_dir: "out",
      format: "csv",
      csv_header: true,
      frax_profile: "emr",
      use_refined_object_poses: true,
      window_repair: true,
    },
    { fetcher: makeFetcher("r2r_batch"), pollIntervalMs: 0 },
  );
  assert.equal("frax_profile" in (bodies[3] ?? {}), false);
  assert.equal("use_refined_object_poses" in (bodies[3] ?? {}), false);
  assert.equal("window_repair" in (bodies[3] ?? {}), false);

  // Omitted frax_profile stays omitted (preserves robot YAML preset default).
  await runHumanBatch(
    {
      robot: "rp1",
      entries: [{ source_path: "/motions/box.npz", reference: "smplx" }],
      reference: "smplx",
      backend: "frax",
      out_dir: "out",
      format: "csv",
      csv_header: true,
      foot_clamp_anti_penetration: false,
    },
    { fetcher: makeFetcher("batch"), pollIntervalMs: 0 },
  );
  assert.equal("frax_profile" in (bodies[4] ?? {}), false);
});

test("Export validation and URL builder carry optional useRefinedObjectPoses", () => {
  const validated = validateExportOptions({
    format: "csv",
    fps: "",
    start: "",
    end: "",
    csvHeader: true,
    useRefinedObjectPoses: true,
  });
  assert.equal(validated.valid, true);
  if (validated.valid) {
    assert.equal(validated.options.useRefinedObjectPoses, true);
    assert.equal(
      retargetExportUrl("tok1", validated.options),
      "/api/export/tok1?fmt=csv&use_refined_object_poses=1",
    );
  }

  assert.equal(
    retargetExportUrl("tok1", { format: "pkl", useRefinedObjectPoses: false }),
    "/api/export/tok1?fmt=pkl&use_refined_object_poses=0",
  );
  assert.equal(
    retargetExportUrl("tok1", { format: "npz", useRefinedObjectPoses: true }),
    "/api/export/tok1?fmt=npz&use_refined_object_poses=1",
  );
  assert.equal(
    retargetExportUrl("tok1", { format: "csv" }),
    "/api/export/tok1?fmt=csv",
  );
  assert.equal(
    r2rExportUrl("tok2", { format: "csv", useRefinedObjectPoses: true }),
    "/api/export/tok2?fmt=csv&csv_header=true&use_refined_object_poses=1",
  );
  assert.equal(
    r2rExportUrl("tok2", { format: "csv", useRefinedObjectPoses: false }),
    "/api/export/tok2?fmt=csv&csv_header=true&use_refined_object_poses=0",
  );
});

test("H2R and Batch forward hand_retarget_mode only for FRAX and accept npz batch format", async () => {
  const bodies: Record<string, unknown>[] = [];
  const makeFetcher = (kind: string): typeof fetch => async (url, init) => {
    const path = String(url);
    if (path.startsWith("/api/job/")) {
      return Response.json({
        id: "j1",
        kind,
        status: "done",
        result:
          kind === "retarget"
            ? {
                trajectory: { frames: [] },
                export_token: "exp1",
                num_frames: 4,
                hand_retarget_mode: "two_stage",
                execution_provenance: {},
              }
            : {
                written: ["a.npz"],
                errors: [],
                failures: [],
                format: "npz",
                download_name: "out.zip",
                artifact_path: "/tmp/out.zip",
              },
      });
    }
    bodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
    return Response.json({ job_id: "j1" });
  };

  await runH2rRetarget(
    {
      robot: "rp1",
      motion_token: "m1",
      reference: "smplx",
      backend: "frax",
      hand_retarget_mode: "two_stage",
    },
    { fetcher: makeFetcher("retarget") },
  );
  assert.equal(bodies[0]?.hand_retarget_mode, "two_stage");

  await runH2rRetarget(
    {
      robot: "rp1",
      motion_token: "m1",
      reference: "smplx",
      backend: "newton",
      hand_retarget_mode: "two_stage",
    },
    { fetcher: makeFetcher("retarget") },
  );
  assert.equal("hand_retarget_mode" in (bodies[1] ?? {}), false);

  await runHumanBatch(
    {
      robot: "rp1",
      entries: [{ source_path: "/motions/box.npz", reference: "smplx" }],
      reference: "smplx",
      backend: "frax",
      out_dir: "out",
      format: "npz",
      csv_header: true,
      foot_clamp_anti_penetration: false,
      hand_retarget_mode: "kp",
    },
    { fetcher: makeFetcher("batch"), pollIntervalMs: 0 },
  );
  assert.equal(bodies[2]?.hand_retarget_mode, "kp");
  assert.equal(bodies[2]?.format, "npz");

  await runHumanBatch(
    {
      robot: "rp1",
      entries: [{ source_path: "/motions/box.npz", reference: "smplx" }],
      reference: "smplx",
      backend: "newton",
      out_dir: "out",
      format: "npz",
      csv_header: true,
      foot_clamp_anti_penetration: false,
      hand_retarget_mode: "kp",
    },
    { fetcher: makeFetcher("batch"), pollIntervalMs: 0 },
  );
  assert.equal("hand_retarget_mode" in (bodies[3] ?? {}), false);
  assert.equal(bodies[3]?.format, "npz");
});

test("Flat requests preserve explicit repair opt-out and leave absent values unset", async () => {
  const bodies: Array<Record<string, unknown>> = [];
  function record(kind: string): typeof fetch {
    return async (_input, init) => {
      if (init?.body) {
        bodies.push(JSON.parse(String(init.body)));
        return Response.json({ job_id: "job" });
      }
      return Response.json({ id: "job", kind, status: "done", result: {} });
    };
  }
  const human = {
    robot: "rp1", motion_token: "m", reference: "smpl", backend: "frax" as const,
  };
  await runH2rRetarget(human, { fetcher: record("retarget") });
  await runH2rRetarget({ ...human, window_repair: false }, { fetcher: record("retarget") });
  await runR2rRetarget(
    { target: "rp1", source: "g1", sourceToken: "m", backend: "frax", windowRepair: false },
    { fetcher: record("r2r_retarget"), pollIntervalMs: 0 },
  );
  const flat = {
    backend: "frax" as const, entries: [], out_dir: "out", format: "csv" as const,
    csv_header: true, window_repair: false,
  };
  await runHumanBatch(
    { ...flat, robot: "rp1", reference: "smpl", foot_clamp_anti_penetration: false },
    { fetcher: record("batch"), pollIntervalMs: 0 },
  );
  await runR2rBatch(
    { ...flat, source: "g1", target: "rp1" },
    { fetcher: record("r2r_batch"), pollIntervalMs: 0 },
  );
  assert.equal(bodies.length, 5);
  assert.equal("window_repair" in bodies[0]!, false);
  for (const sent of bodies.slice(1)) assert.equal(sent.window_repair, false);
});
