import express from "express";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import {
  CORNER_LABELS,
  buildSyntheticScene,
  encodeBoxMaskRgbaPng,
  estimateHomography,
  imageToPlane,
  isPointInPolygon,
  planeToImage,
  rectifyPlanarImage,
} from "./lib/spatialEngine.js";
import { WorkspaceError, createWorkspaceStore } from "./lib/workspaceStore.js";
import { generateForensicReportPdf } from "./lib/reportGenerator.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";
const SAFE_ID_RE = /^[A-Za-z0-9_.-]{1,128}$/;

function validateSafeId(raw, label = "identifier") {
  if (typeof raw !== "string" || !SAFE_ID_RE.test(raw) || raw.includes("..")) {
    throw new WorkspaceError(`Invalid ${label}.`, 400);
  }
  return raw;
}

const app = express();
app.use(express.json({ limit: "2mb" }));
app.use(express.static(path.join(__dirname, "public")));

const store = createWorkspaceStore();

function asyncRoute(fn) {
  return (req, res, next) => {
    Promise.resolve(fn(req, res, next)).catch(next);
  };
}

// ---------------------------------------------------------------------------
// Health & Case Listing
// ---------------------------------------------------------------------------

app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", mode: "workspace_s7" });
});

app.get("/api/cases", (_req, res) => {
  const cases = Array.from(store.cases.values()).map((c) => ({
    case_id: c.case_id,
    title: c.title,
    status: c.status,
    created_at: c.created_at,
  }));
  res.json({ cases });
});

// ---------------------------------------------------------------------------
// Phase S7 Persistent Workspace API
// ---------------------------------------------------------------------------

app.get(
  "/api/cases/:caseId/photos",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const photos = Array.from(c.photos.values()).map((p) => ({
      photo_id: p.photo_id,
      ref: p.ref,
      room: p.room,
      width: p.width,
      height: p.height,
      canonical_width: p.canonical_width,
      canonical_height: p.canonical_height,
      exif_orientation: p.exif_orientation,
      sha256: p.sha256,
      integrity_ok: p.integrity_ok,
      image_url: `/api/cases/${caseId}/photos/${p.photo_id}/image.png`,
    }));
    res.json({ photos });
  })
);

app.get(
  "/api/cases/:caseId/photos/:photoId/image.png",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const photoId = validateSafeId(req.params.photoId, "photo_id");
    const c = store.requireCase(caseId);
    const photo = c.photos.get(photoId);
    if (!photo) throw new WorkspaceError(`Photo '${photoId}' not found.`, 404);
    res.setHeader("Content-Type", "image/png");
    res.setHeader("Cache-Control", "no-store");
    res.send(photo.png_bytes);
  })
);

app.get(
  "/api/cases/:caseId/photos/:photoId/visual-context",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const photoId = validateSafeId(req.params.photoId, "photo_id");
    const c = store.requireCase(caseId);
    const photo = c.photos.get(photoId);
    if (!photo) throw new WorkspaceError(`Photo '${photoId}' not found.`, 404);

    const photoCands = c.candidates.filter((d) => d.photo_id === photoId).map(({ mask_png, ...rest }) => rest);
    res.json({
      case_id: caseId,
      photo_id: photoId,
      canonical_width: photo.canonical_width,
      canonical_height: photo.canonical_height,
      exif_orientation: photo.exif_orientation,
      photo_sha256: photo.sha256,
      confirmed_detections: photoCands.filter((d) => d.disposition === "confirmed"),
      unreviewed_detections: photoCands.filter((d) => d.disposition === "unreviewed"),
      dismissed_detections: photoCands.filter((d) => d.disposition === "dismissed"),
      eligible_evidence: c.evidence,
    });
  })
);

app.get(
  "/api/cases/:caseId/photos/:photoId/masks/:detFile",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const photoId = validateSafeId(req.params.photoId, "photo_id");
    const detFile = String(req.params.detFile || "");
    if (!detFile.endsWith(".png")) throw new WorkspaceError("Mask must end with .png", 400);
    const detRef = validateSafeId(detFile.slice(0, -4), "det_ref");
    const c = store.requireCase(caseId);
    const cand = c.candidates.find((d) => d.photo_id === photoId && d.ref === detRef);
    if (!cand || !cand.mask_png) throw new WorkspaceError(`Mask for '${detRef}' not found.`, 404);
    res.setHeader("Content-Type", "image/png");
    res.setHeader("Cache-Control", "no-store");
    res.send(cand.mask_png);
  })
);

app.get(
  "/api/cases/:caseId/planes",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const planes = Array.from(c.planes.values()).map((entry) => ({
      plane: entry.plane,
      revisions: entry.revisions,
    }));
    res.json({ planes });
  })
);

app.post(
  "/api/cases/:caseId/planes",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const result = store.createPlane(caseId, req.body || {}, req.body?.actor || "investigator");
    res.json(result);
  })
);

app.post(
  "/api/cases/:caseId/planes/:planeId/revisions/:revId/confirm",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const revId = validateSafeId(req.params.revId, "plane_revision_id");
    const rev = store.confirmPlaneRevision(caseId, revId);
    res.json({ revision: rev });
  })
);

app.get(
  "/api/cases/:caseId/calibrations",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const calibrations = Array.from(c.calibrations.values()).map((entry) => ({
      calibration: entry.calibration,
      revisions: entry.revisions.map((r) => ({
        revision: store.serializeCalRev(r),
        status: store.evaluateCalibrationStatus(c, r),
        control_points: r.control_points,
        checkpoints: r.checkpoints,
        rect_pixels_per_unit: r.rect_pixels_per_unit || 100.0,
        rectified_url: r.asset_id
          ? `/api/cases/${caseId}/assets/${r.asset_id}.png`
          : c.draft_rect_cache.has(r.calibration_revision_id)
            ? `/api/cases/${caseId}/calibrations/${r.calibration_revision_id}/draft-rectified.png`
            : null,
      })),
    }));
    res.json({ calibrations });
  })
);

app.post(
  "/api/cases/:caseId/calibrations/draft",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const result = store.createCalibrationDraft(caseId, req.body || {}, req.body?.actor || "investigator");
    res.json(result);
  })
);

app.get(
  "/api/cases/:caseId/calibrations/:calRevId/draft-rectified.png",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const calRevId = validateSafeId(req.params.calRevId, "calibration_revision_id");
    const c = store.requireCase(caseId);
    const buf = c.draft_rect_cache.get(calRevId);
    if (!buf) throw new WorkspaceError(`Draft rectified preview for '${calRevId}' not found.`, 404);
    res.setHeader("Content-Type", "image/png");
    res.setHeader("Cache-Control", "no-store");
    res.send(buf);
  })
);

app.post(
  "/api/cases/:caseId/calibrations/:calRevId/checkpoints",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const calRevId = validateSafeId(req.params.calRevId, "calibration_revision_id");
    const result = store.addCheckpointToDraft(caseId, calRevId, req.body || {});
    res.json(result);
  })
);

app.post(
  "/api/cases/:caseId/calibrations/:calRevId/confirm",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const calRevId = validateSafeId(req.params.calRevId, "calibration_revision_id");
    const result = store.confirmCalibrationRevision(caseId, calRevId, req.body || {}, req.body?.actor || "investigator");
    res.json(result);
  })
);

app.get(
  "/api/cases/:caseId/assets/:assetFile",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const assetFile = String(req.params.assetFile || "");
    if (!assetFile.endsWith(".png")) throw new WorkspaceError("Asset must end with .png", 400);
    const assetId = validateSafeId(assetFile.slice(0, -4), "asset_id");
    const c = store.requireCase(caseId);
    const asset = c.assets.get(assetId);
    if (!asset) throw new WorkspaceError(`Spatial asset '${assetId}' not found.`, 404);
    res.setHeader("Content-Type", "image/png");
    res.setHeader("Cache-Control", "no-store");
    res.send(asset.png_bytes);
  })
);

app.get(
  "/api/cases/:caseId/positions",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const positions = Array.from(c.positions.values()).map((entry) => ({
      position: entry.position,
      revisions: entry.revisions.map((r) => ({
        revision: r,
        status: store.evaluatePositionStatus(c, r),
      })),
    }));
    res.json({ positions });
  })
);

app.post(
  "/api/cases/:caseId/positions/suggest",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    res.json(store.suggestEvidencePosition(caseId, req.body || {}));
  })
);

app.post(
  "/api/cases/:caseId/positions/draft",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    res.json(store.createPositionDraft(caseId, req.body || {}, req.body?.actor || "investigator"));
  })
);

app.post(
  "/api/cases/:caseId/positions/off-plane",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const rev = store.markEvidenceOffPlane(caseId, req.body || {}, req.body?.actor || "investigator");
    res.json({ revision: rev });
  })
);

app.post(
  "/api/cases/:caseId/positions/:posRevId/confirm",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const posRevId = validateSafeId(req.params.posRevId, "position_revision_id");
    const rev = store.confirmPositionRevision(caseId, posRevId, req.body || {});
    res.json({ revision: rev });
  })
);

app.get(
  "/api/cases/:caseId/measurements",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const measurements = c.measurements.map((m) => {
      const pA = store.findPositionRevision(c, m.position_revision_id_a);
      const pB = store.findPositionRevision(c, m.position_revision_id_b);
      const isCurrent = Boolean(
        pA && pB && store.evaluatePositionStatus(c, pA.rev).is_current && store.evaluatePositionStatus(c, pB.rev).is_current
      );
      return {
        measurement: m,
        status: { is_current: isCurrent, reasons: isCurrent ? [] : ["upstream_position_superseded"] },
      };
    });
    res.json({ measurements });
  })
);

app.post(
  "/api/cases/:caseId/measurements",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    res.json(store.measurePositions(caseId, req.body || {}, req.body?.actor || "investigator"));
  })
);

app.post(
  "/api/cases/:caseId/export-selections",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const sel = store.selectExportPosition(caseId, req.body || {}, req.body?.actor || "investigator");
    res.json({ selection: sel });
  })
);

app.get(
  "/api/cases/:caseId/planes/:planeId/multiphoto",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const planeId = validateSafeId(req.params.planeId, "plane_id");
    res.json(store.getPlaneMultiphotoSummary(caseId, planeId));
  })
);

app.get(
  "/api/cases/:caseId/integrity",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    res.json({
      spatial: { ok: true, case_id: caseId, planes: c.planes.size, calibrations: c.calibrations.size },
      workspace: { ok: true, mode: "in_memory_nodejs" },
    });
  })
);

// ---------------------------------------------------------------------------
// Module 6 — Forensic PDF Report Generation API
// ---------------------------------------------------------------------------

app.get(
  "/api/cases/:caseId/reports",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const reports = c.reports.map((rpt) => ({
      case_id: c.case_id,
      report_id: rpt.report_id,
      title: rpt.title,
      current_revision_id: rpt.current_revision_id,
      created_by: rpt.created_by,
      created_at: rpt.created_at,
      updated_at: rpt.updated_at,
      revisions: rpt.revisions.map((rev) => ({
        report_revision_id: rev.report_revision_id,
        report_id: rev.report_id,
        revision_number: rev.revision_number,
        title: rev.title,
        page_count: rev.page_count,
        pdf_size_bytes: rev.pdf_size_bytes,
        pdf_sha256: rev.pdf_sha256,
        generated_by: rev.generated_by,
        generated_at: rev.generated_at,
        is_current_state: rev.state_version_at_generation === c.state_version,
        preview_url: `/api/cases/${caseId}/reports/${rev.report_revision_id}/pdf`,
        download_url: `/api/cases/${caseId}/reports/${rev.report_revision_id}/pdf?download=1`,
      })),
    }));
    res.json({ reports });
  })
);

app.post(
  "/api/cases/:caseId/reports/generate",
  asyncRoute(async (req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const c = store.requireCase(caseId);
    const body = req.body || {};
    const cfg = body.config && typeof body.config === "object" ? body.config : body;
    const actor = String(body.actor || c.investigator || "investigator");

    let rpt = null;
    if (body.report_id) {
      const rptId = validateSafeId(String(body.report_id), "report_id");
      rpt = c.reports.find((r) => r.report_id === rptId);
      if (!rpt) throw new WorkspaceError(`Report '${rptId}' not found.`, 404);
    } else {
      c.counters.report += 1;
      const rptId = `RPT${String(c.counters.report).padStart(3, "0")}`;
      const ts = new Date().toISOString();
      rpt = {
        report_id: rptId,
        case_id: caseId,
        title: body.title ? String(body.title) : `Forensic Investigation Report — ${c.title}`,
        current_revision_id: `${rptId}.R1`,
        created_by: actor,
        created_at: ts,
        updated_at: ts,
        revisions: [],
      };
      c.reports.push(rpt);
    }

    const revNum = rpt.revisions.length + 1;
    const rev = await generateForensicReportPdf(c, {
      reportId: rpt.report_id,
      revisionNumber: revNum,
      config: { ...cfg, include_disclosures_section: true },
      title: body.title ? String(body.title) : rpt.title,
      actor,
    });

    rpt.revisions.push(rev);
    rpt.current_revision_id = rev.report_revision_id;
    rpt.updated_at = rev.generated_at;

    res.json({
      report: {
        case_id: c.case_id,
        report_id: rpt.report_id,
        title: rpt.title,
        current_revision_id: rpt.current_revision_id,
      },
      revision: {
        report_revision_id: rev.report_revision_id,
        report_id: rev.report_id,
        revision_number: rev.revision_number,
        title: rev.title,
        page_count: rev.page_count,
        pdf_size_bytes: rev.pdf_size_bytes,
        pdf_sha256: rev.pdf_sha256,
        generated_by: rev.generated_by,
        generated_at: rev.generated_at,
        is_current_state: rev.state_version_at_generation === c.state_version,
        preview_url: `/api/cases/${caseId}/reports/${rev.report_revision_id}/pdf`,
        download_url: `/api/cases/${caseId}/reports/${rev.report_revision_id}/pdf?download=1`,
      },
    });
  })
);

app.get(
  "/api/cases/:caseId/reports/:revId/pdf",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const revId = validateSafeId(req.params.revId, "report_revision_id");
    const c = store.requireCase(caseId);
    let found = null;
    for (const rpt of c.reports) {
      const m = rpt.revisions.find((r) => r.report_revision_id === revId);
      if (m) {
        found = m;
        break;
      }
    }
    if (!found) throw new WorkspaceError(`Report revision '${revId}' not found.`, 404);
    const asAttachment = ["1", "true", "yes"].includes(String(req.query.download || "0").toLowerCase());
    res.setHeader("Content-Type", "application/pdf");
    res.setHeader("Content-Disposition", `${asAttachment ? "attachment" : "inline"}; filename="${found.report_revision_id}.pdf"`);
    res.setHeader("Cache-Control", "no-store");
    res.send(found.pdf_bytes);
  })
);

app.get(
  "/api/cases/:caseId/reports/:revId/integrity",
  asyncRoute((req, res) => {
    const caseId = validateSafeId(req.params.caseId, "case_id");
    const revId = validateSafeId(req.params.revId, "report_revision_id");
    const c = store.requireCase(caseId);
    let found = null;
    for (const rpt of c.reports) {
      const m = rpt.revisions.find((r) => r.report_revision_id === revId);
      if (m) {
        found = m;
        break;
      }
    }
    if (!found) throw new WorkspaceError(`Report revision '${revId}' not found.`, 404);
    res.json({
      ok: true,
      report_revision_id: found.report_revision_id,
      pdf_sha256: found.pdf_sha256,
      pdf_size_bytes: found.pdf_size_bytes,
      is_current_state: found.state_version_at_generation === c.state_version,
    });
  })
);

// ---------------------------------------------------------------------------
// Phase S2 Prototype Compatibility Routes
// ---------------------------------------------------------------------------

app.get("/api/demo-scene", (req, res) => {
  const exif = Number(req.query.exif_orientation) || 1;
  const scene = buildSyntheticScene({ exifOrientation: Math.min(8, Math.max(1, exif)) });
  store.prototypeScenes.set(scene.scene_id, scene);
  res.json({
    scene_id: scene.scene_id,
    draft_only: true,
    exif_orientation: scene.exif_orientation,
    canonical_width: scene.width,
    canonical_height: scene.height,
    source_sha256: scene.source_sha256,
    plane_width_m: scene.plane_width_m,
    plane_length_m: scene.plane_length_m,
    corners_uv: scene.corners_uv,
    suggested_corners: scene.corners_uv.map(([u, v], i) => ({ label: CORNER_LABELS[i], u, v })),
    image_url: `/api/scenes/${scene.scene_id}/image.png`,
    detections: scene.detections.map((d) => ({
      ...d,
      mask_url: `/api/scenes/${scene.scene_id}/masks/${d.det_id}.png`,
    })),
  });
});

app.get("/api/scenes/:sceneId/image.png", (req, res) => {
  const scene = store.prototypeScenes.get(req.params.sceneId);
  if (!scene) return res.status(404).json({ error: "Scene not found." });
  res.setHeader("Content-Type", "image/png");
  return res.send(scene.png_bytes);
});

app.get("/api/scenes/:sceneId/masks/:detFile", (req, res) => {
  const scene = store.prototypeScenes.get(req.params.sceneId);
  const detId = String(req.params.detFile || "").replace(/\.png$/, "");
  const det = scene?.detections.find((d) => d.det_id === detId);
  if (!det) return res.status(404).json({ error: "Mask not found." });
  const rgba = det.det_id === "d1" ? [230, 70, 70, 110] : [60, 170, 220, 110];
  res.setHeader("Content-Type", "image/png");
  return res.send(encodeBoxMaskRgbaPng(scene.width, scene.height, det.bbox_xyxy, rgba));
});

app.post(
  "/api/draft/calibrate",
  asyncRoute((req, res) => {
    const body = req.body || {};
    const scene = store.prototypeScenes.get(String(body.scene_id || ""));
    if (!scene) throw new WorkspaceError("Scene not found.", 404);
    const calState = String(body.calibration_state || "metric_calibrated");
    const pw = Number(body.plane_width ?? body.plane_width_m ?? 4.0);
    const pl = Number(body.plane_length ?? body.plane_length_m ?? 3.0);
    const corrs = body.correspondences || body.corners;
    const sol = estimateHomography(corrs, scene.width, scene.height, { calibrationState: calState });
    const rect = rectifyPlanarImage(scene.rgb, scene.width, scene.height, sol.H, pw, pl, 100.0);
    const calId = `cal_${crypto.randomBytes(5).toString("hex")}`;
    store.prototypeCalibrations.set(calId, { calId, scene, sol, rect, pw, pl });
    res.json({
      calibration_id: calId,
      scene_id: scene.scene_id,
      draft_only: true,
      calibration_state: calState,
      quality_state: sol.qualityState,
      diagnostics: sol.diagnostics,
      rect_width_px: rect.output_width,
      rect_height_px: rect.output_height,
      rect_pixels_per_unit: rect.effective_pixels_per_unit,
      rectified_url: `/api/calibrations/${calId}/rectified.png`,
      rectified_image_url: `/api/calibrations/${calId}/rectified.png`,
    });
  })
);

app.get("/api/calibrations/:calId/rectified.png", (req, res) => {
  const cal = store.prototypeCalibrations.get(req.params.calId);
  if (!cal) return res.status(404).json({ error: "Calibration not found." });
  res.setHeader("Content-Type", "image/png");
  return res.send(cal.rect.png_bytes);
});

app.post(
  "/api/draft/map-point",
  asyncRoute((req, res) => {
    const cal = store.prototypeCalibrations.get(String(req.body?.calibration_id || ""));
    if (!cal) throw new WorkspaceError("Calibration not found.", 404);
    const u = Number(req.body.u);
    const v = Number(req.body.v);
    const pt = imageToPlane(cal.sol.H, u, v);
    res.json({
      plane_x: pt.x,
      plane_y: pt.y,
      unit: cal.sol.unit,
      supported: isPointInPolygon(u, v, cal.sol.supportedPolygonPx),
    });
  })
);

app.post(
  "/api/draft/inverse-map-point",
  asyncRoute((req, res) => {
    const cal = store.prototypeCalibrations.get(String(req.body?.calibration_id || ""));
    if (!cal) throw new WorkspaceError("Calibration not found.", 404);
    const pt = planeToImage(cal.sol.Hinv, Number(req.body.plane_x), Number(req.body.plane_y));
    res.json({ u: pt.u, v: pt.v, supported: isPointInPolygon(pt.u, pt.v, cal.sol.supportedPolygonPx) });
  })
);

app.post(
  "/api/draft/measure",
  asyncRoute((req, res) => {
    const cal = store.prototypeCalibrations.get(String(req.body?.calibration_id || ""));
    if (!cal) throw new WorkspaceError("Calibration not found.", 404);
    const { p1, p2 } = req.body || {};
    const dx = Number(p2.plane_x) - Number(p1.plane_x);
    const dy = Number(p2.plane_y) - Number(p1.plane_y);
    res.json({ distance_m: Math.hypot(dx, dy), dx_m: dx, dy_m: dy, unit: "meters", draft_only: true });
  })
);

// Stub non-migrated API routes cleanly
app.all("/api/*", (_req, res) => {
  res.status(501).json({ error: "Not yet migrated" });
});

// Error handler
app.use((err, _req, res, _next) => {
  const status = err instanceof WorkspaceError ? err.status : 400;
  res.status(status).json({ error: err.message || "Internal spatial workspace error." });
});

app.listen(PORT, HOST, () => {
  console.log(`Crime Scene Spatial Mapping & Report Workspace listening on http://${HOST}:${PORT}`);
});
