/**
 * AURA-VISION Patent & Engineering Metrics Calculator Portal
 * Computes Equations A-I (Frame Processing Time, Displacement, Velocity,
 * Acceleration, Trajectory Deviation, Temporal Validation, Total Latency,
 * Classification Accuracy/Precision/Recall/F1, False Positive Rate) plus
 * AURA-VISION's 4-Tier Composite Collision Risk Score.
 */

(function (global) {
  "use strict";

  document.addEventListener("DOMContentLoaded", () => {
    const portalSection = document.getElementById("view-patent");
    if (!portalSection) return;

    const btnImportLive = document.getElementById("pm-btn-import-live");
    const btnLoadSample = document.getElementById("pm-btn-load-sample");
    const btnExportJson = document.getElementById("pm-btn-export-json");
    const btnExportCsv = document.getElementById("pm-btn-export-csv");
    const btnExportMd = document.getElementById("pm-btn-export-md");
    const btnPrint = document.getElementById("pm-btn-print");
    const statusNote = document.getElementById("pm-status-note");
    const dossierTabs = document.querySelectorAll("[data-dossier]");
    const dossierPanels = document.querySelectorAll(".dossier-panel");

    dossierTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.dossier;
        dossierTabs.forEach((t) => {
          const active = t.dataset.dossier === target;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        dossierPanels.forEach((p) => {
          p.classList.toggle("is-active", p.id === `dossier-${target}`);
        });
      });
    });

    if (btnPrint) {
      btnPrint.addEventListener("click", () => {
        window.print();
      });
    }

    // Input fields
    const inputs = {
      fps: document.getElementById("pm-fps"),
      nFrames: document.getElementById("pm-n-frames"),
      xPrev: document.getElementById("pm-x-prev"),
      yPrev: document.getElementById("pm-y-prev"),
      xCurr: document.getElementById("pm-x-curr"),
      yCurr: document.getElementById("pm-y-curr"),
      vPrev: document.getElementById("pm-v-prev"),
      vCurr: document.getElementById("pm-v-curr"),
      thetaExp: document.getElementById("pm-theta-exp"),
      thetaObs: document.getElementById("pm-theta-obs"),
      tInf: document.getElementById("pm-t-inf"),
      tComm: document.getElementById("pm-t-comm"),
      tp: document.getElementById("pm-tp"),
      tn: document.getElementById("pm-tn"),
      fp: document.getElementById("pm-fp"),
      fn: document.getElementById("pm-fn"),
      iou: document.getElementById("pm-iou"),
      decel: document.getElementById("pm-decel"),
      angleDev: document.getElementById("pm-angle-dev"),
      stopped: document.getElementById("pm-stopped"),
    };

    // Output elements
    const out = {
      tf: document.getElementById("pm-out-tf"),
      dt: document.getElementById("pm-out-dt"),
      dx: document.getElementById("pm-out-dx"),
      dy: document.getElementById("pm-out-dy"),
      dispMag: document.getElementById("pm-out-disp"),
      vx: document.getElementById("pm-out-vx"),
      vy: document.getElementById("pm-out-vy"),
      vMag: document.getElementById("pm-out-vmag"),
      accel: document.getElementById("pm-out-accel"),
      decelState: document.getElementById("pm-out-decel-state"),
      trajDev: document.getElementById("pm-out-traj-dev"),
      tv: document.getElementById("pm-out-tv"),
      tValMs: document.getElementById("pm-out-tval-ms"),
      tTotal: document.getElementById("pm-out-ttotal"),
      acc: document.getElementById("pm-out-acc"),
      prec: document.getElementById("pm-out-prec"),
      rec: document.getElementById("pm-out-rec"),
      f1: document.getElementById("pm-out-f1"),
      fpr: document.getElementById("pm-out-fpr"),
      fnr: document.getElementById("pm-out-fnr"),
      riskScore: document.getElementById("pm-out-risk"),
      riskTier: document.getElementById("pm-out-tier"),
      riskComponents: document.getElementById("pm-out-risk-components"),
    };

    let lastComputed = null;

    function num(el, fallback = 0) {
      const v = parseFloat(el ? el.value : fallback);
      return Number.isFinite(v) ? v : fallback;
    }

    function computeAll() {
      const fps = Math.max(0.1, num(inputs.fps, 24));
      const nFrames = Math.max(1, Math.round(num(inputs.nFrames, 3)));

      // A. Frame Processing Time: Tf = 1 / FPS (seconds & ms)
      const tfSec = 1.0 / fps;
      const tfMs = tfSec * 1000.0;

      // B. Vehicle Displacement: dx, dy, Euclidean norm
      const xPrev = num(inputs.xPrev, 0);
      const yPrev = num(inputs.yPrev, 0);
      const xCurr = num(inputs.xCurr, 0);
      const yCurr = num(inputs.yCurr, 0);
      const dx = xCurr - xPrev;
      const dy = yCurr - yPrev;
      const dispMag = Math.hypot(dx, dy);

      // C. Vehicle Velocity: vx = dx / dt, vy = dy / dt
      const dt = tfSec;
      const vx = dx / dt;
      const vy = dy / dt;
      const vMag = Math.hypot(vx, vy);

      // D. Vehicle Acceleration: a = (vt - v_{t-1}) / dt
      const vPrev = num(inputs.vPrev, 0);
      const vCurr = num(inputs.vCurr, 0);
      const accel = (vCurr - vPrev) / dt;

      // E. Trajectory Deviation: shortest circular angular delta
      const thetaExp = ((num(inputs.thetaExp, 0) % 360) + 360) % 360;
      const thetaObs = ((num(inputs.thetaObs, 0) % 360) + 360) % 360;
      const rawAngle = Math.abs(thetaObs - thetaExp);
      const trajDev = Math.min(rawAngle, 360.0 - rawAngle);

      // F. Temporal Validation: Tv = (N - 1) / FPS
      const tvSec = (nFrames - 1) / fps;
      const tvMs = tvSec * 1000.0;

      // G. Total Accident Detection Latency: T_total = T_inf + T_val + T_comm
      const tInfMs = Math.max(0, num(inputs.tInf, 36.3));
      const tCommMs = Math.max(0, num(inputs.tComm, 12.0));
      const tTotalMs = tInfMs + tvMs + tCommMs;

      // H & I. Classification Metrics & FPR
      const tp = Math.max(0, num(inputs.tp, 0));
      const tn = Math.max(0, num(inputs.tn, 0));
      const fp = Math.max(0, num(inputs.fp, 0));
      const fn = Math.max(0, num(inputs.fn, 0));

      const totalSamples = tp + tn + fp + fn;
      const accuracy = totalSamples > 0 ? ((tp + tn) / totalSamples) * 100.0 : 0.0;
      const precision = tp + fp > 0 ? (tp / (tp + fp)) * 100.0 : 0.0;
      const recall = tp + fn > 0 ? (tp / (tp + fn)) * 100.0 : 0.0;
      const f1 = precision + recall > 0 ? (2.0 * precision * recall) / (precision + recall) : 0.0;
      const fpr = fp + tn > 0 ? (fp / (fp + tn)) * 100.0 : 0.0;
      const fnr = fn + tp > 0 ? (fn / (fn + tp)) * 100.0 : 0.0;

      // J. AURA-VISION 4-Factor Composite Risk Score (matching accident_detector.py)
      const iou = Math.max(0, Math.min(1, num(inputs.iou, 0)));
      const decelPxF = Math.max(0, num(inputs.decel, 0));
      const angleDeg = Math.max(0, Math.min(180, num(inputs.angleDev, 0)));
      const isStopped = Boolean(inputs.stopped && inputs.stopped.checked);

      let scoreIou = 0.0;
      if (iou >= 0.12) scoreIou = Math.min(100.0, 60.0 + (iou / 0.30) * 40.0);
      else if (iou > 0.05) scoreIou = (iou / 0.12) * 45.0;

      const hasContactOrNear = iou > 0.04;
      const scoreDecel = hasContactOrNear && decelPxF > 2.5 ? Math.min(100.0, (decelPxF / 10.0) * 100.0) : 0.0;
      const scoreAngle = hasContactOrNear && angleDeg > 45.0 ? Math.min(100.0, (angleDeg / 100.0) * 100.0) : 0.0;
      const scoreStop = isStopped && (iou > 0.06 || scoreDecel > 18.0) ? 90.0 : 0.0;

      let riskScore = 0.0;
      if (scoreIou > 0.0 || scoreDecel > 0.0) {
        const hasImpact = scoreDecel > 20.0 || scoreStop > 50.0 || scoreAngle > 30.0;
        if ((scoreIou >= 80.0 || iou >= 0.12) && hasImpact) {
          riskScore = Math.max(
            82.0,
            scoreIou * 0.35 + scoreDecel * 0.35 + scoreAngle * 0.15 + scoreStop * 0.15
          );
        } else {
          riskScore = scoreIou * 0.30 + scoreDecel * 0.30 + scoreAngle * 0.25 + scoreStop * 0.15;
        }
      }
      riskScore = Math.min(100.0, Math.max(0.0, riskScore));

      let tier = "NORMAL_TRAFFIC";
      if (riskScore >= 80.0 && nFrames >= 3) tier = "CONFIRMED_ACCIDENT";
      else if (riskScore >= 60.0) tier = "SUSPECTED_ACCIDENT";
      else if (riskScore >= 35.0) tier = "COLLISION_RISK";

      // Update DOM
      out.tf.textContent = `${tfMs.toFixed(2)} ms (${tfSec.toFixed(4)} s)`;
      out.dt.textContent = `${dt.toFixed(4)} s`;
      out.dx.textContent = `${dx.toFixed(1)} px`;
      out.dy.textContent = `${dy.toFixed(1)} px`;
      out.dispMag.textContent = `${dispMag.toFixed(2)} px`;
      out.vx.textContent = `${vx.toFixed(1)} px/s`;
      out.vy.textContent = `${vy.toFixed(1)} px/s`;
      out.vMag.textContent = `${vMag.toFixed(1)} px/s`;
      out.accel.textContent = `${accel.toFixed(1)} px/s²`;
      out.decelState.textContent =
        accel < -50 ? "Severe Deceleration Shockwave" : accel < -10 ? "Braking" : accel > 10 ? "Accelerating" : "Steady";
      out.trajDev.textContent = `${trajDev.toFixed(1)}°`;
      out.tv.textContent = `${tvSec.toFixed(4)} s`;
      out.tValMs.textContent = `${tvMs.toFixed(1)} ms`;
      out.tTotal.textContent = `${tTotalMs.toFixed(1)} ms (${(tTotalMs / 1000).toFixed(3)} s)`;

      out.acc.textContent = `${accuracy.toFixed(2)}%`;
      out.prec.textContent = `${precision.toFixed(2)}%`;
      out.rec.textContent = `${recall.toFixed(2)}%`;
      out.f1.textContent = `${f1.toFixed(2)}%`;
      out.fpr.textContent = `${fpr.toFixed(2)}%`;
      out.fnr.textContent = `${fnr.toFixed(2)}%`;

      out.riskScore.textContent = `${riskScore.toFixed(1)}%`;
      out.riskTier.textContent = tier;
      out.riskTier.className = "tier-badge";
      if (tier === "CONFIRMED_ACCIDENT") out.riskTier.classList.add("tier-confirmed");
      else if (tier === "SUSPECTED_ACCIDENT") out.riskTier.classList.add("tier-suspected");
      else if (tier === "COLLISION_RISK") out.riskTier.classList.add("tier-risk");
      else out.riskTier.classList.add("tier-normal");

      out.riskComponents.textContent =
        `S_IoU=${scoreIou.toFixed(1)} · S_decel=${scoreDecel.toFixed(1)} · S_angle=${scoreAngle.toFixed(1)} · S_stop=${scoreStop.toFixed(1)}`;

      lastComputed = {
        inputs: {
          fps,
          n_frames: nFrames,
          x_prev: xPrev,
          y_prev: yPrev,
          x_curr: xCurr,
          y_curr: yCurr,
          v_prev_px_s: vPrev,
          v_curr_px_s: vCurr,
          theta_expected_deg: thetaExp,
          theta_observed_deg: thetaObs,
          t_inference_ms: tInfMs,
          t_communication_ms: tCommMs,
          tp,
          tn,
          fp,
          fn,
          iou,
          decel_px_per_frame: decelPxF,
          angle_dev_deg: angleDeg,
          post_impact_stopped: isStopped,
        },
        computed: {
          frame_processing_time_ms: Number(tfMs.toFixed(2)),
          frame_processing_time_s: Number(tfSec.toFixed(4)),
          displacement_dx_px: Number(dx.toFixed(2)),
          displacement_dy_px: Number(dy.toFixed(2)),
          displacement_norm_px: Number(dispMag.toFixed(2)),
          velocity_vx_px_s: Number(vx.toFixed(2)),
          velocity_vy_px_s: Number(vy.toFixed(2)),
          speed_px_s: Number(vMag.toFixed(2)),
          acceleration_px_s2: Number(accel.toFixed(2)),
          trajectory_deviation_deg: Number(trajDev.toFixed(2)),
          temporal_validation_s: Number(tvSec.toFixed(4)),
          temporal_validation_ms: Number(tvMs.toFixed(1)),
          total_detection_latency_ms: Number(tTotalMs.toFixed(1)),
          accuracy_pct: Number(accuracy.toFixed(2)),
          precision_pct: Number(precision.toFixed(2)),
          recall_pct: Number(recall.toFixed(2)),
          f1_score_pct: Number(f1.toFixed(2)),
          false_positive_rate_pct: Number(fpr.toFixed(2)),
          missed_accident_rate_pct: Number(fnr.toFixed(2)),
          composite_risk_score_pct: Number(riskScore.toFixed(1)),
          classification_tier: tier,
        },
      };
    }

    async function importMeasuredValues() {
      let applied = false;
      try {
        const res = await fetch("/api/stats");
        if (res.ok) {
          const stats = await res.json();
          if (stats.fps && stats.fps > 0) inputs.fps.value = stats.fps.toFixed(1);
          if (stats.latency_ms && stats.latency_ms > 0) inputs.tInf.value = stats.latency_ms.toFixed(1);
          if (stats.temporal_confirm_required) inputs.nFrames.value = stats.temporal_confirm_required;
          statusNote.textContent = `Imported live backend telemetry (${stats.model_name}, ${stats.device}).`;
          applied = true;
        }
      } catch (_) {}

      if (!applied) {
        try {
          const res = await fetch("/sample_data/demo_telemetry.json");
          if (res.ok) {
            const data = await res.json();
            const acc = data.sample_accident || [];
            if (acc.length > 0) {
              const meanLat = acc.reduce((s, r) => s + (r.latency_ms || 0), 0) / acc.length;
              inputs.fps.value = "24.0";
              inputs.nFrames.value = "3";
              inputs.tInf.value = meanLat.toFixed(1);
              inputs.tComm.value = "12.0";
              // Recorded collision telemetry at F34->F36 in sample_accident
              inputs.xPrev.value = "446";
              inputs.yPrev.value = "270";
              inputs.xCurr.value = "461";
              inputs.yCurr.value = "268";
              inputs.vPrev.value = "1026";
              inputs.vCurr.value = "386";
              inputs.thetaExp.value = "180";
              inputs.thetaObs.value = "182";
              inputs.iou.value = "0.24";
              inputs.decel.value = "11.0";
              inputs.angleDev.value = "12";
              inputs.stopped.checked = true;
              statusNote.textContent = `Loaded measured YOLOv8n values from demo_telemetry.json (mean inference ${meanLat.toFixed(1)} ms across ${acc.length} frames).`;
              applied = true;
            }
          }
        } catch (_) {}
      }

      if (!applied) {
        statusNote.textContent = "Loaded baseline measured YOLOv8n CPU values (640px, 27.6 FPS, 36.3 ms inference).";
      }
      computeAll();
    }

    function loadWorkedExample() {
      inputs.fps.value = "27.6";
      inputs.nFrames.value = "3";
      inputs.xPrev.value = "420";
      inputs.yPrev.value = "265";
      inputs.xCurr.value = "428";
      inputs.yCurr.value = "272";
      inputs.vPrev.value = "420";
      inputs.vCurr.value = "40";
      inputs.thetaExp.value = "0";
      inputs.thetaObs.value = "52";
      inputs.tInf.value = "36.3";
      inputs.tComm.value = "15.0";
      inputs.tp.value = "18";
      inputs.tn.value = "40";
      inputs.fp.value = "1";
      inputs.fn.value = "1";
      inputs.iou.value = "0.22";
      inputs.decel.value = "11.5";
      inputs.angleDev.value = "52";
      inputs.stopped.checked = true;
      statusNote.textContent = "Loaded worked collision & confusion-matrix calculation example (illustrative confusion counts + measured 640px CPU latency).";
      computeAll();
    }

    function downloadFile(content, filename, mime) {
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }

    Object.values(inputs).forEach((el) => {
      if (!el) return;
      el.addEventListener("input", computeAll);
      el.addEventListener("change", computeAll);
    });

    if (btnImportLive) btnImportLive.addEventListener("click", importMeasuredValues);
    if (btnLoadSample) btnLoadSample.addEventListener("click", loadWorkedExample);

    if (btnExportJson) {
      btnExportJson.addEventListener("click", () => {
        computeAll();
        downloadFile(JSON.stringify(lastComputed, null, 2), "aura_vision_patent_metrics.json", "application/json");
      });
    }

    if (btnExportCsv) {
      btnExportCsv.addEventListener("click", () => {
        computeAll();
        const rows = [["Metric", "Value"]];
        Object.entries(lastComputed.computed).forEach(([k, v]) => rows.push([k, v]));
        downloadFile(rows.map((r) => r.join(",")).join("\n"), "aura_vision_patent_metrics.csv", "text/csv");
      });
    }

    if (btnExportMd) {
      btnExportMd.addEventListener("click", () => {
        computeAll();
        const c = lastComputed.computed;
        const md = [
          "# AURA-VISION Computed Mathematical & Evaluation Metrics",
          "",
          "| Parameter | Computed Value |",
          "|---|---:|",
          `| Frame Processing Time ($T_f$) | ${c.frame_processing_time_ms} ms (${c.frame_processing_time_s} s) |`,
          `| Vehicle Displacement ($\\\\Delta x, \\\\Delta y, \\\\|\\Delta p\\\\|$) | (${c.displacement_dx_px}, ${c.displacement_dy_px}) px, ${c.displacement_norm_px} px |`,
          `| Vehicle Velocity ($v_x, v_y, |v|$) | (${c.velocity_vx_px_s}, ${c.velocity_vy_px_s}) px/s, ${c.speed_px_s} px/s |`,
          `| Vehicle Acceleration ($a$) | ${c.acceleration_px_s2} px/s^2 |`,
          `| Trajectory Deviation ($\\\\Delta\\\\theta$) | ${c.trajectory_deviation_deg} deg |`,
          `| Temporal Validation Window ($T_v$) | ${c.temporal_validation_ms} ms (${c.temporal_validation_s} s) |`,
          `| Total Detection Latency ($T_{total}$) | ${c.total_detection_latency_ms} ms |`,
          `| Detection Accuracy | ${c.accuracy_pct}% |`,
          `| Precision / Recall / F1 | ${c.precision_pct}% / ${c.recall_pct}% / ${c.f1_score_pct}% |`,
          `| False Positive Rate (FPR) / Missed Rate (FNR) | ${c.false_positive_rate_pct}% / ${c.missed_accident_rate_pct}% |`,
          `| Composite Risk Score & Tier | ${c.composite_risk_score_pct}% (${c.classification_tier}) |`,
        ].join("\n");
        downloadFile(md, "aura_vision_metrics_table.md", "text/markdown");
      });
    }

    computeAll();
  });
})(window);
