(() => {
  "use strict";

  const DEFAULT_DATASET_REPO = "HyperGAN/particle-sliders-forge-evidence";
  const params = new URLSearchParams(window.location.search);
  const DATASET_REPO = params.get("dataset") || DEFAULT_DATASET_REPO;
  const DATA_URL =
    params.get("data") ||
    `https://huggingface.co/datasets/${DATASET_REPO}/resolve/main/data/leaderboard.json`;

  const state = {
    payload: null,
    theme: localStorage.getItem("psf-theme") || "auto",
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function badgeHtml(text, cls) {
    return `<span class="badge ${cls}">${esc(text)}</span>`;
  }

  function verdictBadge(verdict) {
    const v = String(verdict || "UNMEASURED").toUpperCase();
    if (v === "PASS") return badgeHtml("PASS", "badge-pass");
    if (v === "FAIL") return badgeHtml("FAIL", "badge-fail");
    if (v === "BLOCKED") return badgeHtml("BLOCKED", "badge-warn");
    return badgeHtml(v, "badge-muted");
  }

  function upstreamBadge(status) {
    if (status === "stale_upstream") return badgeHtml("stale_upstream", "badge-warn");
    return badgeHtml("current", "badge-pass");
  }

  function capStatusBadge(status) {
    if (status === "active_isolated") return badgeHtml("active_isolated", "badge-pass");
    if (status === "diagnostic_only_blind_spot") return badgeHtml("diagnostic_only_blind_spot", "badge-warn");
    return badgeHtml(status || "uncovered", "badge-fail");
  }

  function ruleStatusBadge(status) {
    if (status === "shipped_default" || status === "confirmed" || status === "validated_target_seat") return badgeHtml(status, "badge-pass");
    if (status === "solver" || status === "candidate") return badgeHtml(status, "badge-info");
    if (status === "toy") return badgeHtml(status, "badge-purple");
    if (status === "rejected" || status === "retired") return badgeHtml(status, "badge-fail");
    return badgeHtml(status || "unknown", "badge-muted");
  }

  function fmtNum(val, digits = 4) {
    if (typeof val !== "number" || !Number.isFinite(val)) return "—";
    return val.toFixed(digits);
  }

  function fmtSigned(val, digits = 4) {
    if (typeof val !== "number" || !Number.isFinite(val)) return "n/a";
    return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}`;
  }

  function setStatus(message, isError = false, hidden = false) {
    const banner = $("status-banner");
    const msg = $("status-message");
    if (!banner || !msg) return;
    banner.classList.toggle("hidden", hidden);
    banner.classList.toggle("error", isError);
    const spinner = banner.querySelector(".spinner");
    if (spinner) spinner.classList.toggle("hidden", isError || hidden);
    msg.textContent = message;
  }

  function applyTheme(mode) {
    state.theme = mode;
    document.documentElement.setAttribute("data-theme", mode);
    localStorage.setItem("psf-theme", mode);
    const btn = $("btn-theme");
    if (btn) {
      const labels = { auto: "◐ Auto", dark: "☾ Dark", light: "☀ Light" };
      btn.textContent = labels[mode] || "◐ Auto";
    }
  }

  function populateSelect(el, values, defaultLabel) {
    if (!el) return;
    const prev = el.value;
    el.innerHTML = `<option value="">${esc(defaultLabel)}</option>` +
      values.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
    if (values.includes(prev)) el.value = prev;
  }

  function renderHeaderAndKpis(payload) {
    const defaults = payload.defaults || {};
    const pg = defaults.particlegan || {};
    const summ = payload.summary || {};
    const resettle = payload.resettlement || {};

    $("prov-stamp").textContent = defaults.default_stamp || "—";
    $("prov-engine").textContent = `particlegan==${pg.version || "?"} · ${pg.preset || "?"}`;
    $("prov-weights").textContent = `RAW · ema_decay=${pg.ema_decay === null ? "null" : pg.ema_decay}`;
    $("prov-core-sha").textContent = (payload.core_sha || "—").slice(0, 12);
    $("prov-updated").textContent = payload.generated_at || "—";

    const dsUrl = `https://huggingface.co/datasets/${payload.dataset_repo || DATASET_REPO}`;
    if ($("link-hf-dataset")) $("link-hf-dataset").href = dsUrl;
    if ($("footer-dataset-link")) {
      $("footer-dataset-link").href = dsUrl;
      $("footer-dataset-link").textContent = payload.dataset_repo || DATASET_REPO;
    }

    const freshCount = resettle.fresh_count ?? summ.fresh_readout_count ?? 0;
    const staleCount = resettle.stale_count ?? summ.stale_upstream_count ?? 0;
    $("prov-upstream-badges").innerHTML =
      badgeHtml(`${freshCount} current`, "badge-pass") +
      " " +
      badgeHtml(`${staleCount} stale_upstream`, staleCount > 0 ? "badge-warn" : "badge-muted");

    const caveats = payload.caveats || [];
    if (caveats.length) {
      $("caveat-list").innerHTML = caveats.map((c) => `<li>${esc(c)}</li>`).join("");
    }

    $("kpi-cohorts").textContent = `${summ.cohort_count ?? 0} / ${summ.leaderboard_rows ?? 0}`;
    $("kpi-cohorts-sub").textContent = `${summ.surface_count ?? 0} surface(s) · ${summ.readout_count ?? 0} readout(s)`;

    $("kpi-freshness").textContent = `${freshCount} fresh · ${staleCount} stale`;
    $("kpi-freshness-sub").textContent = `Pinned particlegan==${pg.version || "?"} (${pg.preset || "?"})`;

    $("kpi-capabilities").textContent = `${summ.active_suite_covered_count ?? 0}/${summ.capability_count ?? 0}`;
    $("kpi-capabilities-sub").textContent = `${summ.probe_count ?? 0} registered probes`;

    const blindCount = summ.active_suite_blind_spot_count ?? 0;
    $("kpi-blindspots").textContent = String(blindCount);
    $("kpi-blindspots-sub").textContent =
      blindCount === 0 ? "Zero active-suite blind spots" : "Explicitly tracked below";

    $("kpi-theories").textContent = `${summ.theory_count ?? 0} / ${summ.operational_rule_count ?? 0}`;
    $("kpi-receipts").textContent = String(summ.receipt_count ?? 0);

    // Populate filter dropdowns
    const boards = payload.boards || [];
    populateSelect(
      $("filter-lb-track"),
      [...new Set(boards.map((b) => b.track))].sort(),
      "All tracks"
    );
    populateSelect(
      $("filter-lb-modality"),
      [...new Set(boards.map((b) => b.modality))].sort(),
      "All modalities"
    );

    const capRows = (payload.capability_matrix && payload.capability_matrix.rows) || [];
    populateSelect(
      $("filter-cap-track"),
      [...new Set(capRows.map((r) => r.track))].sort(),
      "All tracks"
    );
    populateSelect(
      $("filter-cap-seat"),
      [...new Set(capRows.map((r) => r.seat))].sort(),
      "All seats"
    );
  }

  function renderResettlementAlert(payload) {
    const box = $("resettlement-alert");
    const stale = (payload.resettlement && payload.resettlement.stale_readouts) || [];
    if (!stale.length) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    const items = stale.map((s) => {
      const reasons = (s.reasons || []).map((r) => `<code>${esc(r)}</code>`).join(", ");
      const cmd = (s.recommended_command || []).join(" ");
      return `<li><strong>${esc(s.readout_id)}</strong> (<code>${esc(s.candidate_id)}</code> · ${esc(s.track)}): ${reasons}${cmd ? ` — Resettle: <code>${esc(cmd)}</code>` : ""}</li>`;
    }).join("");
    box.innerHTML = `<h3>Upstream Resettlement Queue (${stale.length} stale_upstream readout${stale.length === 1 ? "" : "s"})</h3><ul class="blindspots-list">${items}</ul>`;
  }

  function renderLeaderboards() {
    const payload = state.payload;
    if (!payload) return;
    const trackFilter = $("filter-lb-track").value;
    const modFilter = $("filter-lb-modality").value;
    const upFilter = $("filter-lb-upstream").value;
    const verdictFilter = $("filter-lb-verdict").value;
    const q = ($("filter-lb-search").value || "").trim().toLowerCase();

    const cards = [];
    for (const board of payload.boards || []) {
      if (trackFilter && board.track !== trackFilter) continue;
      if (modFilter && board.modality !== modFilter) continue;
      for (const block of board.cohorts || []) {
        const c = block.cohort || {};
        const filteredRows = (block.rows || []).filter((row) => {
          if (upFilter && row.upstream_status !== upFilter) return false;
          if (verdictFilter && row.verdict !== verdictFilter) return false;
          if (q) {
            const hay = [
              board.track, board.modality, c.product, c.model_rev, c.concept, c.judge_id,
              c.particlegan_release, row.candidate_id, row.control_id, row.readout_id,
              row.tuning_budget_disclosure, row.holdout_disclosure, (row.gpu_models || []).join(" "),
            ].join(" ").toLowerCase();
            if (!hay.includes(q)) return false;
          }
          return true;
        });
        if (!filteredRows.length) continue;

        const gpus = (block.gpu_models && block.gpu_models.length) ? block.gpu_models.join(", ") : "unknown";
        const rowsHtml = filteredRows.map((row) => {
          const pm = row.primary_metric;
          const ci = row.seed_pass_ci_95 || [];
          const ciTxt = ci.length === 2 ? `[${fmtNum(ci[0], 2)}, ${fmtNum(ci[1], 2)}]` : "—";
          const pmTxt = pm
            ? `<div><code>${esc(pm.name)}</code></div><div class="num">${fmtNum(pm.mean)} ± ${fmtNum(pm.sd)}</div>`
            : badgeHtml("UNMEASURED", "badge-muted");
          const deltaTxt = pm && pm.paired_delta_mean !== null && pm.paired_delta_mean !== undefined
            ? `<div class="num">${fmtSigned(pm.paired_delta_mean)}</div><span class="small-meta">p=${fmtNum(pm.sign_p, 3)}</span>`
            : `<span class="small-meta">n/a</span>`;
          const cost = row.cost_totals || {};
          const rowGpu = (row.gpu_models && row.gpu_models.length) ? row.gpu_models.join(", ") : gpus;
          return `
            <tr>
              <td><strong><code>${esc(row.candidate_id)}</code></strong><span class="small-meta">${esc(row.readout_id)} · ${esc(row.evidence_use)}</span></td>
              <td><code>${esc(row.control_id)}</code></td>
              <td>${verdictBadge(row.verdict)}</td>
              <td>${upstreamBadge(row.upstream_status)}</td>
              <td class="num">${esc(row.seeds_passed)}/${esc(row.seeds_total)}<span class="small-meta">CI ${esc(ciTxt)}</span></td>
              <td class="num">${esc(row.unmeasured_cases)}</td>
              <td>${pmTxt}</td>
              <td>${deltaTxt}</td>
              <td><code>${esc(rowGpu)}</code></td>
              <td><div>${esc(row.tuning_budget_disclosure || "undisclosed")}</div><span class="small-meta">${esc(row.holdout_disclosure || "undisclosed")}</span></td>
              <td class="num">$${fmtNum(cost.usd_spent || 0, 2)}<span class="small-meta">${fmtNum(cost.gpu_seconds || 0, 1)}s GPU · ${fmtNum(cost.wall_seconds || 0, 1)}s wall</span></td>
            </tr>
          `;
        }).join("");

        cards.push(`
          <article class="cohort-card">
            <div class="cohort-header">
              <div class="cohort-title">${esc(board.track)} / ${esc(board.modality)} · <code>${esc(c.concept)}</code></div>
              <div class="cohort-meta">
                ${badgeHtml(`PG ${c.particlegan_release}`, "badge-info")}
                ${badgeHtml(`GPU: ${gpus}`, "badge-purple")}
                ${badgeHtml(`Updates: ${c.budget_updates}`, "badge-muted")}
                ${badgeHtml(`Judge: ${c.judge_id}`, "badge-muted")}
                ${badgeHtml(`Denom: ${block.fixed_seed_denominator}`, "badge-muted")}
              </div>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Candidate</th>
                    <th>Control</th>
                    <th>Verdict</th>
                    <th>Upstream</th>
                    <th>Seeds (95% CI)</th>
                    <th>Unmeasured</th>
                    <th>Primary Metric</th>
                    <th>Paired Delta</th>
                    <th>GPU Cohort</th>
                    <th>Tuning &amp; Holdout</th>
                    <th>Cost</th>
                  </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
              </table>
            </div>
          </article>
        `);
      }
    }

    $("cohorts-container").innerHTML =
      cards.length ? cards.join("") : `<div class="empty-state">No cohort leaderboard rows match the active filters.</div>`;
  }

  function renderCapabilities() {
    const payload = state.payload;
    if (!payload) return;
    const matrix = payload.capability_matrix || {};
    const cov = matrix.coverage || {};
    const blindSpots = cov.active_suite_blind_spots || [];
    const capMap = Object.fromEntries((payload.capabilities || []).map((c) => [c.id, c]));

    const bsPanel = $("blindspots-panel");
    if (!blindSpots.length) {
      bsPanel.className = "blindspots-panel clean";
      bsPanel.innerHTML = "<h3>Active-Suite Blind Spots: 0</h3><p style='margin:0'>Every registered capability has at least one witness-verified active-suite isolator.</p>";
    } else {
      bsPanel.className = "blindspots-panel";
      const listHtml = blindSpots.map((cid) => {
        const meta = capMap[cid] || {};
        const per = (cov.per_capability && cov.per_capability[cid]) || {};
        const diag = (per.diagnostic_isolators || []).map((p) => `<code>${esc(p)}</code>`).join(", ") || "none";
        return `<li><strong><code>${esc(cid)}</code></strong> (${esc(meta.title || cid)} · seat <code>${esc(meta.seat || "?")}</code>) — status <code>${esc(per.status || "blind_spot")}</code>; diagnostic isolators: ${diag}</li>`;
      }).join("");
      bsPanel.innerHTML = `<h3>Explicit Active-Suite Blind Spots (${blindSpots.length})</h3><ul class="blindspots-list">${listHtml}</ul>`;
    }

    const trackF = $("filter-cap-track").value;
    const seatF = $("filter-cap-seat").value;
    const statusF = $("filter-cap-status").value;
    const q = ($("filter-cap-search").value || "").trim().toLowerCase();

    const rows = (matrix.rows || []).filter((r) => {
      if (trackF && r.track !== trackF) return false;
      if (seatF && r.seat !== seatF) return false;
      if (statusF && r.status !== statusF) return false;
      if (q) {
        const hay = [
          r.capability_id, r.title, r.track, r.seat, r.status,
          ...(r.active_isolators || []), ...(r.diagnostic_isolators || []),
          ...Object.keys(r.candidate_verdicts || {}),
        ].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    $("capabilities-tbody").innerHTML = rows.length
      ? rows.map((r) => {
          const act = (r.active_isolators || []).map((p) => `<code>${esc(p)}</code>`).join(" ") || "—";
          const diag = (r.diagnostic_isolators || []).map((p) => `<code>${esc(p)}</code>`).join(" ") || "—";
          const verdicts = Object.entries(r.candidate_verdicts || {});
          const candHtml = verdicts.length
            ? verdicts.map(([cid, v]) => `<div><code>${esc(cid)}</code> ${verdictBadge(v)}</div>`).join("")
            : badgeHtml("UNMEASURED", "badge-muted");
          return `
            <tr>
              <td><strong><code>${esc(r.capability_id)}</code></strong><span class="small-meta">${esc(r.title)}</span></td>
              <td><code>${esc(r.track)}</code><span class="small-meta">seat: ${esc(r.seat)}</span></td>
              <td>${capStatusBadge(r.status)}</td>
              <td>${act}</td>
              <td>${diag}</td>
              <td>${candHtml}</td>
            </tr>
          `;
        }).join("")
      : `<tr><td colspan="6" class="empty-state">No capabilities match the active filters.</td></tr>`;
  }

  function renderTheories() {
    const payload = state.payload;
    if (!payload) return;
    const kindF = $("filter-th-kind").value;
    const statusF = $("filter-th-status").value;
    const q = ($("filter-th-search").value || "").trim().toLowerCase();

    const cards = (payload.theories || []).filter((th) => {
      if (kindF && th.kind !== kindF) return false;
      const rules = th.operational_rules || [];
      if (statusF && !rules.some((r) => r.status === statusF)) return false;
      if (q) {
        const hay = [
          th.id, th.title, th.description, th.kind,
          ...(th.capabilities || []), ...(th.provenance || []),
          ...rules.map((r) => `${r.rule_id} ${r.seat} ${r.status} ${r.summary || ""}`),
        ].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    }).map((th) => {
      const caps = (th.capabilities || []).map((c) => badgeHtml(c, "badge-info")).join(" ");
      const prov = (th.provenance || []).map((p) => `<code>${esc(p)}</code>`).join(" ");
      const rules = (th.operational_rules || []).map((r) => `
        <div class="rule-item">
          <div style="display:flex;flex-wrap:wrap;gap:0.35rem;align-items:center;justify-content:space-between;">
            <strong><code>${esc(r.rule_id)}</code></strong>
            <span>${ruleStatusBadge(r.status)} ${badgeHtml(`${r.track} · ${r.seat}`, "badge-muted")}</span>
          </div>
          ${r.summary ? `<div style="margin-top:0.25rem">${esc(r.summary)}</div>` : ""}
          ${r.evidence_readouts && r.evidence_readouts.length ? `<div class="small-meta">Evidence: ${r.evidence_readouts.map((id) => `<code>${esc(id)}</code>`).join(" ")}</div>` : ""}
        </div>
      `).join("");

      return `
        <article class="theory-card">
          <div class="theory-head">
            <code>${esc(th.id)}</code>
            <div>
              ${badgeHtml(th.kind, "badge-purple")}
              ${th.open_empirical ? badgeHtml("open_empirical", "badge-warn") : ""}
            </div>
          </div>
          <h3 class="theory-title">${esc(th.title)}</h3>
          ${th.description ? `<p class="theory-desc">${esc(th.description)}</p>` : ""}
          ${caps ? `<div class="chip-row">${caps}</div>` : ""}
          ${rules ? `<div class="rules-list">${rules}</div>` : ""}
          ${prov ? `<div class="small-meta">Provenance: ${prov}</div>` : ""}
        </article>
      `;
    });

    $("theories-container").innerHTML =
      cards.length ? cards.join("") : `<div class="empty-state">No theories match the active filters.</div>`;
  }

  function renderDefaultsAndReceipts() {
    const payload = state.payload;
    if (!payload) return;
    const mods = (payload.defaults && payload.defaults.modality_defaults) || {};
    $("defaults-grid").innerHTML = Object.entries(mods).sort().map(([mod, entry]) => `
      <article class="default-card">
        <div class="default-mod">${esc(mod)}</div>
        <div style="margin:0.25rem 0"><code>${esc(entry.candidate_id)}</code></div>
        <div class="small-meta">track: <code>${esc(entry.track)}</code></div>
        <div class="small-meta">readout: ${entry.readout_id ? `<code>${esc(entry.readout_id)}</code>` : badgeHtml("UNMEASURED", "badge-muted")}</div>
      </article>
    `).join("");

    const receipts = payload.receipts || [];
    $("receipts-tbody").innerHTML = receipts.length
      ? receipts.map((r) => `
          <tr>
            <td><code>${esc(r.attempt_id)}</code><span class="small-meta">${esc(r.study_id)}</span></td>
            <td><code>${esc(r.candidate_id)}</code><span class="small-meta">vs ${esc(r.control_id)}</span></td>
            <td><code>${esc(r.track)}</code><span class="small-meta">${esc(r.stage)} · ${esc(r.evidence_use)}</span></td>
            <td>${verdictBadge(r.verdict)}</td>
            <td class="num">${r.primary_metric_name ? `${esc(r.primary_metric_name)}: ${fmtNum(r.primary_metric_value)}` : "—"}</td>
            <td><code>${esc(r.gpu_model || "unknown")}</code></td>
            <td><code>${esc(r.particlegan_version || "?")}:${esc(r.particlegan_preset || "?")}</code></td>
            <td class="num">$${fmtNum(r.usd_spent || 0, 2)}<span class="small-meta">${fmtNum(r.wall_seconds || 0, 2)}s</span></td>
          </tr>
        `).join("")
      : `<tr><td colspan="8" class="empty-state">No committed execution receipts recorded yet.</td></tr>`;
  }

  async function loadLeaderboard() {
    setStatus(`Loading ${DATA_URL} …`, false, false);
    try {
      const resp = await fetch(DATA_URL, { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      const payload = await resp.json();
      state.payload = payload;
      renderHeaderAndKpis(payload);
      renderResettlementAlert(payload);
      renderLeaderboards();
      renderCapabilities();
      renderTheories();
      renderDefaultsAndReceipts();
      setStatus("", false, true);
    } catch (err) {
      setStatus(`Failed to load leaderboard JSON from ${DATA_URL}: ${err.message}`, true, false);
    }
  }

  function wireEvents() {
    applyTheme(state.theme);
    $("btn-theme").addEventListener("click", () => {
      const order = ["auto", "dark", "light"];
      const next = order[(order.indexOf(state.theme) + 1) % order.length];
      applyTheme(next);
    });
    $("btn-refresh").addEventListener("click", loadLeaderboard);

    for (const id of ["filter-lb-track", "filter-lb-modality", "filter-lb-upstream", "filter-lb-verdict", "filter-lb-search"]) {
      $(id).addEventListener("input", renderLeaderboards);
      $(id).addEventListener("change", renderLeaderboards);
    }
    for (const id of ["filter-cap-track", "filter-cap-seat", "filter-cap-status", "filter-cap-search"]) {
      $(id).addEventListener("input", renderCapabilities);
      $(id).addEventListener("change", renderCapabilities);
    }
    for (const id of ["filter-th-kind", "filter-th-status", "filter-th-search"]) {
      $(id).addEventListener("input", renderTheories);
      $(id).addEventListener("change", renderTheories);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    loadLeaderboard();
  });
})();
