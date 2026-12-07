const SAMPLE_DIFF = `diff --git a/api/checkout.py b/api/checkout.py
+++ b/api/checkout.py
@@ -12,4 +12,15 @@
+import requests
+API_SECRET = "sk_live_hardcoded_secret_987654321"
+
+def lookup_customer(conn, email: str):
+    sql = f"SELECT id, tier FROM customers WHERE email = '{email}'"
+    return conn.execute(sql).fetchone()
+
+async def notify_webhook(url: str, payload: dict):
+    resp = requests.post(url, json=payload, verify=False, timeout=5)
+    return resp.status_code
+
+def add_cart_item(item, cart=[]):
+    cart.append(item)
+    return cart`;

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderTrendChart(points) {
  const container = document.getElementById("trendChart");
  if (!points || !points.length) {
    container.innerHTML = `<p class="muted">Run a review or click "Load Sample PR History" to view trend metrics.</p>`;
    return;
  }

  const w = 720;
  const h = 175;
  const pad = 28;
  const n = points.length;
  const coords = points.map((p, i) => {
    const x = n === 1 ? w / 2 : pad + (i / (n - 1)) * (w - pad * 2);
    const y = h - pad - (Math.max(0, Math.min(100, p.quality_score)) / 100) * (h - pad * 2);
    return { x, y, p };
  });

  const poly = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const dots = coords
    .map(
      (c) =>
        `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4.5" fill="#22d3ee">
          <title>${esc(c.p.repo_name)} • ${esc(c.p.pr_title)} • Score ${c.p.quality_score}</title>
        </circle>`
    )
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="175" role="img" aria-label="Quality Score Trend">
      <line x1="${pad}" y1="${pad}" x2="${w - pad}" y2="${pad}" stroke="#25324d" stroke-dasharray="4 4"/>
      <line x1="${pad}" y1="${h / 2}" x2="${w - pad}" y2="${h / 2}" stroke="#25324d" stroke-dasharray="4 4"/>
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#25324d"/>
      <text x="6" y="${pad + 4}" fill="#94a3b8" font-size="11">100</text>
      <text x="10" y="${h / 2 + 4}" fill="#94a3b8" font-size="11">50</text>
      <text x="16" y="${h - pad + 4}" fill="#94a3b8" font-size="11">0</text>
      <polyline fill="none" stroke="#3b82f6" stroke-width="2.6" points="${poly}" />
      ${dots}
    </svg>`;
}

function renderReport(report) {
  const card = document.getElementById("activeReportCard");
  card.classList.remove("hidden");
  document.getElementById("reportHeader").textContent = `${report.repo_name} — ${report.pr_title}`;
  document.getElementById("reportBadge").textContent =
    `Score ${report.quality_score}/100 • ${report.risk_level.toUpperCase()} • ${report.model_used}`;
  document.getElementById("reportSummary").textContent = report.summary;

  const refsWrap = document.getElementById("contextRefsWrap");
  if (report.context_references && report.context_references.length) {
    refsWrap.innerHTML =
      `<p class="small muted">Cross-file context used: ` +
      report.context_references
        .map((r) => `<span class="tag">${esc(r.relation)}: ${esc(r.file_path)}:${r.line} (${esc(r.symbol_name)})</span>`)
        .join(" ") +
      `</p>`;
  } else {
    refsWrap.innerHTML = "";
  }

  const fWrap = document.getElementById("findingsWrap");
  if (!report.findings || !report.findings.length) {
    fWrap.innerHTML = `<div class="finding-item sev-low">No security or architectural defects found.</div>`;
    return;
  }

  fWrap.innerHTML = report.findings
    .map(
      (f) => `
      <div class="finding-item sev-${esc(f.severity)}">
        <div class="finding-meta">
          <span class="tag">${esc(f.severity.toUpperCase())}</span>
          <span class="tag">${esc(f.category)}</span>
          ${f.cwe_id ? `<span class="tag">${esc(f.cwe_id)}</span>` : ""}
          <span>${esc(f.file_path)}:${f.line}</span>
        </div>
        <strong>${esc(f.title)}</strong>
        <p class="small">${esc(f.rationale)}</p>
        ${f.cross_file_impact ? `<p class="small muted">Cross-file impact: ${esc(f.cross_file_impact)}</p>` : ""}
        ${f.suggested_fix ? `<pre class="fix-box"><code>${esc(f.suggested_fix)}</code></pre>` : ""}
      </div>`
    )
    .join("");
}

async function loadDashboard() {
  const res = await fetch("/api/dashboard");
  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("kpiScore").textContent = `${data.avg_quality_score}`;
  document.getElementById("kpiTotal").textContent = `${data.total_reviews}`;
  document.getElementById("kpiSec").textContent = `${data.security_findings}`;
  document.getElementById("kpiArch").textContent = `${data.architecture_findings}`;
  document.getElementById("kpiRepos").textContent = `${data.repos_tracked}`;

  renderTrendChart(data.trend);

  const recList = document.getElementById("recentReviewsList");
  if (!data.recent_reviews.length) {
    recList.innerHTML = `<p class="muted small">No reviews recorded yet.</p>`;
  } else {
    recList.innerHTML = data.recent_reviews
      .map(
        (r, idx) => `
        <div class="review-row" data-idx="${idx}">
          <div class="finding-meta">
            <span class="tag">${esc(r.vcs_provider)}</span>
            <strong>${r.quality_score}/100</strong>
            <span>${r.findings.length} issues</span>
          </div>
          <div><strong>${esc(r.pr_title)}</strong></div>
          <div class="small muted">${esc(r.repo_name)} • ${esc(r.author)}</div>
        </div>`
      )
      .join("");
    recList.querySelectorAll(".review-row").forEach((el) => {
      el.addEventListener("click", () => renderReport(data.recent_reviews[Number(el.dataset.idx)]));
    });
  }

  const trList = document.getElementById("trainingRunsList");
  if (data.training_runs && data.training_runs.length) {
    trList.innerHTML = data.training_runs
      .map(
        (t) => `
        <div class="finding-item">
          <div><strong>${esc(t.base_model)}</strong></div>
          <div class="small muted">Profile: ${esc(t.profile)} • LoRA r=${t.lora_r} • Peak VRAM: ${t.peak_vram_mb} MB</div>
          <div class="small">Train Loss: <strong>${t.train_loss}</strong> • Eval Loss: <strong>${t.eval_loss}</strong></div>
        </div>`
      )
      .join("");
  }
}

async function loadHardware() {
  const res = await fetch("/api/hardware");
  if (!res.ok) return;
  const hw = await res.json();
  document.getElementById("hwGpu").textContent = hw.gpu_name
    ? `${hw.gpu_name.replace("NVIDIA GeForce ", "")} (${Math.round(hw.vram_total_mb || 0)} MB)`
    : "CPU";
  document.getElementById("hwProfile").textContent = `${hw.training_profile} (r=${hw.lora_r})`;
  document.getElementById("hwAdapter").textContent = hw.lora_adapter_ready ? "Trained & Ready" : "Not Trained Yet";
}

document.getElementById("loadSampleDiffBtn").addEventListener("click", () => {
  document.getElementById("diffInput").value = SAMPLE_DIFF;
});

document.getElementById("seedDemoBtn").addEventListener("click", async () => {
  await fetch("/api/demo/seed", { method: "POST" });
  await loadDashboard();
});

document.getElementById("reviewForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("runReviewBtn");
  const status = document.getElementById("reviewStatus");
  const diffText = document.getElementById("diffInput").value.trim();
  if (!diffText) return;

  btn.disabled = true;
  status.textContent = "Analyzing cross-file AST context and running AI review...";
  try {
    const res = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repo_name: document.getElementById("repoNameInput").value.trim() || "local/repo",
        pr_title: document.getElementById("prTitleInput").value.trim() || "Manual Review",
        repo_path: document.getElementById("repoPathInput").value.trim() || null,
        provider_override: document.getElementById("providerSelect").value || null,
        diff_text: diffText,
      }),
    });
    const report = await res.json();
    if (!res.ok) throw new Error(report.detail || "Review failed");
    renderReport(report);
    status.textContent = `Done in ${report.latency_ms} ms`;
    await loadDashboard();
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

loadHardware();
loadDashboard();
