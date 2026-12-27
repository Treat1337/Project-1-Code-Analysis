// -------------------------------------------------------------------------
    // Application State
    // -------------------------------------------------------------------------
    const API_BASE = (window.location.protocol === "file:" || !window.location.origin || window.location.origin === "null")
      ? "http://127.0.0.1:8000"
      : "";
    const AUTH_API_BASE = window.AUTH_API_BASE || "http://127.0.0.1:8080";
    const state = {
      problems: [],
      currentProblemId: "p00001",
      problemDetail: null,
      activeLeftTab: "description",
      activeConsoleTab: "testcase",
      activeCaseIndex: 0,
      cases: [],
      code: "",
      language: "C++",
      lastRunResult: null,
      aiLoading: false,
      aiMode: "",
      aiReport: null,
      aiFeedback: "",
      aiError: "",
      aiErrorKey: "",
      aiCache: {},
      aiAbortController: null,
      aiRequestSeq: 0,
      user: null,
      csrfToken: "",
      historyPage: 1,
      historyLimit: 10,
      historyTotal: 0,
      historyItems: [],
      lastSubmissionAnalysis: null,
      problemStatuses: {},
      drawerStatusFilter: "all",
      drawerSort: "id_asc",
      drawerPage: 1,
      drawerPageSize: 50,
      errorLabelSettings: {
        show_error_labels: true,
        only_with_line_evidence: false,
      },
      labeledErrorStats: null,
    };

    // Clean default C++ starter template (C++ only)
    const starterTemplates = {
      "C++": `#include <bits/stdc++.h>
using namespace std;

int main() {
    
    return 0;
}
`,
    };
    window.state = state;
    window.starterTemplates = starterTemplates;

    // DOM Elements
    const leftPane = document.getElementById("leftPane");
    const rightPane = document.getElementById("rightPane");
    const editorPane = document.getElementById("editorPane");
    const consolePane = document.getElementById("consolePane");
    const codeEditor = document.getElementById("codeEditor");
    const codeHighlight = document.getElementById("codeHighlight");
    const codeHighlightContent = document.getElementById("codeHighlightContent");
    const activeLineIndicator = document.getElementById("activeLineIndicator");
    const editorWorkspace = document.getElementById("editorWorkspace");
    const lineNumbers = document.getElementById("lineNumbers");
    const langSelect = document.getElementById("langSelect");
    const leftBody = document.getElementById("leftBody");
    const consoleBody = document.getElementById("consoleBody");
    const topProblemId = document.getElementById("topProblemId");
    const topProblemTitle = document.getElementById("topProblemTitle");
    const drawerBackdrop = document.getElementById("drawerBackdrop");
    const drawerList = document.getElementById("drawerList");
    const drawerSearch = document.getElementById("drawerSearch");
    const aiBadgeContainer = document.getElementById("aiBadgeContainer");

    // -------------------------------------------------------------------------
    // Markdown & String Utilities
    // -------------------------------------------------------------------------
    function escapeHtml(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
    }

    function renderMarkdown(text) {
      if (!text) return "";
      if (window.marked && typeof window.marked.parse === "function") {
        try {
          return window.marked.parse(text);
        } catch (e) {
          console.warn("marked.parse error, using fallback", e);
        }
      }
      let html = escapeHtml(text);
      html = html.replace(/^### (.*$)/gim, "<h3>$1</h3>");
      html = html.replace(/^## (.*$)/gim, "<h2>$1</h2>");
      html = html.replace(/^# (.*$)/gim, "<h1>$1</h1>");
      html = html.replace(/\*\*(.*?)\*\*/gim, "<strong>$1</strong>");
      html = html.replace(/\*(.*?)\*/gim, "<em>$1</em>");
      html = html.replace(/```([a-z0-9]*)\n([\s\S]*?)```/gim, "<pre><code>$2</code></pre>");
      html = html.replace(/`([^`]+)`/gim, "<code>$1</code>");
      html = html.replace(/^\- (.*$)/gim, "<ul><li>$1</li></ul>");
      html = html.replace(/\n\n/gim, "<br><br>");
      return html;
    }

    // -------------------------------------------------------------------------
    // Problem Loading & Rendering
    // -------------------------------------------------------------------------
    async function loadProblemList(attempt = 0) {
      try {
        const res = await fetch(`${API_BASE}/api/problems`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        state.problems = data.problems || [];
        renderDrawerList();

        // Check URL query param or default to p00001
        const urlParams = new URLSearchParams(window.location.search);
        const queryPid = urlParams.get("problem");
        const initialPid = (queryPid && state.problems.some((p) => p.problem_id === queryPid))
          ? queryPid
          : (state.problems[0]?.problem_id || "p00001");

        loadProblem(initialPid);
      } catch (err) {
        if (attempt < 2) {
          setTimeout(() => loadProblemList(attempt + 1), 600 * (attempt + 1));
          return;
        }
        console.error("Failed to load problem list:", err);
        leftBody.innerHTML = `<div class="result-card error"><strong>${escapeHtml(window.i18n.t("problem.loadError"))}</strong><p>${escapeHtml(err.message)}</p></div>`;
      }
    }

    function cancelPendingAiRequest() {
      if (state.aiAbortController) {
        try { state.aiAbortController.abort(); } catch (_) {}
        state.aiAbortController = null;
      }
      state.aiRequestSeq += 1;
      state.aiLoading = false;
      const aiBtn = document.getElementById("btnAiAnalysis");
      if (aiBtn) aiBtn.disabled = false;
    }

    async function loadProblem(problemId) {
      cancelPendingAiRequest();
      resetProblemTimer(problemId);
      state.currentProblemId = problemId;
      topProblemId.textContent = problemId;
      topProblemTitle.textContent = window.i18n.t("common.loading");
      const topProblemLimits = document.getElementById("topProblemLimits");
      if (topProblemLimits) topProblemLimits.textContent = "";
      leftBody.innerHTML = `<div style="padding: 20px;"><div class="spinner"></div> ${escapeHtml(window.i18n.t("problem.loading", { id: problemId }))}</div>`;

      // Update URL
      const url = new URL(window.location);
      url.searchParams.set("problem", problemId);
      window.history.replaceState({}, "", url);

      try {
        const res = await fetch(`${API_BASE}/api/problem/${problemId}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const detail = await res.json();
        state.problemDetail = detail;

        topProblemTitle.textContent = detail.title || problemId;
        if (topProblemLimits) {
          const tlDisp = detail.time_limit_display || (detail.time_limit_ms ? `${detail.time_limit_ms / 1000}s` : "");
          const mlDisp = detail.memory_limit_display || (detail.memory_limit_kb ? `${Math.round(detail.memory_limit_kb / 1024)}MB` : "");
          topProblemLimits.textContent = (tlDisp && mlDisp)
            ? `Time Limit: ${tlDisp} | Memory Limit: ${mlDisp}`
            : "";
        }

        // Populate test cases (max 3 displayed for Dataset/TestCase, no fake cases)
        state.testCaseError = detail.test_case_error || "";
        if (detail.test_cases && detail.test_cases.length > 0) {
          const displayCases = detail.test_case_source === "testcase"
            ? detail.test_cases.slice(0, 3)
            : detail.test_cases;
          state.cases = displayCases.map((c, i) => ({
            name: c.name || window.i18n.t("testcase.customCaseName", { n: i + 1 }),
            generatedName: !c.name,
            stdin: c.stdin || "",
            expected_stdout: c.expected_stdout || "",
          }));
        } else {
          state.cases = [];
        }
        state.activeCaseIndex = 0;

        // Reset starter template if editor is empty or unchanged
        state.code = starterTemplates[state.language] || "";
        codeEditor.value = state.code;
        updateEditor();

        // Reset execution results & AI feedback
        state.lastRunResult = null;
        state.lastSubmissionAnalysis = null;
        state.aiMode = "";
        state.aiReport = null;
        state.aiFeedback = "";
        state.aiError = "";
        state.aiErrorKey = "";
        aiBadgeContainer.innerHTML = "";

        renderLeftPane();
        renderConsole();
        renderDrawerList();
      } catch (err) {
        topProblemTitle.textContent = window.i18n.t("problem.loadError");
        leftBody.innerHTML = `<div class="result-card error"><strong>${escapeHtml(window.i18n.t("problem.detailLoadError", { id: problemId }))}</strong><p>${escapeHtml(err.message)}</p></div>`;
      }
    }

    // Render Left Pane (Description vs Solutions)
    function renderLeftPane() {
      const t = window.i18n.t;
      if (state.activeLeftTab === "description") {
        if (!state.problemDetail) return;
        leftBody.innerHTML = state.problemDetail.html || `<p>${escapeHtml(state.problemDetail.plain_text || "")}</p>`;
      } else if (state.activeLeftTab === "solutions") {
        const sol = state.problemDetail?.accepted_solution;
        if (sol && sol.available) {
          leftBody.innerHTML = `
            <div class="solution-view">
              <div class="solution-meta-bar">
                <span class="badge badge-green">✓ Accepted</span>
                <span class="badge badge-blue">${escapeHtml(sol.language || "C++")}</span>
                <span style="font-size: 12px; color: var(--text-muted);">${escapeHtml(t("problem.submissionId"))} <code>${escapeHtml(sol.submission_id || "")}</code></span>
                <button class="copy-btn" id="btnCopySolution">📋 ${escapeHtml(t("common.copyCode"))}</button>
              </div>
              <pre class="solution-code-block"><code id="solutionCode">${highlightCpp(sol.code || "")}</code></pre>
            </div>
          `;
          document.getElementById("btnCopySolution").addEventListener("click", () => {
            const normalizedCode = String(sol.code || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
            navigator.clipboard.writeText(normalizedCode);
            const btn = document.getElementById("btnCopySolution");
            btn.textContent = t("common.copied");
            setTimeout(() => { btn.textContent = `📋 ${t("common.copyCode")}`; }, 2000);
          });
        } else {
          leftBody.innerHTML = t("problem.noSolutions");
        }
      }
    }

    // Left Tabs Switching
    document.querySelectorAll("#leftTabs .tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll("#leftTabs .tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        state.activeLeftTab = tab.dataset.tab;
        renderLeftPane();
      });
    });

    // -------------------------------------------------------------------------
    // Console Rendering (Testcase, Test Result, AI Feedback)
    // -------------------------------------------------------------------------
    function renderConsole() {
      if (state.activeConsoleTab === "testcase") {
        renderTestcaseTab();
      } else if (state.activeConsoleTab === "result") {
        renderResultTab();
      } else if (state.activeConsoleTab === "ai") {
        renderAITab();
      }
    }

    function renderTestcaseTab() {
      const t = window.i18n.t;
      let pillsHtml = state.cases
        .map((c, i) => `
          <button class="case-pill ${i === state.activeCaseIndex ? "active" : ""}" data-case-index="${i}">
            ${escapeHtml(c.generatedName ? t("testcase.customCaseName", { n: i + 1 }) : c.name)}
          </button>
        `)
        .join("");
      pillsHtml += `<button class="case-pill" id="btnAddCase" title="${escapeHtml(t("testcase.addCase"))}">+</button>`;

      if (state.cases.length === 0) {
        consoleBody.innerHTML = `
          <div class="case-pills-row">${pillsHtml}</div>
          <div class="result-card error" style="margin-top: 8px;">
            <strong>${escapeHtml(t("testcase.none"))}</strong>
            <p style="margin-top: 4px; color: #ccc;">${escapeHtml(state.testCaseError || t("testcase.none"))}</p>
          </div>
        `;
      } else {
        const cur = state.cases[state.activeCaseIndex] || { stdin: "", expected_stdout: "" };

        consoleBody.innerHTML = `
          <div class="case-pills-row">${pillsHtml}</div>
          <div class="case-grid">
            <div class="field-group">
              <label class="field-label">${escapeHtml(t("testcase.inputLabel"))}</label>
              <textarea class="field-textarea" id="caseInput">${escapeHtml(cur.stdin)}</textarea>
            </div>
            <div class="field-group">
              <label class="field-label">${escapeHtml(t("testcase.expectedLabel"))}</label>
              <textarea class="field-textarea" id="caseExpected">${escapeHtml(cur.expected_stdout)}</textarea>
            </div>
          </div>
        `;
      }

      // Event handlers for case pills
      consoleBody.querySelectorAll("[data-case-index]").forEach((btn) => {
        btn.addEventListener("click", () => {
          saveCurrentCaseInputs();
          state.activeCaseIndex = Number(btn.dataset.caseIndex);
          renderTestcaseTab();
        });
      });

      // Add custom case
      document.getElementById("btnAddCase").addEventListener("click", () => {
        saveCurrentCaseInputs();
        state.cases.push({
          name: window.i18n.t("testcase.customCaseName", { n: state.cases.length + 1 }),
          generatedName: true,
          stdin: "",
          expected_stdout: "",
        });
        state.activeCaseIndex = state.cases.length - 1;
        renderTestcaseTab();
      });

      // Realtime input updating
      const inEl = document.getElementById("caseInput");
      const outEl = document.getElementById("caseExpected");
      if (inEl) {
        inEl.addEventListener("input", () => {
          if (state.cases[state.activeCaseIndex]) {
            state.cases[state.activeCaseIndex].stdin = inEl.value;
          }
        });
      }
      if (outEl) {
        outEl.addEventListener("input", () => {
          if (state.cases[state.activeCaseIndex]) {
            state.cases[state.activeCaseIndex].expected_stdout = outEl.value;
          }
        });
      }
    }

    function saveCurrentCaseInputs() {
      const inEl = document.getElementById("caseInput");
      const outEl = document.getElementById("caseExpected");
      if (inEl && state.cases[state.activeCaseIndex]) {
        state.cases[state.activeCaseIndex].stdin = inEl.value;
      }
      if (outEl && state.cases[state.activeCaseIndex]) {
        state.cases[state.activeCaseIndex].expected_stdout = outEl.value;
      }
    }

    function renderResultTab() {
      const t = window.i18n.t;
      if (!state.lastRunResult) {
        consoleBody.innerHTML = `
          <div style="padding: 18px 0; color: var(--text-muted); text-align: center;">
            <p>${t("result.empty")}</p>
          </div>
        `;
        return;
      }

      const res = state.lastRunResult;
      const verdict = res.verdict || "Unknown";
      let toneClass = "wrong";
      let verdictColor = "var(--red)";

      if (verdict === "Accepted") {
        toneClass = "accepted";
        verdictColor = "var(--green)";
      } else if (verdict === "Time Limit Exceeded") {
        toneClass = "tle";
        verdictColor = "var(--yellow)";
      } else if (verdict === "Presentation Error") {
        toneClass = "tle";
        verdictColor = "var(--yellow)";
      } else if (verdict === "Compilation Error" || verdict === "Runtime Error") {
        toneClass = "error";
      }

      let summaryHtml = "";
      if (res.tests && res.tests.length > 0) {
        summaryHtml = `<span style="margin-left: 8px;">${escapeHtml(t("result.passedCases", { passed: res.passed_count, total: res.total_count }))}</span>`;
      }

      let diffHtml = "";
      if (res.actual_output !== undefined || res.expected_output !== undefined) {
        const formatOutputPreview = (raw) => {
          const text = String(raw || "");
          if (!text) return t("testcase.emptyInput");
          const MAX_PREVIEW_CHARS = 4000;
          if (text.length <= MAX_PREVIEW_CHARS) return text;
          return `${text.slice(0, MAX_PREVIEW_CHARS)}\n... [truncated ${text.length - MAX_PREVIEW_CHARS} chars]`;
        };
        diffHtml = `
          <div class="output-diff-grid">
            <div>
              <div class="field-label">${escapeHtml(t("result.yourOutput"))}:</div>
              <div class="output-box">${escapeHtml(formatOutputPreview(res.actual_output))}</div>
            </div>
            <div>
              <div class="field-label">${escapeHtml(t("result.expected"))}:</div>
              <div class="output-box">${escapeHtml(formatOutputPreview(res.expected_output))}</div>
            </div>
          </div>
        `;
      }

      let stderrHtml = "";
      if (res.stderr) {
        stderrHtml = `
          <div class="field-label" style="margin-top: 10px; color: #ff8888;">${escapeHtml(t("result.runtimeStderr"))}</div>
          <div class="stderr-box">${escapeHtml(res.stderr)}</div>
        `;
      }

      let aiActionHtml = `
        <div style="margin-top: 12px; display: flex; align-items: center; justify-content: space-between; padding-top: 10px; border-top: 1px solid #333; gap: 8px; flex-wrap: wrap;">
          <span style="color: var(--text-muted); font-size: 12px;">
            ${escapeHtml(t("ai.modeHint"))}
          </span>
          <button class="btn" id="btnGoToAI" style="height: 28px; padding: 0 10px; font-size: 12px; border-color: rgba(59,130,246,0.55); color: #93c5fd;">
            ${escapeHtml(t("nav.aiAnalysis"))} →
          </button>
        </div>
      `;

      consoleBody.innerHTML = `
        <div class="result-card ${toneClass}">
          <div class="result-header">
            <span class="result-verdict" style="color: ${verdictColor};">${escapeHtml(localizedStatus(verdict))}</span>
            <span class="result-meta">${escapeHtml(t("result.execTime", { ms: res.duration_ms ?? 0 }))} ${summaryHtml}</span>
          </div>
          ${diffHtml}
          ${stderrHtml}
          ${aiActionHtml}
        </div>
      `;

      const btnGoToAI = document.getElementById("btnGoToAI");
      if (btnGoToAI) {
        btnGoToAI.addEventListener("click", () => {
          switchConsoleTab("ai");
        });
      }
    }

    function renderAiModeHeader() {
      const t = window.i18n.t;
      const isAccepted = state.lastRunResult?.verdict === "Accepted";
      const modeNames = {
        error_analysis: t("ai.modeError"),
        potential_issues: t("ai.modePotential"),
        optimize: t("ai.modeOptimize"),
      };
      const activeBadge = state.aiMode
        ? `<span class="badge badge-blue">${escapeHtml(modeNames[state.aiMode] || state.aiMode)}</span>`
        : "";

      if (isAccepted) {
        return `
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; padding-bottom:8px; border-bottom:1px solid #2b2b2b;">
            <span class="status-pill ok">${escapeHtml(window.i18n.t("verdict.accepted"))}</span>
            ${activeBadge}
            <div style="margin-left:auto; display:flex; gap:6px; flex-wrap:wrap;">
              <button class="btn" id="btnAiPotentialIssues" style="height:28px; font-size:12px;" ${state.aiLoading ? "disabled" : ""}>${escapeHtml(t("ai.modePotential"))}</button>
              <button class="btn btn-run" id="btnAiOptimize" style="height:28px; font-size:12px;" ${state.aiLoading ? "disabled" : ""}>${escapeHtml(t("ai.modeOptimize"))}</button>
            </div>
          </div>
        `;
      }
      return `
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; padding-bottom:8px; border-bottom:1px solid #2b2b2b;">
          ${activeBadge}
          <div style="margin-left:auto; display:flex; gap:6px;">
            <button class="btn btn-run" id="btnAiErrorAnalysis" style="height:28px; font-size:12px;" ${state.aiLoading ? "disabled" : ""}>✦ ${escapeHtml(t("ai.modeError"))}</button>
          </div>
        </div>
      `;
    }

    function bindAiModeButtons() {
      document.getElementById("btnAiPotentialIssues")?.addEventListener("click", () => triggerAIFeedback("potential_issues", true));
      document.getElementById("btnAiOptimize")?.addEventListener("click", () => triggerAIFeedback("optimize", true));
      document.getElementById("btnAiErrorAnalysis")?.addEventListener("click", () => triggerAIFeedback("error_analysis", true));
    }

    function renderOptimizationReportHtml(rep) {
      const t = window.i18n.t;
      const opps = Array.isArray(rep.optimization_opportunities) ? rep.optimization_opportunities : [];
      const optCodeHtml = rep.optimized_code
        ? `<div style="margin-top:8px;"><strong>${escapeHtml(t("ai.optNewCode"))}:</strong><pre class="solution-code-block" style="margin-top:4px;"><code>${highlightCpp(rep.optimized_code)}</code></pre></div>`
        : `<div style="margin-top:8px; color:var(--green);"><strong>${escapeHtml(t("ai.optNewCode"))}:</strong> ${escapeHtml(t("ai.optAlreadyOptimal"))}</div>`;
      return `
        <div class="stat-box" style="font-size:12.5px; line-height:1.55;">
          <div><strong>${escapeHtml(t("ai.optCurrentAssess"))}:</strong> ${escapeHtml(rep.current_assessment || "—")}</div>
          <div style="margin-top:6px;"><strong>${escapeHtml(t("ai.optCurrentTime"))}:</strong> <code>${escapeHtml(rep.current_time_complexity || "—")}</code></div>
          <div style="margin-top:4px;"><strong>${escapeHtml(t("ai.optCurrentSpace"))}:</strong> <code>${escapeHtml(rep.current_space_complexity || "—")}</code></div>
          <div style="margin-top:6px;"><strong>${escapeHtml(t("ai.optOpportunities"))}:</strong>
            ${opps.length ? `<ul style="margin:4px 0 0 18px;">${opps.map((o) => `<li>${escapeHtml(o)}</li>`).join("")}</ul>` : escapeHtml(t("common.none"))}
          </div>
          <div style="margin-top:6px;"><strong>${escapeHtml(t("ai.optProposed"))}:</strong> ${escapeHtml(rep.proposed_solution || "—")}</div>
          <div style="margin-top:6px;"><strong>${escapeHtml(t("ai.optNewTime"))}:</strong> <code>${escapeHtml(rep.optimized_time_complexity || "—")}</code></div>
          <div style="margin-top:4px;"><strong>${escapeHtml(t("ai.optNewSpace"))}:</strong> <code>${escapeHtml(rep.optimized_space_complexity || "—")}</code></div>
          ${optCodeHtml}
        </div>
      `;
    }

    function renderPotentialIssuesReportHtml(rep) {
      const t = window.i18n.t;
      const issues = Array.isArray(rep.potential_issues) ? rep.potential_issues : [];
      const listHtml = issues.length
        ? issues.map((it) => `
            <div class="stat-box" style="margin-top:8px; font-size:12.5px;">
              <div style="display:flex; justify-content:space-between; align-items:center;">
                <strong>${escapeHtml(it.title || it.category || t("ai.potIssueDefault"))}</strong>
                <span class="status-pill warn">${escapeHtml(localizedRiskLevel(it.risk_level || "medium"))}</span>
              </div>
              <div style="margin-top:4px;"><strong>${escapeHtml(t("ai.potTrigger"))}</strong> <code>${escapeHtml(it.trigger_case || "—")}</code></div>
              <div style="margin-top:4px;"><strong>${escapeHtml(t("ai.evidence"))}</strong> ${escapeHtml(it.explanation || "—")}</div>
              <div style="margin-top:4px; color:var(--green);"><strong>${escapeHtml(t("ai.potMitigation"))}</strong> ${escapeHtml(it.mitigation || "—")}</div>
            </div>
          `).join("")
        : `<div class="stat-box" style="margin-top:8px; color:var(--green);">${escapeHtml(t("ai.potSafe"))}</div>`;
      return `
        <div style="font-size:13px; margin-bottom:6px;"><strong>${escapeHtml(t("ai.overallAssessment"))}</strong> ${escapeHtml(rep.overall_assessment || "—")}</div>
        ${listHtml}
      `;
    }

    function renderAITab() {
      const t = window.i18n.t;
      const isErrorAnalysisReport = state.aiReport
        && (state.aiMode === "error_analysis" || state.aiReport.analysis_mode === "error_analysis" || Array.isArray(state.aiReport.labels));
      const headerHtml = isErrorAnalysisReport ? "" : renderAiModeHeader();
      if (state.aiLoading) {
        consoleBody.innerHTML = `
          <div class="ai-review">
            <div class="ai-review-header">
              <div>
                <div class="ai-review-title"><span aria-hidden="true">✦</span> ${escapeHtml(t("ai.reviewTitle"))}</div>
                <div class="ai-review-subtitle">Owen + RAG</div>
                <div class="ai-review-disclaimer">${escapeHtml(t("ai.unverifiedNotice"))}</div>
              </div>
              <span class="status-pill warn">${escapeHtml(t("ai.reviewProcessing"))}</span>
            </div>
            <div class="ai-review-empty ai-review-loading"><span class="spinner"></span>${escapeHtml(t("ai.analyzing"))}</div>
          </div>
        `;
        bindAiModeButtons();
        return;
      }

      if (state.aiError) {
        const aiErrorText = state.aiErrorKey
          ? t(state.aiErrorKey)
          : `${t("ai.errorTitle")} ${window.i18n.translateBackendError(state.aiError)}`;
        consoleBody.innerHTML = `
          <div class="ai-review">
            <div class="ai-review-header">
              <div>
                <div class="ai-review-title"><span aria-hidden="true">✦</span> ${escapeHtml(t("ai.reviewTitle"))}</div>
                <div class="ai-review-subtitle">Owen + RAG</div>
                <div class="ai-review-disclaimer">${escapeHtml(t("ai.unverifiedNotice"))}</div>
              </div>
              <span class="status-pill">${escapeHtml(t("ai.errorTitle"))}</span>
            </div>
            <div class="ai-review-empty ai-review-error">
              <div>${escapeHtml(aiErrorText)}</div>
              <button class="btn btn-run" id="btnRetryAI" style="margin-top:10px; height:28px; font-size:11px;">${escapeHtml(t("ai.rerun"))}</button>
            </div>
          </div>
        `;
        bindAiModeButtons();
        document.getElementById("btnRetryAI")?.addEventListener("click", () => triggerAIFeedback(state.aiMode || undefined, true));
        return;
      }

      if (state.aiReport) {
        const rep = state.aiReport;
        let bodyHtml = "";
        if (rep.analysis_mode === "optimize") {
          bodyHtml = renderOptimizationReportHtml(rep);
        } else if (rep.analysis_mode === "potential_issues") {
          bodyHtml = renderPotentialIssuesReportHtml(rep);
        } else if (state.aiMode === "error_analysis" || rep.analysis_mode === "error_analysis" || Array.isArray(rep.labels)) {
          bodyHtml = renderOwenRagReportHtml(rep);
        } else if (Array.isArray(rep.error_annotations)) {
          bodyHtml = `
            <div style="font-size:13px; margin-bottom:8px;"><strong>${escapeHtml(t("ai.overallAssessment"))}</strong> ${escapeHtml(rep.overall_assessment || "—")}</div>
            ${renderErrorAnnotationsHtml(rep.error_annotations, false)}
          `;
        } else {
          bodyHtml = renderOwenRagReportHtml(rep);
        }
        if (state.aiMode === "error_analysis" || rep.analysis_mode === "error_analysis" || Array.isArray(rep.labels)) {
          consoleBody.innerHTML = bodyHtml;
          bindAiModeButtons();
          return;
        }
        consoleBody.innerHTML = `
          <div class="ai-card">
            ${headerHtml}
            <div style="font-size:11.5px; color:var(--green); margin-bottom:8px;">✓ ${escapeHtml(t("pane.aiFeedback"))} (${rep.analysis_time_ms ?? 0} ms)</div>
            ${bodyHtml}
          </div>
        `;
        bindAiModeButtons();
        return;
      }

      consoleBody.innerHTML = `
        <div class="ai-review">
          <div class="ai-review-header">
            <div>
              <div class="ai-review-title"><span aria-hidden="true">✦</span> ${escapeHtml(t("ai.reviewTitle"))}</div>
              <div class="ai-review-subtitle">Owen + RAG</div>
              <div class="ai-review-disclaimer">${escapeHtml(t("ai.unverifiedNotice"))}</div>
            </div>
            <span class="status-pill">${escapeHtml(t("ai.reviewNotRun"))}</span>
          </div>
          ${headerHtml}
          <div class="ai-review-empty">${t("ai.emptyPrompt")}</div>
        </div>
      `;
      bindAiModeButtons();
    }

    function switchConsoleTab(tabKey) {
      document.querySelectorAll("#consoleTabs .tab").forEach((t) => {
        t.classList.toggle("active", t.dataset.console === tabKey);
      });
      state.activeConsoleTab = tabKey;
      renderConsole();
    }

    document.querySelectorAll("#consoleTabs .tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        saveCurrentCaseInputs();
        switchConsoleTab(tab.dataset.console);
      });
    });

    // -------------------------------------------------------------------------
    // Execution & AI Feedback Logic
    // -------------------------------------------------------------------------
    async function runCode(runAll = false) {
      const t = window.i18n.t;
      if (!state.user) {
        openAuthModal("login", t(runAll ? "result.needLoginSubmit" : "result.needLoginRun"));
        return;
      }

      saveCurrentCaseInputs();
      cancelPendingAiRequest();
      state.aiReport = null;
      state.aiMode = null;
      if (typeof aiBadgeContainer !== "undefined" && aiBadgeContainer) {
        aiBadgeContainer.innerHTML = "";
      }
      const aiBodyEl = document.getElementById("aiFeedbackBody");
      if (aiBodyEl) {
        aiBodyEl.innerHTML = "";
      }
      const runBtns = [document.getElementById("btnRun")].filter(Boolean);
      const submitBtns = [document.getElementById("btnSubmit")].filter(Boolean);
      const activeBtns = runAll ? submitBtns : runBtns;
      activeBtns.forEach((b) => {
        b.innerHTML = `<span class="spinner"></span> ${escapeHtml(t(runAll ? "result.submitting" : "result.running"))}`;
        b.disabled = true;
      });

      const curCase = state.cases[state.activeCaseIndex] || { stdin: "", expected_stdout: "" };

      try {
        if (!runAll) {
          const payload = {
            problem_id: state.currentProblemId,
            language: "cpp",
            code: codeEditor.value,
            custom_input: curCase.stdin,
            expected_output: curCase.expected_stdout,
          };
          const res = await authFetch("/api/code/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (res.status === 401) return;
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error || window.i18n.t("common.executionError", { status: res.status }));

          state.lastSubmissionAnalysis = null;
          state.lastRunResult = {
            verdict: data.verdict || data.execution_status || "Unknown",
            actual_output: data.stdout || "",
            expected_output: curCase.expected_stdout || "",
            stderr: data.stderr || (Array.isArray(data.compile_diagnostics) ? data.compile_diagnostics.join("\n") : ""),
            duration_ms: data.execution_time_ms || 0,
            tests: data.tests || [],
            passed_count: data.passed_count || 0,
            total_count: data.total_count || 0,
          };
        } else {
          const requestId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now()) + "-" + Math.random().toString(36).slice(2);
          const payload = {
            problem_id: state.currentProblemId,
            language: "cpp",
            code: codeEditor.value,
            custom_input: curCase.stdin,
            problem_description: state.problemDetail?.plain_text || "",
            sample_input: curCase.stdin || "",
            sample_output: curCase.expected_stdout || "",
            request_id: requestId,
          };
          const res = await authFetch("/api/code/submit", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (res.status === 401) return;
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error || window.i18n.t("common.submissionError", { status: res.status }));

          const comp = data.compiler || {};
          const analysis = data.analysis || {};
          state.lastSubmissionAnalysis = { submission: data.submission, analysis };
          state.lastRunResult = {
            verdict: comp.verdict || analysis.compiler?.verdict || data.submission?.status || "Unknown",
            actual_output: comp.stdout || "",
            expected_output: curCase.expected_stdout || "",
            stderr: comp.stderr || (Array.isArray(analysis.compiler?.diagnostics) ? analysis.compiler.diagnostics.join("\n") : ""),
            duration_ms: comp.execution_time_ms || analysis.compiler?.execution_time_ms || 0,
            tests: comp.tests || [],
            passed_count: comp.passed_count || analysis.compiler?.passed_count || 0,
            total_count: comp.total_count || analysis.compiler?.total_count || 0,
          };
          // Refresh problem completion statuses immediately after Submit
          await loadProblemStatuses();
          renderDrawerList(drawerSearch?.value || "");
        }

        // Submit ONLY grades & saves history — never auto-calls AI
        switchConsoleTab("result");
        aiBadgeContainer.innerHTML = "";
      } catch (err) {
        state.lastRunResult = {
          verdict: "Runtime Error",
          actual_output: "",
          expected_output: curCase.expected_stdout,
          stderr: String(err.message || err),
          duration_ms: 0,
        };
        switchConsoleTab("result");
      } finally {
        activeBtns.forEach((b) => {
          b.textContent = t(runAll ? "nav.submit" : "nav.run");
          b.disabled = false;
        });
      }
    }

    async function triggerAIFeedback(requestedMode, forceRefresh = false) {
      const t = window.i18n.t;
      if (state.aiLoading) return; // Prevent duplicate concurrent requests

      const codeText = codeEditor.value || "";
      if (!codeText.trim()) {
        state.aiError = "ai.needCode";
        state.aiErrorKey = "ai.needCode";
        switchConsoleTab("ai");
        return;
      }

      const verdict = state.lastRunResult?.verdict || "";
      const isAccepted = verdict === "Accepted";
      const mode = requestedMode || (isAccepted ? "potential_issues" : "error_analysis");
      const subId = state.lastSubmissionAnalysis?.submission?.id || "unsaved";
      const lang = window.i18n.getLang();
      const cacheKey = `${state.currentProblemId}::${subId}::${mode}::${lang}::${codeText.length}::${codeText.slice(0, 64)}`;

      state.aiMode = mode;
      state.aiError = "";
      state.aiErrorKey = "";

      if (!forceRefresh && state.aiCache[cacheKey]) {
        state.aiReport = state.aiCache[cacheKey];
        switchConsoleTab("ai");
        return;
      }

      state.aiLoading = true;
      state.aiReport = null;
      const aiBtn = document.getElementById("btnAiAnalysis");
      if (aiBtn) aiBtn.disabled = true;
      switchConsoleTab("ai");

      const curCase = state.cases[state.activeCaseIndex] || {};
      const stderr = state.lastRunResult?.stderr || "";
      const targetProblemId = state.currentProblemId;
      const reqSeq = ++state.aiRequestSeq;
      const controller = new AbortController();
      state.aiAbortController = controller;
      const timeoutId = setTimeout(() => controller.abort("timeout"), 185000);

      try {
        const payload = {
          code: codeText,
          problem_id: state.currentProblemId,
          compiler_message: stderr,
          problem_description: state.problemDetail?.plain_text || state.problemDetail?.html || "",
          sample_input: curCase.stdin || "",
          sample_output: curCase.expected_stdout || "",
          analysis_mode: mode,
          verdict: verdict,
          output_language: lang,
        };

        let data;
        if (/^\d+$/.test(String(subId))) {
          const res = await authFetch(`/api/submissions/${subId}/ai-analysis`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: "{}",
            signal: controller.signal,
          });
          if (!res.ok) {
            const errBody = await res.json().catch(() => ({}));
            throw new Error(errBody.error || errBody.detail || `HTTP ${res.status}`);
          }
          data = await res.json();
        } else {
          const res = await fetch(`${API_BASE}/api/analysis/owen-rag`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: controller.signal,
          });
          if (!res.ok) {
            const errBody = await res.json().catch(() => ({}));
            throw new Error(errBody.error || errBody.detail || `HTTP ${res.status}`);
          }
          data = await res.json();
        }
        if (reqSeq !== state.aiRequestSeq || state.currentProblemId !== targetProblemId) {
          return;
        }
        if (
          data.analysis_status === "error" ||
          data.error ||
          data.owen_rag?.analysis_status === "error" ||
          data.owen_rag?.error
        ) {
          throw new Error(
            data.error ||
            data.owen_rag?.error ||
            data.overall_assessment ||
            t("ai.unavailable")
          );
        }
        if (/^\d+$/.test(String(subId)) && data.owen_rag && typeof data.owen_rag === "object") {
          state.aiReport = {
            ...data.owen_rag,
            error_annotations: data.error_annotations,
            current_label: data.current_label,
            label_source: data.label_source,
            final_label: data.final_label || data.current_label || "",
            final_label_source: data.final_label_source || data.label_source || "",
            consensus_label: data.consensus_label || "",
            consensus_status: data.consensus_status || "",
          };
          if (state.lastSubmissionAnalysis?.submission && String(state.lastSubmissionAnalysis.submission.id) === String(subId)) {
            state.lastSubmissionAnalysis.submission.current_label = data.current_label || state.lastSubmissionAnalysis.submission.current_label;
            state.lastSubmissionAnalysis.submission.label_source = data.label_source || state.lastSubmissionAnalysis.submission.label_source;
            state.lastSubmissionAnalysis.submission.final_label = data.final_label || state.lastSubmissionAnalysis.submission.final_label;
            state.lastSubmissionAnalysis.submission.final_label_source = data.final_label_source || state.lastSubmissionAnalysis.submission.final_label_source;
          }
        } else if (/^\d+$/.test(String(subId)) && Array.isArray(data.error_annotations)) {
          state.aiReport = {
            analysis_status: data.analysis_status,
            error_annotations: data.error_annotations,
            overall_assessment: t("ai.savedStandardLabelResult"),
            overall_assessment_key: "ai.savedStandardLabelResult",
          };
        } else {
          state.aiReport = data;
        }
        state.aiCache[cacheKey] = state.aiReport;
      } catch (err) {
        if (reqSeq !== state.aiRequestSeq || state.currentProblemId !== targetProblemId) {
          return;
        }
        if (err && err.name === "AbortError") {
          state.aiError = controller.signal.reason === "timeout"
            ? "AI analysis timed out"
            : t("ai.unavailable");
        } else {
          state.aiError = (err && err.message) ? err.message : t("ai.unavailable");
        }
        state.aiErrorKey = "";
      } finally {
        clearTimeout(timeoutId);
        if (state.aiAbortController === controller) {
          state.aiAbortController = null;
        }
        if (reqSeq === state.aiRequestSeq) {
          state.aiLoading = false;
          if (aiBtn) aiBtn.disabled = false;
          renderAITab();
        }
      }
    }

    document.getElementById("btnRun")?.addEventListener("click", () => runCode(false));
    document.getElementById("btnSubmit")?.addEventListener("click", () => runCode(true));
    document.getElementById("btnAiAnalysis")?.addEventListener("click", () => {
      if (state.lastRunResult?.verdict === "Accepted") {
        switchConsoleTab("ai");
      } else {
        triggerAIFeedback("error_analysis", false);
      }
    });

    // -------------------------------------------------------------------------
    // Navigation & Random Problem Logic
    // -------------------------------------------------------------------------
    function getCurrentProblemIndex() {
      return state.problems.findIndex((p) => p.problem_id === state.currentProblemId);
    }

    document.getElementById("btnPrev").addEventListener("click", () => {
      const idx = getCurrentProblemIndex();
      if (idx > 0) {
        loadProblem(state.problems[idx - 1].problem_id);
      } else if (state.problems.length > 0) {
        loadProblem(state.problems[state.problems.length - 1].problem_id);
      }
    });

    document.getElementById("btnNext").addEventListener("click", () => {
      const idx = getCurrentProblemIndex();
      if (idx >= 0 && idx < state.problems.length - 1) {
        loadProblem(state.problems[idx + 1].problem_id);
      } else if (state.problems.length > 0) {
        loadProblem(state.problems[0].problem_id);
      }
    });

    // Random button strictly picks a different problem (newId !== currentId)
    document.getElementById("btnRandom").addEventListener("click", () => {
      if (state.problems.length <= 1) return;
      let newProblemId = state.currentProblemId;
      while (newProblemId === state.currentProblemId) {
        const randIdx = Math.floor(Math.random() * state.problems.length);
        newProblemId = state.problems[randIdx].problem_id;
      }
      loadProblem(newProblemId);
    });

    // -------------------------------------------------------------------------
    // Problem Drawer (Slide-out) — Status Filter, Sort & Pagination
    // -------------------------------------------------------------------------
    function getProblemStatus(problemId) {
      const s = state.problemStatuses && state.problemStatuses[problemId];
      if (s === "completed" || s === "in_progress") return s;
      return "not_started";
    }

    async function loadProblemStatuses() {
      if (!state.user) {
        state.problemStatuses = {};
        return;
      }
      try {
        const res = await authFetch("/api/submissions/problem-statuses");
        if (res.ok) {
          const data = await res.json();
          state.problemStatuses = (data && data.statuses && typeof data.statuses === "object") ? data.statuses : {};
        }
      } catch (_) {
        // Keep existing map on transient error
      }
    }

    function getProblemStatusCounts() {
      let completed = 0;
      let inProgress = 0;
      for (const p of state.problems) {
        const st = getProblemStatus(p.problem_id);
        if (st === "completed") completed++;
        else if (st === "in_progress") inProgress++;
      }
      const total = state.problems.length;
      return {
        all: total,
        completed,
        in_progress: inProgress,
        not_started: Math.max(0, total - completed - inProgress),
      };
    }

    function filterAndSortProblems(problems, query, statusFilter, sortMode) {
      const q = (query || "").trim().toLowerCase();
      const filtered = problems.filter((p) => {
        const matchesQuery = !q || p.problem_id.toLowerCase().includes(q) || (p.title || "").toLowerCase().includes(q);
        if (!matchesQuery) return false;
        if (statusFilter && statusFilter !== "all") {
          return getProblemStatus(p.problem_id) === statusFilter;
        }
        return true;
      });

      const statusRankCompletedFirst = { completed: 0, in_progress: 1, not_started: 2 };
      const statusRankNotStartedFirst = { not_started: 0, in_progress: 1, completed: 2 };

      const sorted = filtered.slice();
      sorted.sort((a, b) => {
        if (sortMode === "id_desc") {
          return b.problem_id.localeCompare(a.problem_id);
        }
        if (sortMode === "status_completed_first") {
          const d = statusRankCompletedFirst[getProblemStatus(a.problem_id)] - statusRankCompletedFirst[getProblemStatus(b.problem_id)];
          return d !== 0 ? d : a.problem_id.localeCompare(b.problem_id);
        }
        if (sortMode === "status_not_started_first") {
          const d = statusRankNotStartedFirst[getProblemStatus(a.problem_id)] - statusRankNotStartedFirst[getProblemStatus(b.problem_id)];
          return d !== 0 ? d : a.problem_id.localeCompare(b.problem_id);
        }
        return a.problem_id.localeCompare(b.problem_id);
      });
      return sorted;
    }

    function renderDrawerList(filter = "") {
      const t = window.i18n.t;
      const counts = getProblemStatusCounts();

      const elAll = document.getElementById("countStatusAll");
      const elNS = document.getElementById("countStatusNotStarted");
      const elIP = document.getElementById("countStatusInProgress");
      const elC = document.getElementById("countStatusCompleted");
      const elProg = document.getElementById("drawerProgressText");
      if (elAll) elAll.textContent = window.i18n.formatNumber(counts.all);
      if (elNS) elNS.textContent = window.i18n.formatNumber(counts.not_started);
      if (elIP) elIP.textContent = window.i18n.formatNumber(counts.in_progress);
      if (elC) elC.textContent = window.i18n.formatNumber(counts.completed);
      if (elProg) elProg.textContent = `${window.i18n.formatNumber(counts.completed)} / ${window.i18n.formatNumber(counts.all)}`;

      document.querySelectorAll("#drawerStatusTabs .drawer-status-tab").forEach((tab) => {
        tab.classList.toggle("active", tab.dataset.statusFilter === state.drawerStatusFilter);
      });

      const sorted = filterAndSortProblems(state.problems, filter, state.drawerStatusFilter, state.drawerSort);
      const totalPages = Math.max(1, Math.ceil(sorted.length / state.drawerPageSize));
      if (state.drawerPage > totalPages) state.drawerPage = totalPages;
      if (state.drawerPage < 1) state.drawerPage = 1;

      const startIdx = (state.drawerPage - 1) * state.drawerPageSize;
      const pageItems = sorted.slice(startIdx, startIdx + state.drawerPageSize);

      const pageInfo = document.getElementById("drawerPageInfo");
      const prevBtn = document.getElementById("btnDrawerPrev");
      const nextBtn = document.getElementById("btnDrawerNext");
      if (pageInfo) pageInfo.textContent = `${state.drawerPage} / ${totalPages}`;
      if (prevBtn) prevBtn.disabled = state.drawerPage <= 1;
      if (nextBtn) nextBtn.disabled = state.drawerPage >= totalPages;

      if (!pageItems.length) {
        drawerList.innerHTML = `<div class="drawer-empty">${escapeHtml(t("drawer.emptyFiltered"))}</div>`;
        return;
      }

      const statusMeta = {
        completed: { label: `✓ ${t("status.completed")}`, cls: "completed" },
        in_progress: { label: `◐ ${t("status.inProgress")}`, cls: "in_progress" },
        not_started: { label: `○ ${t("status.notStarted")}`, cls: "not_started" },
      };

      drawerList.innerHTML = pageItems
        .map((p) => {
          const st = getProblemStatus(p.problem_id);
          const meta = statusMeta[st] || statusMeta.not_started;
          return `
            <button class="drawer-item ${p.problem_id === state.currentProblemId ? "active" : ""}" data-prob-id="${p.problem_id}">
              <span class="drawer-item-id">${p.problem_id}</span>
              <span class="drawer-item-title">${escapeHtml(p.title)}</span>
              <span class="prob-status-badge ${meta.cls}">${escapeHtml(meta.label)}</span>
            </button>
          `;
        })
        .join("");

      drawerList.querySelectorAll("[data-prob-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          drawerBackdrop.classList.remove("open");
          loadProblem(btn.dataset.probId);
        });
      });
    }

    document.getElementById("btnDrawer").addEventListener("click", async () => {
      drawerBackdrop.classList.add("open");
      if (state.user) {
        await loadProblemStatuses();
      }
      renderDrawerList(drawerSearch.value);
      drawerSearch.focus();
    });

    document.getElementById("btnCloseDrawer").addEventListener("click", () => {
      drawerBackdrop.classList.remove("open");
    });

    drawerBackdrop.addEventListener("click", (e) => {
      if (e.target === drawerBackdrop) {
        drawerBackdrop.classList.remove("open");
      }
    });

    drawerSearch.addEventListener("input", (e) => {
      state.drawerPage = 1;
      renderDrawerList(e.target.value);
    });

    document.querySelectorAll("#drawerStatusTabs .drawer-status-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.drawerStatusFilter = tab.dataset.statusFilter || "all";
        state.drawerPage = 1;
        renderDrawerList(drawerSearch.value);
      });
    });

    document.getElementById("drawerSort")?.addEventListener("change", (e) => {
      state.drawerSort = e.target.value || "id_asc";
      state.drawerPage = 1;
      renderDrawerList(drawerSearch.value);
    });

    document.getElementById("btnDrawerPrev")?.addEventListener("click", () => {
      if (state.drawerPage > 1) {
        state.drawerPage--;
        renderDrawerList(drawerSearch.value);
      }
    });

    document.getElementById("btnDrawerNext")?.addEventListener("click", () => {
      state.drawerPage++;
      renderDrawerList(drawerSearch.value);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawerBackdrop.classList.contains("open")) {
        drawerBackdrop.classList.remove("open");
      }
    });

    // -------------------------------------------------------------------------
    // Resizers (Draggable Splitters)
    // -------------------------------------------------------------------------
    function initSplitter(resizerEl, direction) {
      let isDragging = false;

      resizerEl.addEventListener("mousedown", (e) => {
        e.preventDefault();
        isDragging = true;
        resizerEl.classList.add("active");
        document.body.style.cursor = direction === "v" ? "col-resize" : "row-resize";
        document.body.style.userSelect = "none";
      });

      window.addEventListener("mousemove", (e) => {
        if (!isDragging) return;
        if (direction === "v") {
          const workspaceRect = document.getElementById("workspace").getBoundingClientRect();
          const offset = e.clientX - workspaceRect.left;
          const pct = Math.min(Math.max((offset / workspaceRect.width) * 100, 20), 80);
          leftPane.style.width = `${pct}%`;
          rightPane.style.width = `${100 - pct}%`;
        } else {
          const rightRect = rightPane.getBoundingClientRect();
          const offsetFromBottom = rightRect.bottom - e.clientY;
          const h = Math.min(Math.max(offsetFromBottom, 70), rightRect.height - 100);
          consolePane.style.height = `${h}px`;
        }
      });

      window.addEventListener("mouseup", () => {
        if (isDragging) {
          isDragging = false;
          resizerEl.classList.remove("active");
          document.body.style.cursor = "";
          document.body.style.userSelect = "";
        }
      });
    }

    initSplitter(document.getElementById("vResizer"), "v");
    initSplitter(document.getElementById("hResizer"), "h");

    // -------------------------------------------------------------------------
    // Window Controls (Collapse & Maximize on Every Header)
    // -------------------------------------------------------------------------
    document.querySelectorAll("[data-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.dataset.action;
        const targetId = btn.dataset.target;
        const target = document.getElementById(targetId);

        if (action === "collapse") {
          if (target === leftPane) {
            target.classList.toggle("collapsed-v");
            btn.textContent = target.classList.contains("collapsed-v") ? "+" : "—";
          } else {
            target.classList.toggle("collapsed-h");
            btn.textContent = target.classList.contains("collapsed-h") ? "+" : "—";
          }
        } else if (action === "maximize") {
          const isMax = target.classList.contains("maximized");
          // Reset all maximizes
          document.querySelectorAll(".pane, .editor-pane, .console-pane").forEach((el) => {
            el.classList.remove("maximized", "hidden-pane");
          });
          document.querySelectorAll('[data-action="maximize"]').forEach((b) => (b.textContent = "⛶"));

          if (!isMax) {
            target.classList.add("maximized");
            btn.textContent = "❐";
            // Hide other panes
            if (target === leftPane) {
              rightPane.classList.add("hidden-pane");
              document.getElementById("vResizer").classList.add("hidden-pane");
            } else if (target === editorPane) {
              leftPane.classList.add("hidden-pane");
              consolePane.classList.add("hidden-pane");
              document.getElementById("vResizer").classList.add("hidden-pane");
              document.getElementById("hResizer").classList.add("hidden-pane");
            } else if (target === consolePane) {
              leftPane.classList.add("hidden-pane");
              editorPane.classList.add("hidden-pane");
              document.getElementById("vResizer").classList.add("hidden-pane");
              document.getElementById("hResizer").classList.add("hidden-pane");
            }
          } else {
            document.getElementById("vResizer").classList.remove("hidden-pane");
            document.getElementById("hResizer").classList.remove("hidden-pane");
          }
        }
      });
    });

    // -------------------------------------------------------------------------
    // Elapsed Timer (resets cleanly whenever Problem ID changes)
    // -------------------------------------------------------------------------
    let elapsedSeconds = 0;
    let timerIntervalId = null;
    let timerProblemId = null;

    function renderTimerDisplay() {
      const m = String(Math.floor(elapsedSeconds / 60)).padStart(2, "0");
      const s = String(elapsedSeconds % 60).padStart(2, "0");
      const el = document.getElementById("topTimer");
      if (el) el.textContent = `${m}:${s}`;
    }

    function resetProblemTimer(problemId) {
      if (problemId && problemId === timerProblemId && timerIntervalId !== null) {
        return; // Same problem — do not reset on tab/modal switch
      }
      if (timerIntervalId !== null) {
        clearInterval(timerIntervalId);
        timerIntervalId = null;
      }
      timerProblemId = problemId || null;
      elapsedSeconds = 0;
      renderTimerDisplay();
      timerIntervalId = setInterval(() => {
        elapsedSeconds++;
        renderTimerDisplay();
      }, 1000);
    }

    window.resetProblemTimer = resetProblemTimer;

    // -------------------------------------------------------------------------
    // Authentication, Account, Submission History & Detail Logic
    // -------------------------------------------------------------------------
    function getCookie(name) {
      const match = document.cookie.match(new RegExp("(?:^|; )" + name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "=([^;]*)"));
      return match ? decodeURIComponent(match[1]) : "";
    }

    async function ensureCSRFToken() {
      if (state.csrfToken) return state.csrfToken;
      const fromCookie = getCookie("ca_csrf");
      if (fromCookie) {
        state.csrfToken = fromCookie;
        return fromCookie;
      }
      try {
        const res = await fetch(`${AUTH_API_BASE}/api/auth/csrf`, { credentials: "include" });
        if (res.ok) {
          const data = await res.json();
          state.csrfToken = data.csrf_token || "";
        }
      } catch (_) {}
      return state.csrfToken;
    }

    async function authFetch(path, options = {}) {
      const method = (options.method || "GET").toUpperCase();
      const headers = new Headers(options.headers || {});
      if (method !== "GET" && method !== "HEAD" && method !== "OPTIONS") {
        const csrf = await ensureCSRFToken();
        if (csrf) headers.set("X-CSRF-Token", csrf);
      }

      const res = await fetch(`${AUTH_API_BASE}${path}`, {
        ...options,
        headers,
        credentials: "include",
      });

      if (res.status === 401 && state.user) {
        state.user = null;
        renderAuthToolbar();
        if (window.location.hash.startsWith("#account") || window.location.hash.startsWith("#submission/")) {
          window.location.hash = "#ide";
        }
        openAuthModal("login", window.i18n.t("error.UNAUTHORIZED"));
      }
      return res;
    }

    function renderAuthToolbar() {
      const btnOpenAuth = document.getElementById("btnOpenAuth");
      const btnUserMenu = document.getElementById("btnUserMenu");
      const navUsername = document.getElementById("navUsername");
      const dropdown = document.getElementById("userDropdown");

      if (state.user) {
        btnOpenAuth.style.display = "none";
        btnUserMenu.style.display = "inline-flex";
        navUsername.textContent = state.user.username;
      } else {
        btnOpenAuth.style.display = "inline-flex";
        btnUserMenu.style.display = "none";
        dropdown.classList.remove("open");
      }
    }

    function showAlert(el, type, msg) {
      if (!el) return;
      if (!msg) {
        el.className = "form-alert";
        el.textContent = "";
        return;
      }
      el.className = `form-alert ${type}`;
      el.textContent = msg;
    }

    function openAuthModal(tab = "login", infoMsg = "") {
      const modal = document.getElementById("authModal");
      switchAuthTab(tab);
      showAlert(document.getElementById("authModalAlert"), infoMsg ? "info" : "", infoMsg);
      modal.classList.add("open");
    }

    function closeAuthModal() {
      document.getElementById("authModal").classList.remove("open");
      document.getElementById("loginPassword").value = "";
      document.getElementById("regPassword").value = "";
      document.getElementById("regConfirmPassword").value = "";
    }

    function switchAuthTab(tab) {
      const isLogin = tab === "login";
      document.getElementById("tabLoginBtn").classList.toggle("active", isLogin);
      document.getElementById("tabRegisterBtn").classList.toggle("active", !isLogin);
      document.getElementById("loginForm").style.display = isLogin ? "flex" : "none";
      document.getElementById("registerForm").style.display = isLogin ? "none" : "flex";
      showAlert(document.getElementById("authModalAlert"), "", "");
    }

    async function restoreSession() {
      try {
        const res = await fetch(`${AUTH_API_BASE}/api/auth/me`, { credentials: "include" });
        if (res.ok) {
          const data = await res.json();
          state.user = data.user || null;
          await ensureCSRFToken();
          await loadProblemStatuses();
        } else {
          state.user = null;
          state.problemStatuses = {};
        }
      } catch (_) {
        state.user = null;
        state.problemStatuses = {};
      }
      renderAuthToolbar();
      renderDrawerList(drawerSearch?.value || "");
      handleRoute();
    }

    async function handleLogout() {
      try {
        await authFetch("/api/auth/logout", { method: "POST" });
      } catch (_) {}
      state.user = null;
      state.csrfToken = "";
      state.problemStatuses = {};
      renderAuthToolbar();
      renderDrawerList(drawerSearch?.value || "");
      window.location.hash = "#ide";
    }

    function formatDateTime(iso) {
      return window.i18n.formatDateTime(iso);
    }

    function statusPillClass(status) {
      const s = String(status || "").toLowerCase();
      if (s === "completed" || s === "accepted" || s === "success") return "ok";
      if (
        s === "compile_error" ||
        s === "compilation error" ||
        s === "wrong answer" ||
        s === "runtime error" ||
        s === "empty output" ||
        s === "failed" ||
        s === "error"
      ) return "err";
      return "warn";
    }

    function localizedStatus(status) {
      const raw = String(status || "").trim();
      const normalized = raw.toLowerCase().replace(/[\s-]+/g, "_");
      const keys = {
        accepted: "verdict.accepted",
        wrong_answer: "verdict.wrongAnswer",
        presentation_error: "verdict.presentationError",
        runtime_error: "verdict.runtimeError",
        time_limit_exceeded: "verdict.timeLimitExceeded",
        memory_limit_exceeded: "verdict.memoryLimitExceeded",
        output_limit_exceeded: "verdict.outputLimitExceeded",
        compilation_error: "verdict.compilationError",
        compile_error: "verdict.compileErrorStatus",
        partial_error: "verdict.partialError",
        partial: "verdict.partialError",
        empty_output: "verdict.emptyOutput",
        success: "verdict.success",
        unknown: "verdict.unknown",
        completed: "verdict.completed",
        failed: "verdict.failed",
        processing: "verdict.processing",
        ready: "admin.statusReady",
        indexing: "admin.statusIndexing",
        indexed: "admin.statusIndexed",
        error: "error.UNKNOWN",
        pending_review: "verdict.pendingReview",
        verified: "verdict.verified",
        uncertain: "verdict.uncertain",
        rejected: "verdict.rejected",
      };
      return keys[normalized] ? window.i18n.t(keys[normalized]) : (raw || window.i18n.t("verdict.unknown"));
    }

    function localizedRiskLevel(level) {
      const key = {
        low: "ai.riskLow",
        medium: "ai.riskMedium",
        high: "ai.riskHigh",
        critical: "ai.riskCritical",
      }[String(level || "").trim().toLowerCase()];
      return key ? window.i18n.t(key) : level;
    }

    function localizedTaxonomyGroup(group) {
      const key = {
        "logic & algorithm": "admin.groupLogic",
        "memory & runtime": "admin.groupMemory",
        "variables & types": "admin.groupVariables",
        "input / output": "admin.groupIO",
        "syntax & compilation": "admin.groupSyntax",
        "design & structure": "admin.groupDesign",
        special: "admin.groupSpecial",
      }[String(group || "").trim().toLowerCase()];
      return key ? window.i18n.t(key) : group;
    }

    function extractSubmissionVerdict(sub) {
      let analysis = {};
      if (sub && sub.analysis_result) {
        try {
          analysis = typeof sub.analysis_result === "string"
            ? JSON.parse(sub.analysis_result)
            : sub.analysis_result;
        } catch (_) {}
      }
      const comp = analysis.compiler || {};
      if (comp.verdict) return comp.verdict;
      if (sub?.compile_status === "compile_error" || sub?.status === "compile_error") {
        return "Compilation Error";
      }
      return sub?.status || "Unknown";
    }

    function renderLabeledErrorStats() {
      const card = document.getElementById("labeledErrorStatsCard");
      const grid = document.getElementById("labeledErrorStatsGrid");
      const empty = document.getElementById("labeledErrorStatsEmpty");
      if (!card || !grid || !empty) return;

      card.style.display = state.errorLabelSettings.show_error_labels === false ? "none" : "block";
      if (card.style.display === "none") return;

      const definitions = [
        ["compile_error", "verdict.compilationError", "var(--red)"],
        ["memory_limit_exceeded", "account.statMemoryLimitExceeded", "var(--purple, #bc8cff)"],
        ["output_limit_exceeded", "account.statOutputLimitExceeded", "var(--blue, #58a6ff)"],
        ["presentation_error", "account.statPresentationError", "var(--yellow, #d29922)"],
        ["runtime_error", "account.statRuntimeError", "var(--red)"],
        ["time_limit_exceeded", "account.statTimeLimitExceeded", "var(--yellow, #d29922)"],
        ["wrong_answer", "account.statWrongAnswer", "var(--accent)"],
      ];
      const stats = state.labeledErrorStats;
      const counts = stats && stats.counts && typeof stats.counts === "object" ? stats.counts : {};
      const percentages = stats && stats.percentages && typeof stats.percentages === "object" ? stats.percentages : {};
      const total = stats && Number.isFinite(Number(stats.total_labeled_submissions))
        ? Number(stats.total_labeled_submissions)
        : (Number(stats?.total_annotations) || 0);
      const unknownAnalyses = Number.isInteger(stats?.unknown_analysis_count)
        ? stats.unknown_analysis_count
        : 0;
      const distributionTotal = Number.isInteger(stats?.distribution_total)
        ? stats.distribution_total
        : total + unknownAnalyses;

      empty.style.display = distributionTotal > 0 ? "none" : "block";
      grid.style.display = "grid";
      grid.innerHTML = definitions.map(([labelId, labelKey, color]) => {
        const count = Number.isInteger(counts[labelId]) ? counts[labelId] : 0;
        const percentage = distributionTotal > 0 && Number.isFinite(Number(percentages[labelId]))
          ? Number(percentages[labelId]).toFixed(1)
          : "0";
        return `
          <div class="stat-box">
            <div class="stat-label" style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
              <span>${escapeHtml(window.i18n.t(labelKey))}</span>
              <span class="status-pill warn" style="font-size:11px;">${escapeHtml(percentage)}%</span>
            </div>
            <div class="stat-val" style="color:${color};">${window.i18n.formatNumber(count)}</div>
          </div>
        `;
      }).join("") + `
        <div class="stat-box">
          <div class="stat-label" style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
            <span>${escapeHtml(window.i18n.t("account.statUnknownOther"))}</span>
            <span class="status-pill warn" style="font-size:11px;">${distributionTotal > 0 && Number.isFinite(Number(percentages.unknown_other)) ? Number(percentages.unknown_other).toFixed(1) : "0"}%</span>
          </div>
          <div class="stat-val" style="color:var(--text-muted);">${window.i18n.formatNumber(unknownAnalyses)}</div>
        </div>
      `;
    }

    async function loadLabeledErrorStats() {
      if (!state.user) {
        state.labeledErrorStats = null;
        renderLabeledErrorStats();
        return;
      }
      try {
        const res = await authFetch("/api/submissions/labeled-error-stats");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        state.labeledErrorStats = data && typeof data === "object" ? data : null;
      } catch (_) {
        state.labeledErrorStats = null;
      }
      renderLabeledErrorStats();
    }

    async function loadAccountPage() {
      const t = window.i18n.t;
      if (!state.user) {
        window.location.hash = "#ide";
        openAuthModal("login", t("result.needLoginSubmit"));
        return;
      }

      document.getElementById("acctUsername").textContent = state.user.username || "—";
      document.getElementById("acctEmail").textContent = state.user.email || t("common.none");
      document.getElementById("acctCreatedAt").textContent = formatDateTime(state.user.created_at);

      const showToggle = document.getElementById("toggleShowErrorLabels");
      const onlyToggle = document.getElementById("toggleOnlyLineEvidence");
      try {
        const settingsRes = await authFetch("/api/account/error-label-settings");
        if (settingsRes.ok) {
          const settings = await settingsRes.json();
          state.errorLabelSettings = settings;
          if (showToggle) showToggle.checked = settings.show_error_labels !== false;
          if (onlyToggle) onlyToggle.checked = settings.only_with_line_evidence === true;
        }
      } catch (_) {}
      renderLabeledErrorStats();

      const saveErrorLabelSettings = async () => {
        if (!showToggle || !onlyToggle) return;
        const settings = {
          show_error_labels: showToggle.checked,
          only_with_line_evidence: onlyToggle.checked,
        };
        state.errorLabelSettings = settings;
        renderLabeledErrorStats();
        try {
          localStorage.setItem("errorLabelSettings", JSON.stringify(settings));
          await authFetch("/api/account/error-label-settings", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(settings),
          });
        } catch (_) {}
      };
      showToggle?.addEventListener("change", saveErrorLabelSettings);
      onlyToggle?.addEventListener("change", saveErrorLabelSettings);

      try {
        const statsRes = await authFetch("/api/submissions/stats");
        if (statsRes.ok) {
          const stats = await statsRes.json();
          document.getElementById("statTotal").textContent = window.i18n.formatNumber(stats.total ?? 0);
          document.getElementById("statAccepted").textContent = window.i18n.formatNumber(stats.accepted ?? 0);
          document.getElementById("statIncorrect").textContent = window.i18n.formatNumber(stats.incorrect ?? 0);
          document.getElementById("statCompileErrors").textContent = window.i18n.formatNumber(stats.compile_errors ?? 0);
        }
      } catch (_) {}

      await loadLabeledErrorStats();
      await loadSubmissionHistory();
      await initAdminSection();
    }

    async function loadSubmissionHistory() {
      const alertEl = document.getElementById("histAlert");
      showAlert(alertEl, "", "");

      const status = document.getElementById("histStatusFilter").value;
      const search = document.getElementById("histSearch").value.trim().toLowerCase();
      const sort = document.getElementById("histSort").value;

      const params = new URLSearchParams({
        page: String(state.historyPage),
        limit: String(state.historyLimit),
      });
      if (status) params.set("status", status);

      try {
        const res = await authFetch(`/api/submissions?${params.toString()}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        let items = Array.isArray(data.submissions) ? data.submissions : [];

        if (search) {
          items = items.filter((it) =>
            String(it.problem_id || "").toLowerCase().includes(search) ||
            String(it.id || "").includes(search)
          );
        }
        if (sort === "oldest") {
          items = items.slice().reverse();
        }

        state.historyTotal = data.total ?? items.length;
        state.historyItems = items;
        renderHistoryTable(items);
      } catch (err) {
        showAlert(alertEl, "error", `${window.i18n.t("error.UNKNOWN")} (${err.message})`);
      }
    }

    const OWEN_CONCRETE_LABELS = new Set(["wrong_answer", "runtime_error", "time_limit_exceeded"]);

    function hasValidOwenConclusion(sub) {
      if (!sub || typeof sub !== "object") return false;
      if (sub.hide_model_predictions === true) return true;
      const pred = String(sub.owen_prediction || sub.owen_label || "").trim().toLowerCase();
      return OWEN_CONCRETE_LABELS.has(pred);
    }

    function renderHistoryTable(items) {
      const t = window.i18n.t;
      const tbody = document.getElementById("histTableBody");
      const totalPages = Math.max(1, Math.ceil((state.historyTotal || 0) / state.historyLimit));
      document.getElementById("histPageInfo").textContent = t("common.pageOf", {
        page: state.historyPage,
        totalPages,
        total: window.i18n.formatNumber(state.historyTotal),
      });
      document.getElementById("btnHistPrev").disabled = state.historyPage <= 1;
      document.getElementById("btnHistNext").disabled = state.historyPage >= totalPages;

      if (!items.length) {
        tbody.innerHTML = `<tr><td colspan="6" style="color: var(--text-muted); text-align: center;">${escapeHtml(t("account.emptyHistory"))}</td></tr>`;
        return;
      }

      tbody.innerHTML = items.map((s) => {
        const verdict = extractSubmissionVerdict(s);
        const compileAndPipe = `${localizedStatus(s.compile_status || "—")} (${localizedStatus(s.status || "—")})`;
        const owenConcluded = hasValidOwenConclusion(s);
        const displayLabel = owenConcluded
          ? (s.owen_prediction || s.owen_label || s.final_diagnostic_label || s.final_label || "")
          : (s.final_diagnostic_label || s.final_label || s.current_label || "");
        const displaySource = owenConcluded
          ? "OWEN"
          : (s.final_label_source
            || (s.label_source === "owen" ? "OWEN" : s.label_source === "models" ? "CONSENSUS" : ""));
        const currentLabel = displayLabel
          ? `<div class="ai-review-meta">${escapeHtml(t("detail.currentLabel"))}: ${escapeHtml(displayLabel)}${displaySource ? ` · ${escapeHtml(displaySource)}` : ""}</div>`
          : "";
        return `
          <tr>
            <td>#${s.id}</td>
            <td><span class="prob-id-badge">${escapeHtml(s.problem_id || "")}</span></td>
            <td>${escapeHtml(formatDateTime(s.created_at))}</td>
            <td><span class="status-pill ${statusPillClass(verdict)}">${escapeHtml(localizedStatus(verdict))}</span></td>
            <td style="font-size: 12px; color: var(--text-secondary);">${escapeHtml(compileAndPipe)}${currentLabel}</td>
            <td><button class="btn" onclick="window.location.hash='#submission/${s.id}'" style="height: 28px; font-size: 12px;">${escapeHtml(t("common.view"))}</button></td>
          </tr>
        `;
      }).join("");
    }

    function renderOwenRagReportHtml(report) {
      const t = window.i18n.t;
      const lang = window.i18n.getLang();
      if (!report || typeof report !== "object") {
        return `<div style="color: var(--text-muted); font-size: 13px;">${escapeHtml(t("detail.noOwenData"))}</div>`;
      }
      const currentLabel = report.current_label || "";
      const labels = deduplicateOwenLabels(Array.isArray(report.labels) ? report.labels : [])
        .filter((label) => !(currentLabel && label.label_id === "UNKNOWN_OR_INSUFFICIENT_INFO"));
      const annotations = Array.isArray(report.error_annotations) ? report.error_annotations : [];
      const matchedAnnotationIndexes = new Set();
      const stateText = !currentLabel && report.analysis_status === "error"
        ? t("ai.errorTitle")
        : !currentLabel && report.analysis_status === "unknown"
          ? t("ai.insufficientEvidence")
          : t("ai.reviewCompleted");
      const verifiedCount = labels.filter((label) =>
        label.is_verified_ground_truth === true || label.verification_status === "VERIFIED"
      ).length;
      const groups = [...new Set(labels.map((label) => label.group_name).filter(Boolean))];
      const statusClass = !currentLabel && report.analysis_status === "error" ? "err" : "ok";
      const primaryLabel = report.final_label || currentLabel || report.primary_label || "";
      const primaryLabelName = primaryLabel ? (localizedStatus(primaryLabel) || primaryLabel) : "";
      const primaryLabelSource = report.final_label_source
        || (report.label_source === "models"
          ? "CONSENSUS"
          : report.label_source === ""
            ? t("detail.labelSourceRunner")
            : (report.label_source === "owen" || report.primary_label ? "OWEN" : ""));
      const isAcceptedReport = report.skip_reason === "official_accepted_verdict"
        || String(state.lastRunResult?.verdict || "").toLowerCase() === "accepted";
      const showPrimaryLabel = primaryLabel && !(isAcceptedReport && String(primaryLabel).toLowerCase() === "unknown");
      const primaryLabelHtml = showPrimaryLabel
        ? `<div class="ai-review-meta" style="margin-top:8px;"><strong>${escapeHtml(t("detail.currentLabel"))}:</strong> <span class="status-pill">${escapeHtml(primaryLabelName)}</span>${primaryLabelSource ? ` <span class="ai-review-meta">(${escapeHtml(primaryLabelSource)})</span>` : ""}${report.primary_label_evidence && (!report.current_label || report.current_label === report.primary_label) ? `<div>${escapeHtml(report.primary_label_evidence)}</div>` : ""}</div>`
        : "";
      const groupTags = groups.map((group) => `
        <span class="ai-review-tag">${escapeHtml(localizedTaxonomyGroup(group))}</span>
      `).join("");

      const labelsHtml = labels.map((label) => {
        const labelLines = Array.isArray(label.suspected_lines) ? label.suspected_lines : [];
        const matchingAnnotations = annotations.filter((annotation, index) => {
          const start = Number(annotation.line_start);
          const end = Number(annotation.line_end);
          const matchesLine = Number.isFinite(start) && Number.isFinite(end)
            && labelLines.some((line) => line >= start && line <= end);
          if (matchesLine) matchedAnnotationIndexes.add(index);
          return matchesLine;
        });
        const annotationDetails = matchingAnnotations.map((annotation) => `
          <div class="ai-review-meta">
            ${escapeHtml(t("ai.savedAnnotation"))} (${escapeHtml(annotation.label_id || "")}): ${escapeHtml(annotation.reason || "—")}
          </div>
        `).join("");
        const isCompilerConfirmed = label.evidence_source === "compiler_diagnostic";
        const isVerified = label.is_verified_ground_truth === true || label.verification_status === "VERIFIED";
        const certaintyText = isVerified
          ? t("ai.reviewVerified")
          : isCompilerConfirmed
            ? t("ai.confirmedByCompiler")
            : label.certainty_level === "potential_issue"
              ? t("ai.reviewPotentialUnverified")
              : t("ai.reviewUnverified");
        const certaintyClass = isVerified ? "ok" : isCompilerConfirmed ? "" : "warn";
        const displayName = lang === "en"
          ? (label.name_en || label.name_vi || label.label_id)
          : (label.name_vi || label.name_en || label.label_id);
        const linesText = labelLines.length
          ? `${t("ai.reviewLine")} ${labelLines.join(", ")}`
          : "";
        const sourceText = isCompilerConfirmed
          ? t("ai.reviewEvidenceSourceCompiler")
          : t("ai.reviewEvidenceSourceOwen");
        const evidence = String(label.evidence || "").trim();
        const evidenceHtml = evidence.length > 320
          ? `<pre class="ai-review-evidence-preview">${escapeHtml(evidence.slice(0, 320))}…</pre>
             <details class="ai-review-evidence-details">
               <summary>${escapeHtml(t("ai.reviewShowFull"))}</summary>
               <pre class="ai-review-evidence">${escapeHtml(evidence)}</pre>
             </details>`
          : `<pre class="ai-review-evidence">${escapeHtml(evidence || "—")}</pre>`;
        const severity = label.severity
          ? `<span class="ai-review-tag">${escapeHtml(t("ai.reviewSeverity"))}: ${escapeHtml(localizedRiskLevel(label.severity))}</span>`
          : "";
        const issueClass = isVerified ? "is-verified" : isCompilerConfirmed ? "is-compiler" : "";
        return `
          <article class="ai-review-issue ${issueClass}">
            <header class="ai-review-issue-header">
              <div class="ai-review-issue-title">
                ${escapeHtml(displayName || label.label_id || t("common.unknown"))}
                <span class="ai-review-code">${escapeHtml(label.label_id || "")}</span>
              </div>
              <div class="ai-review-issue-meta">
                <span class="status-pill ${certaintyClass}">${escapeHtml(certaintyText)}</span>
                ${severity}
                ${linesText ? `<span class="ai-review-tag">${escapeHtml(linesText)}</span>` : ""}
              </div>
            </header>
            <section class="ai-review-section">
              <div class="ai-review-section-title">${escapeHtml(t("ai.evidence"))} <span class="ai-review-source">${escapeHtml(sourceText)}</span></div>
              ${evidenceHtml}
            </section>
            <section class="ai-review-section">
              <div class="ai-review-section-title">${escapeHtml(t("ai.reviewDetails"))}</div>
              <div class="ai-review-explanation">${formatAiInlineText(label.explanation)}</div>
              ${annotationDetails}
            </section>
            ${label.suggested_fix ? `
              <section class="ai-review-section">
                <div class="ai-review-section-title">${escapeHtml(t("ai.suggestedFix"))}</div>
                <div class="ai-review-fix">${formatAiInlineText(label.suggested_fix)}</div>
              </section>
            ` : ""}
          </article>
        `;
      }).join("");

      const unmatchedAnnotations = annotations.filter((_, index) => !matchedAnnotationIndexes.has(index));
      const noIssue = report.analysis_status === "no_error" || (labels.length > 0 && labels.every((label) =>
        label.label_id === "QUALITY_NO_ERROR" || label.label_id === "UNKNOWN_OR_INSUFFICIENT_INFO"
      ));
      const emptyHtml = labels.length
        ? ""
        : `<div class="ai-review-empty ${noIssue || isAcceptedReport ? "is-positive" : ""}">${escapeHtml(
            isAcceptedReport
              ? t("ai.reviewAcceptedNotice")
              : (noIssue ? t("ai.reviewNoIssuesNotice") : t("ai.noLabels"))
          )}</div>`;
      const unmatchedHtml = unmatchedAnnotations.length
        ? `<div>${renderErrorAnnotationsHtml(unmatchedAnnotations, false)}</div>`
        : "";

      return `
        <div class="ai-review">
          <header class="ai-review-header">
            <div>
              <div class="ai-review-title"><span aria-hidden="true">✦</span> ${escapeHtml(t("ai.reviewTitle"))}</div>
              <div class="ai-review-subtitle">Owen + RAG</div>
              <div class="ai-review-disclaimer">${escapeHtml(t("ai.unverifiedNotice"))}</div>
            </div>
            <div class="ai-review-header-meta">
              <span class="status-pill ${statusClass}">${escapeHtml(stateText)}</span>
              ${typeof report.analysis_time_ms === "number" && Number.isFinite(report.analysis_time_ms) ? `<span class="ai-review-meta">${escapeHtml(String(report.analysis_time_ms))} ms</span>` : ""}
              <button class="btn btn-run" id="btnAiErrorAnalysis" style="height:28px; font-size:11px;" ${state.aiLoading ? "disabled" : ""}>${escapeHtml(t("ai.rerun"))}</button>
            </div>
          </header>
          <section class="ai-review-assessment">
            <div class="ai-review-eyebrow">${escapeHtml(t("ai.reviewOverall"))}</div>
            <div class="ai-review-assessment-text">${formatAiInlineText(
              isAcceptedReport
                ? t("ai.reviewAcceptedNotice")
                : (report.overall_assessment_key
                    ? t(report.overall_assessment_key)
                    : report.overall_assessment || t("ai.reviewNoIssuesNotice"))
            )}</div>
            ${primaryLabelHtml}
            ${report.rag_warning ? `<div class="ai-review-meta" style="margin-top:6px; color:var(--yellow, #d29922);">${escapeHtml(report.rag_warning)}</div>` : ""}
            ${groupTags || verifiedCount ? `
              <div class="ai-review-tags">
                ${groupTags}
                ${verifiedCount ? `<span class="ai-review-tag">${escapeHtml(t("ai.reviewVerified"))}: ${verifiedCount}</span>` : ""}
              </div>
            ` : ""}
          </section>
          <section>
            <div class="ai-review-eyebrow">${escapeHtml(t("ai.reviewDetails"))}</div>
            <div class="ai-review">${labelsHtml || emptyHtml}${unmatchedHtml}</div>
          </section>
          ${renderRagReferencesHtml(labels, t)}
        </div>
      `;
    }

    function formatAiInlineText(value) {
      return escapeHtml(String(value || "—")).replace(/`([^`]+)`/g, "<code>$1</code>");
    }

    function renderRagReferencesHtml(labels, translate) {
      const references = new Map();
      labels.forEach((label) => {
        (Array.isArray(label.rag_references) ? label.rag_references : []).forEach((reference) => {
          const key = ragReferenceIdentity(reference);
          const existing = references.get(key);
          const labelIds = new Set([
            ...(existing?.label_ids || (existing?.label_id ? [existing.label_id] : [])),
            ...(label.label_id ? [label.label_id] : []),
          ]);
          if (!existing) {
            references.set(key, { ...reference, label_id: label.label_id || "", label_ids: [...labelIds] });
          } else {
            const keepCandidate = ragReferenceScore(reference) > ragReferenceScore(existing);
            references.set(key, {
              ...(keepCandidate ? reference : existing),
              label_id: [...labelIds][0] || "",
              label_ids: [...labelIds],
            });
          }
        });
      });
      const items = [...references.values()].sort((left, right) => {
        return ragReferenceScore(right) - ragReferenceScore(left);
      });
      const itemsHtml = items.length
        ? items.map((reference) => {
            const filename = reference.filename || translate("common.unknown");
            const score = typeof reference.score === "number"
              ? `<span class="ai-review-meta">${escapeHtml(translate("ai.score"))}: ${escapeHtml(String(reference.score))}</span>`
              : "";
            const metadata = reference.metadata && typeof reference.metadata === "object"
              ? Object.entries(reference.metadata).slice(0, 3).map(([key, value]) => {
                  if (value === null || ["string", "number", "boolean"].includes(typeof value)) {
                    return `${escapeHtml(key)}: ${escapeHtml(String(value))}`;
                  }
                  return "";
                }).filter(Boolean).join(" · ")
              : "";
            const labelIds = Array.isArray(reference.label_ids) ? reference.label_ids : [];
            const labelBadges = labelIds.map((labelId) =>
              `<span class="ai-review-code">${escapeHtml(labelId)}</span>`
            ).join(" ");
            return `
              <article class="ai-review-reference">
                <div class="ai-review-reference-heading">
                  <span><strong>${escapeHtml(filename)}</strong> ${labelBadges}</span>
                  ${score}
                </div>
                <div class="ai-review-reference-content">${escapeHtml(reference.content || "—")}</div>
                <details class="ai-review-reference-full">
                  <summary>${escapeHtml(translate("ai.reviewReadMore"))}</summary>
                  <div>${escapeHtml(reference.content || "—")}</div>
                </details>
                ${metadata ? `<div class="ai-review-meta" style="padding:0 9px 8px;">${metadata}</div>` : ""}
              </article>
            `;
          }).join("")
        : `<div class="ai-review-meta">${escapeHtml(translate("ai.reviewNoReferences"))}</div>`;
      return `
        <details class="ai-review-references">
          <summary>
            <span>${escapeHtml(translate("ai.reviewKnowledgeBase"))}</span>
            <span class="ai-review-code">RAG</span>
            <span class="ai-review-meta">${items.length}</span>
          </summary>
          <div class="ai-review-reference-list">${itemsHtml}</div>
        </details>
      `;
    }

    function deduplicateOwenLabels(labels) {
      const unique = new Map();
      labels.forEach((label) => {
        const lineKey = Array.isArray(label.suspected_lines)
          ? [...new Set(label.suspected_lines)].sort((a, b) => a - b).join(",")
          : "";
        const evidenceKey = String(label.evidence || "").trim().toLowerCase();
        const key = `${label.label_id || ""}|${lineKey || evidenceKey}`;
        const previous = unique.get(key);
        if (!previous) {
          unique.set(key, label);
          return;
        }
        const compilerConfirmed = previous.evidence_source === "compiler_diagnostic"
          || label.evidence_source === "compiler_diagnostic";
        const compilerEvidence = label.evidence_source === "compiler_diagnostic"
          ? label.evidence
          : previous.evidence;
        const refs = mergeRagReferences(
          previous.rag_references || [],
          label.rag_references || [],
        );
        unique.set(key, {
          ...previous,
          ...label,
          evidence: compilerEvidence || previous.evidence || label.evidence,
          explanation: previous.explanation || label.explanation,
          suggested_fix: previous.suggested_fix || label.suggested_fix,
          certainty_level: compilerConfirmed ? "confirmed_by_compiler" : (label.certainty_level || previous.certainty_level),
          evidence_source: compilerConfirmed ? "compiler_diagnostic" : (label.evidence_source || previous.evidence_source),
          rag_references: refs,
        });
      });
      return [...unique.values()];
    }

    function ragReferenceIdentity(reference) {
      if (reference.document_id) return `document:${reference.document_id}`;
      if (reference.chunk_id) return `chunk:${reference.chunk_id}`;
      const filename = String(reference.filename || "").trim().toLowerCase();
      const content = String(reference.content || "").replace(/\s+/g, " ").trim().toLowerCase();
      return `fallback:${filename}|${content}`;
    }

    function ragReferenceScore(reference) {
      return typeof reference.score === "number" && Number.isFinite(reference.score)
        ? reference.score
        : Number.NEGATIVE_INFINITY;
    }

    function mergeRagReferences(...referenceLists) {
      const merged = new Map();
      referenceLists.flat().forEach((reference) => {
        const key = ragReferenceIdentity(reference);
        const previous = merged.get(key);
        if (!previous || ragReferenceScore(reference) > ragReferenceScore(previous)) {
          merged.set(key, reference);
        }
      });
      return [...merged.values()].sort((left, right) => {
        return ragReferenceScore(right) - ragReferenceScore(left);
      });
    }

    function renderErrorAnnotationsHtml(annotations, onlyWithLines) {
      const names = {
        accepted: window.i18n.t("verdict.accepted"),
        wrong_answer: window.i18n.t("annotation.wrongAnswer"),
        presentation_error: window.i18n.t("annotation.presentationError"),
        runtime_error: window.i18n.t("annotation.runtimeError"),
        time_limit_exceeded: window.i18n.t("annotation.timeLimitExceeded"),
        memory_limit_exceeded: window.i18n.t("annotation.memoryLimitExceeded"),
        output_limit_exceeded: window.i18n.t("annotation.outputLimitExceeded"),
      };
      let items = Array.isArray(annotations) ? annotations : [];
      if (onlyWithLines) {
        items = items.filter((a) => Number.isInteger(a.line_start) && Number.isInteger(a.line_end));
      }
      if (!items.length) {
        return `<div style="color: var(--text-muted);">${escapeHtml(window.i18n.t("annotation.none"))}</div>`;
      }
      return items.map((a) => {
        const lineText = a.line_start && a.line_end
          ? `${window.i18n.t("annotation.line")} ${a.line_start}${a.line_end !== a.line_start ? `–${a.line_end}` : ""}`
          : window.i18n.t("annotation.lineUnknown");
        return `
          <div class="stat-box" style="margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap;">
              <strong>${escapeHtml(names[a.label_id] || a.label_id)}</strong>
              <code style="color:var(--text-muted);">${escapeHtml(a.evidence_source === "compiler_diagnostic" ? window.i18n.t("ai.reviewEvidenceSourceCompiler") : window.i18n.t("ai.reviewEvidenceSourceOwen"))}</code>
            </div>
            <div style="margin-top:6px; font-size:12.5px;"><strong>${escapeHtml(window.i18n.t("annotation.where"))}</strong> ${escapeHtml(lineText)}</div>
            <div style="margin-top:4px; font-size:12.5px;"><strong>${escapeHtml(window.i18n.t("annotation.reason"))}</strong> ${escapeHtml(a.reason || window.i18n.t("annotation.noExplanation"))}</div>
            <div style="margin-top:4px; font-size:12px; color:var(--text-muted);">${escapeHtml(a.confidence_note || "")}</div>
          </div>
        `;
      }).join("");
    }

    function renderSubmissionSourceWithAnnotations(sourceCode, annotations) {
      const ranges = (Array.isArray(annotations) ? annotations : [])
        .filter((a) => Number.isInteger(a.line_start) && Number.isInteger(a.line_end));
      return (sourceCode || "").replace(/\r\n/g, "\n").split("\n").map((line, index) => {
        const lineNumber = index + 1;
        const highlighted = ranges.some((a) => lineNumber >= a.line_start && lineNumber <= a.line_end);
        const style = highlighted ? ` style="background:rgba(255,77,79,.16); border-left:3px solid var(--red);"` : "";
        return `<span${style}><code style="display:inline-block; width:42px; color:var(--text-muted);">${lineNumber}</code>${escapeHtml(line || " ")}</span>`;
      }).join("<br>");
    }

    async function loadSubmissionDetail(id) {
      const t = window.i18n.t;
      if (!state.user) {
        window.location.hash = "#ide";
        openAuthModal("login", t("result.needLoginSubmit"));
        return;
      }
      const alertEl = document.getElementById("detailAlert");
      showAlert(alertEl, "", "");
      document.getElementById("detailHeading").textContent = t("detail.headingWithId", { id });
      document.getElementById("detailSubheading").textContent = t("common.loading");

      try {
        const res = await authFetch(`/api/submissions/${id}`);
        if (res.status === 404) {
          showAlert(alertEl, "error", t("error.INVALID_INPUT"));
          return;
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const sub = data.submission;
        let analysis = {};
        if (sub.analysis_result) {
          try { analysis = JSON.parse(sub.analysis_result); } catch (_) {}
        }

        document.getElementById("detailHeading").textContent = `${t("detail.headingWithId", { id: sub.id })} — ${sub.problem_id}`;
        document.getElementById("detailSubheading").textContent = `${t("detail.subtitle", { problem: sub.problem_id, time: formatDateTime(sub.created_at) })} | ${sub.language} | ${localizedStatus(sub.status)}`;

        const comp = analysis.compiler || {};
        const verdict = comp.verdict || sub.compile_status || sub.status;
        const badge = document.getElementById("detailVerifiedBadge");
        badge.textContent = localizedStatus(verdict);
        badge.className = `status-pill ${statusPillClass(verdict)}`;

        const diagList = Array.isArray(comp.diagnostics) && comp.diagnostics.length
          ? `<pre class="code-readonly" style="margin-top:8px; color:#ff9c9e;">${escapeHtml(comp.diagnostics.join("\n"))}</pre>`
          : `<div style="margin-top:6px; color: var(--text-muted);">${escapeHtml(t("common.none"))}</div>`;
        const execVerdict = sub.execution_verdict || verdict;
        const verdictSourceRaw = analysis.verdict_source || comp.verdict_source || "";
        const verdictSourceDisplay = {
          judge: "Online Judge",
          compiler: "Compiler",
          output_checker: "Output Checker",
          runtime_monitor: "Runtime Monitor",
          memory_monitor: "Memory Monitor",
          output_monitor: "Output Monitor",
          internal_error: "Internal Error",
        }[String(verdictSourceRaw).toLowerCase()] || (verdictSourceRaw || "Online Judge");
        const owenConcluded = hasValidOwenConclusion(sub);
        const displayFinalLabel = owenConcluded
          ? (sub.owen_prediction || sub.owen_label || sub.final_diagnostic_label || sub.final_label || "")
          : (sub.final_diagnostic_label || sub.final_label || sub.current_label || "");
        const displayFinalSource = owenConcluded
          ? "Owen"
          : (sub.final_label_source === "CONSENSUS" || sub.label_source === "models"
            ? "3-Model Consensus"
            : (sub.final_label_source || "Unresolved"));
        const normExec = String(execVerdict || "").toLowerCase().replace(/[-\s]+/g, "_");
        const normDiag = String(displayFinalLabel || "").toLowerCase().replace(/[-\s]+/g, "_");
        const hasDisagreement = Boolean(displayFinalLabel && owenConcluded && normExec && normDiag && normExec !== normDiag && !normExec.startsWith("compil"));
        const disagreementBanner = hasDisagreement
          ? `<div class="ai-review-meta" style="margin-top:6px; padding:6px 8px; border-left:3px solid var(--yellow, #d29922); background: rgba(210,153,34,0.08);"><strong>Lưu ý:</strong> Chẩn đoán AI (<code>${escapeHtml(displayFinalLabel)}</code>) khác với Execution Verdict chính thức (<code>${escapeHtml(execVerdict)}</code>). Kết quả từ ${escapeHtml(verdictSourceDisplay)} luôn được giữ làm verdict chính thức.</div>`
          : "";
        const hasModelLabels = !owenConcluded && Boolean(sub.astnn_label || sub.codebert_label || sub.classifier_label);
        const consensusBox = hasModelLabels
          ? `<div style="margin-top:8px; padding:8px 10px; border:1px solid var(--border); border-radius:6px; font-size:12px;">
              <div><strong>Three-Model Consensus:</strong> <span class="status-pill">${escapeHtml(sub.consensus_status || "ABSTAIN")}</span>${sub.consensus_label ? ` → <code>${escapeHtml(sub.consensus_label)}</code>` : ""}</div>
              <div style="margin-top:4px; color:var(--text-secondary);">ASTNN: <code>${escapeHtml(sub.astnn_label || "—")}</code> | CodeBERT: <code>${escapeHtml(sub.codebert_label || "—")}</code> | CodeClassifier: <code>${escapeHtml(sub.classifier_label || "—")}</code></div>
            </div>`
          : "";
        const owenEvidenceLine = owenConcluded && sub.owen_evidence_summary
          ? `<div class="ai-review-meta" style="margin-top:4px;"><strong>Owen Evidence:</strong> ${escapeHtml(sub.owen_evidence_summary)}</div>`
          : "";
        const currentLabelInfo = displayFinalLabel
          ? `<div style="margin-top:6px;"><strong>AI Diagnostic Label:</strong> <code>${escapeHtml(displayFinalLabel)}</code> · <strong>Nguồn chẩn đoán:</strong> <span>${escapeHtml(displayFinalSource)}</span></div>${owenEvidenceLine}${disagreementBanner}`
          : `<div class="ai-review-meta" style="margin-top:6px;"><strong>AI Diagnostic Label:</strong> ${escapeHtml(analysis.model_label_status === "accepted_no_error" ? "None (Accepted)" : t("detail.noModelConsensus"))}</div>`;
        const metricsParts = [
          `<strong>${escapeHtml(t("detail.execTime"))}</strong> ${comp.execution_time_ms ?? 0} ms`,
          comp.peak_memory_kb ? `<strong>Peak Memory:</strong> ${(comp.peak_memory_kb / 1024).toFixed(1)} MB` : "",
          comp.output_size_bytes ? `<strong>Output Size:</strong> ${comp.output_size_bytes} B` : "",
          (comp.time_limit_ms || comp.memory_limit_kb) ? `<strong>Limits:</strong> ${comp.time_limit_ms ? (comp.time_limit_ms / 1000) + "s" : "—"} | ${comp.memory_limit_kb ? Math.round(comp.memory_limit_kb / 1024) + "MB" : "—"}` : "",
          comp.termination_reason ? `<strong>Reason:</strong> <code>${escapeHtml(comp.termination_reason)}</code>` : "",
        ].filter(Boolean).join(" | ");
        document.getElementById("detailCompilerBox").innerHTML = `
          <div><strong>Execution Verdict:</strong> <code>${escapeHtml(execVerdict)}</code> · <strong>${escapeHtml(t("detail.verdictSource"))}</strong> <span>${escapeHtml(verdictSourceDisplay)}</span> | ${escapeHtml(t("detail.compileStatus"))} <strong>${escapeHtml(localizedStatus(comp.status || sub.compile_status || "—"))}</strong></div>
          <div style="margin-top:4px; font-size:12px; color:var(--text-secondary);">${metricsParts}</div>
          ${consensusBox}
          ${currentLabelInfo}
          ${diagList}
        `;

        const mv = analysis.model_version || {};
        const mvText = [
          mv.owen ? `${t("detail.modelOwen")} ${mv.owen}` : "",
          mv.taxonomy ? `${t("detail.modelTaxonomy")} ${mv.taxonomy}` : "",
          !owenConcluded && sub.model_version ? `${t("detail.modelClassifierModels")} ${sub.model_version}` : "",
          analysis.pipeline_version ? `${t("detail.modelPipeline")} ${analysis.pipeline_version}` : "",
        ].filter(Boolean).join(" | ");
        document.getElementById("detailModelVersions").textContent = mvText || (!owenConcluded ? (sub.model_version || "") : "");

        let annotations = [];
        try {
          const settingsRes = await authFetch("/api/account/error-label-settings");
          if (settingsRes.ok) {
            state.errorLabelSettings = await settingsRes.json();
          }
        } catch (_) {}
        try {
          const annotationsRes = await authFetch(`/api/submissions/${id}/annotations`);
          if (annotationsRes.ok) {
            const annotationData = await annotationsRes.json();
            annotations = Array.isArray(annotationData.error_annotations) ? annotationData.error_annotations : [];
          }
        } catch (_) {}

        const showErrorLabels = state.errorLabelSettings.show_error_labels !== false;
        const onlyWithLines = state.errorLabelSettings.only_with_line_evidence === true;
        const errorLabelsCard = document.getElementById("detailErrorLabelsCard");
        if (errorLabelsCard) errorLabelsCard.style.display = showErrorLabels ? "block" : "none";
        if (showErrorLabels) {
          document.getElementById("detailModelsGrid").innerHTML = `
            ${renderErrorAnnotationsHtml(annotations, onlyWithLines)}
          `;
        } else {
          document.getElementById("detailModelsGrid").innerHTML = "";
        }

        const errCard = document.getElementById("detailErrorSummaryCard");
        if (sub.error_summary) {
          errCard.style.display = "block";
          document.getElementById("detailErrorSummary").textContent = sub.error_summary;
        } else {
          errCard.style.display = "none";
        }

        document.getElementById("detailSourceCode").innerHTML =
          showErrorLabels
            ? renderSubmissionSourceWithAnnotations(sub.source_code || "", onlyWithLines ? annotations.filter((a) => a.line_start && a.line_end) : annotations)
            : escapeHtml(sub.source_code || "").replace(/\r\n/g, "\n").replace(/\n/g, "<br>");
      } catch (err) {
        showAlert(alertEl, "error", `${t("detail.loadFailed")} ${err.message}`);
      }
    }

    function handleRoute() {
      const hash = window.location.hash || "#ide";
      const workspaceEl = document.getElementById("workspace");
      const accountEl = document.getElementById("accountView");
      const detailEl = document.getElementById("submissionDetailView");

      workspaceEl.style.display = "none";
      accountEl.classList.remove("active");
      detailEl.classList.remove("active");

      if (hash === "#account") {
        cancelPendingAiRequest();
        accountEl.classList.add("active");
        loadAccountPage();
      } else if (hash.startsWith("#submission/")) {
        cancelPendingAiRequest();
        const id = hash.slice("#submission/".length);
        detailEl.classList.add("active");
        loadSubmissionDetail(id);
      } else {
        workspaceEl.style.display = "flex";
      }
    }

    window.addEventListener("hashchange", handleRoute);

    // Event bindings for Auth, Account, Modals & History
    document.getElementById("btnOpenAuth").addEventListener("click", () => openAuthModal("login"));
    document.getElementById("btnCloseAuthModal").addEventListener("click", closeAuthModal);
    document.getElementById("tabLoginBtn").addEventListener("click", () => switchAuthTab("login"));
    document.getElementById("tabRegisterBtn").addEventListener("click", () => switchAuthTab("register"));
    document.getElementById("linkToRegister").addEventListener("click", (e) => { e.preventDefault(); switchAuthTab("register"); });
    document.getElementById("linkToLogin").addEventListener("click", (e) => { e.preventDefault(); switchAuthTab("login"); });

    document.getElementById("btnUserMenu").addEventListener("click", (e) => {
      e.stopPropagation();
      document.getElementById("userDropdown").classList.toggle("open");
    });
    document.addEventListener("click", () => document.getElementById("userDropdown").classList.remove("open"));
    document.getElementById("btnMenuAccount").addEventListener("click", () => {
      document.getElementById("userDropdown").classList.remove("open");
      window.location.hash = "#account";
    });
    document.getElementById("btnMenuLogout").addEventListener("click", handleLogout);
    document.getElementById("btnAccountLogout").addEventListener("click", handleLogout);
    document.getElementById("btnBackToIdeFromAccount").addEventListener("click", () => { window.location.hash = "#ide"; });
    document.getElementById("btnBackToIdeFromDetail").addEventListener("click", () => { window.location.hash = "#ide"; });
    document.getElementById("btnBackToAccount").addEventListener("click", () => { window.location.hash = "#account"; });

    document.getElementById("btnOpenChangePassword").addEventListener("click", () => {
      showAlert(document.getElementById("changePwdAlert"), "", "");
      document.getElementById("changePasswordModal").classList.add("open");
    });
    document.getElementById("btnCloseChangePwdModal").addEventListener("click", () => {
      document.getElementById("changePasswordModal").classList.remove("open");
    });

    document.getElementById("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const t = window.i18n.t;
      const alertEl = document.getElementById("authModalAlert");
      const btn = document.getElementById("btnLoginSubmit");
      const identifier = document.getElementById("loginIdentifier").value.trim();
      const password = document.getElementById("loginPassword").value;

      if (!identifier || !password) {
        showAlert(alertEl, "error", t("error.INVALID_INPUT"));
        return;
      }

      btn.disabled = true;
      btn.textContent = t("auth.loggingIn");
      try {
        const res = await fetch(`${AUTH_API_BASE}/api/auth/login`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ username: identifier, password }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showAlert(alertEl, "error", window.i18n.translateBackendError(data.error, res.status));
          return;
        }
        state.user = data.user;
        state.csrfToken = data.csrf_token || getCookie("ca_csrf");
        await loadProblemStatuses();
        renderAuthToolbar();
        renderDrawerList(drawerSearch?.value || "");
        closeAuthModal();
      } catch (err) {
        showAlert(alertEl, "error", window.i18n.translateBackendError(err.message));
      } finally {
        btn.disabled = false;
        btn.textContent = t("auth.loginBtn");
      }
    });

    document.getElementById("registerForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const t = window.i18n.t;
      const alertEl = document.getElementById("authModalAlert");
      const btn = document.getElementById("btnRegisterSubmit");
      const username = document.getElementById("regUsername").value.trim();
      const email = document.getElementById("regEmail").value.trim();
      const password = document.getElementById("regPassword").value;
      const confirm = document.getElementById("regConfirmPassword").value;

      if (password !== confirm) {
        showAlert(alertEl, "error", t("auth.passwordMismatch"));
        return;
      }

      btn.disabled = true;
      btn.textContent = t("auth.creatingAccount");
      try {
        const res = await fetch(`${AUTH_API_BASE}/api/auth/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ username, email, password }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showAlert(alertEl, "error", window.i18n.translateBackendError(data.error, res.status));
          return;
        }
        showAlert(alertEl, "success", t("auth.registerSuccess"));
        try {
          const loginRes = await fetch(`${AUTH_API_BASE}/api/auth/login`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            credentials: "include",
            body: JSON.stringify({ username, password }),
          });
          const loginData = await loginRes.json().catch(() => ({}));
          if (loginRes.ok && loginData.user) {
            state.user = loginData.user;
            state.csrfToken = loginData.csrf_token || getCookie("ca_csrf");
            await loadProblemStatuses();
            renderAuthToolbar();
            renderDrawerList(drawerSearch?.value || "");
            closeAuthModal();
            return;
          }
        } catch (_) {}
        switchAuthTab("login");
        document.getElementById("loginIdentifier").value = username;
        showAlert(alertEl, "success", t("auth.registerSuccess"));
      } catch (err) {
        showAlert(alertEl, "error", window.i18n.translateBackendError(err.message));
      } finally {
        btn.disabled = false;
        btn.textContent = t("auth.createAccountBtn");
      }
    });

    document.getElementById("changePasswordForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const t = window.i18n.t;
      const alertEl = document.getElementById("changePwdAlert");
      const btn = document.getElementById("btnChangePwdSubmit");
      const current_password = document.getElementById("curPwd").value;
      const new_password = document.getElementById("newPwd").value;
      const confirm = document.getElementById("confirmNewPwd").value;

      if (new_password !== confirm) {
        showAlert(alertEl, "error", t("changePwd.mismatch"));
        return;
      }

      btn.disabled = true;
      btn.textContent = t("changePwd.updating");
      try {
        const res = await authFetch("/api/auth/change-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ current_password, new_password }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showAlert(alertEl, "error", window.i18n.translateBackendError(data.error, res.status));
          return;
        }
        document.getElementById("curPwd").value = "";
        document.getElementById("newPwd").value = "";
        document.getElementById("confirmNewPwd").value = "";
        showAlert(alertEl, "success", t("changePwd.success"));
      } catch (err) {
        showAlert(alertEl, "error", window.i18n.translateBackendError(err.message));
      } finally {
        btn.disabled = false;
        btn.textContent = t("changePwd.submit");
      }
    });

    document.getElementById("btnHistRefresh").addEventListener("click", () => {
      state.historyPage = 1;
      loadSubmissionHistory();
      loadLabeledErrorStats();
    });
    document.getElementById("histStatusFilter").addEventListener("change", () => { state.historyPage = 1; loadSubmissionHistory(); });
    document.getElementById("histSort").addEventListener("change", () => loadSubmissionHistory());
    document.getElementById("histSearch").addEventListener("input", () => loadSubmissionHistory());
    document.getElementById("btnHistPrev").addEventListener("click", () => {
      if (state.historyPage > 1) { state.historyPage--; loadSubmissionHistory(); }
    });
    document.getElementById("btnHistNext").addEventListener("click", () => {
      state.historyPage++; loadSubmissionHistory();
    });

    // -------------------------------------------------------------------------
    // Admin: Error Taxonomy, Verification & Label-based RAG Management
    // -------------------------------------------------------------------------
    let adminInitialized = false;
    let adminLabelsCache = [];
    let selectedAdminLabelId = "";

    async function adminFetch(path, options = {}) {
      return fetch(`${API_BASE}${path}`, {
        ...options,
        credentials: "include",
      });
    }

    async function initAdminSection() {
      const section = document.getElementById("adminManagementSection");
      if (!section) return;
      if (!state.user || String(state.user.role || "user").toLowerCase() !== "admin") {
        section.style.display = "none";
        return;
      }
      section.style.display = "block";

      if (!adminInitialized) {
        adminInitialized = true;
        document.getElementById("btnAdminTabLabels")?.addEventListener("click", () => {
          document.getElementById("adminLabelsPanel").style.display = "block";
          document.getElementById("adminVerifyPanel").style.display = "none";
        });
        document.getElementById("btnAdminTabVerify")?.addEventListener("click", () => {
          document.getElementById("adminLabelsPanel").style.display = "none";
          document.getElementById("adminVerifyPanel").style.display = "block";
          loadAdminAnnotations();
        });
        document.getElementById("btnAdminRefreshLabels")?.addEventListener("click", loadAdminLabels);
        document.getElementById("adminLabelSearch")?.addEventListener("input", renderAdminLabelsTable);
        document.getElementById("btnAdminRagSearch")?.addEventListener("click", () => {
          if (selectedAdminLabelId) loadAdminRagDocs(selectedAdminLabelId);
        });
        document.getElementById("btnAdminRagUpload")?.addEventListener("click", uploadAdminRagFile);
        document.getElementById("btnAdminRagCreateText")?.addEventListener("click", createAdminRagTextDoc);
        document.getElementById("btnAdminRefreshAnnotations")?.addEventListener("click", loadAdminAnnotations);
        document.getElementById("adminVerifyStatusFilter")?.addEventListener("change", loadAdminAnnotations);
        document.getElementById("btnAdminExportVerified")?.addEventListener("click", exportAdminVerified);
      }
      await loadAdminLabels();
    }

    async function loadAdminLabels() {
      const alertEl = document.getElementById("adminAlert");
      try {
        const res = await adminFetch("/api/taxonomy/labels");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        adminLabelsCache = data.labels || [];
        renderAdminLabelsTable();
      } catch (err) {
        showAlert(alertEl, "error", `${window.i18n.t("admin.failedLoadLabels")} ${err.message}`);
      }
    }

    function renderAdminLabelsTable() {
      const t = window.i18n.t;
      const tbody = document.getElementById("adminLabelsTableBody");
      const q = (document.getElementById("adminLabelSearch")?.value || "").trim().toLowerCase();
      const filtered = adminLabelsCache.filter((l) =>
        !q ||
        l.label_id.toLowerCase().includes(q) ||
        l.name_vi.toLowerCase().includes(q) ||
        l.name_en.toLowerCase().includes(q)
      );
      tbody.innerHTML = filtered.map((l) => `
        <tr>
          <td><code>${escapeHtml(l.label_id)}</code></td>
          <td>${escapeHtml(l.name_vi)}</td>
          <td>${escapeHtml(l.name_en)}</td>
          <td>${l.doc_count ?? 0}</td>
          <td>${l.verified_count ?? 0}</td>
          <td><span class="status-pill ${l.is_active ? "ok" : "warn"}">${escapeHtml(l.is_active ? t("common.yes") : t("common.no"))}</span></td>
          <td><button class="btn" data-select-label="${escapeHtml(l.label_id)}" style="height:26px; font-size:11px;">${escapeHtml(t("admin.manageRagBtn"))}</button></td>
        </tr>
      `).join("");

      tbody.querySelectorAll("[data-select-label]").forEach((btn) => {
        btn.addEventListener("click", () => selectAdminLabel(btn.dataset.selectLabel));
      });
    }

    async function selectAdminLabel(labelId) {
      selectedAdminLabelId = labelId;
      const box = document.getElementById("adminLabelDetailBox");
      const alertEl = document.getElementById("adminAlert");
      try {
        const res = await adminFetch(`/api/taxonomy/labels/${encodeURIComponent(labelId)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const lbl = data.label;
        box.style.display = "block";
        const language = window.i18n.getLang();
        document.getElementById("adminSelectedLabelTitle").textContent = `${lbl.label_id} — ${language === "en" ? (lbl.name_en || lbl.name_vi) : (lbl.name_vi || lbl.name_en)}`;
        document.getElementById("adminSelectedLabelGroup").textContent = localizedTaxonomyGroup(lbl.group_name) || window.i18n.t("admin.taxonomyGroup");
        document.getElementById("adminSelectedLabelInfo").innerHTML = `
          <div><strong>${escapeHtml(window.i18n.t("admin.description"))}</strong> ${escapeHtml((language === "en" ? lbl.description_en : lbl.description_vi) || lbl.description || "")}</div>
          <div style="margin-top:4px;"><strong>${escapeHtml(window.i18n.t("admin.detectionCriteria"))}</strong> ${escapeHtml((language === "en" ? lbl.detection_criteria_en : lbl.detection_criteria_vi) || lbl.detection_criteria || "")}</div>
          <div style="margin-top:4px;"><strong>${escapeHtml(window.i18n.t("admin.fixGuide"))}</strong> ${escapeHtml((language === "en" ? lbl.fix_guide_en : lbl.fix_guide_vi) || lbl.fix_guide || "")}</div>
        `;
        renderAdminRagDocs(data.documents || []);
      } catch (err) {
        showAlert(alertEl, "error", `${window.i18n.t("admin.failedLoadLabelDetails")} ${err.message}`);
      }
    }

    async function loadAdminRagDocs(labelId) {
      const q = document.getElementById("adminRagSearch")?.value || "";
      const res = await adminFetch(`/api/admin/rag/documents?label_id=${encodeURIComponent(labelId)}&q=${encodeURIComponent(q)}`);
      if (res.ok) {
        const data = await res.json();
        renderAdminRagDocs(data.documents || []);
      }
    }

    function renderAdminRagDocs(docs) {
      const t = window.i18n.t;
      const container = document.getElementById("adminRagDocsList");
      if (!docs.length) {
        container.innerHTML = `<div style="color:var(--text-muted); font-size:12.5px;">${escapeHtml(t("admin.noRagDocs"))}</div>`;
        return;
      }
      container.innerHTML = docs.map((d) => `
        <div class="stat-box" style="padding: 10px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <div>
              <strong>${escapeHtml(d.filename)}</strong>
              <span class="badge badge-blue" style="margin-left:6px;">v${d.document_version}</span>
              <span class="status-pill ok" style="margin-left:4px;">${escapeHtml(localizedStatus(d.indexing_status))} (${escapeHtml(window.i18n.t("admin.chunks", { count: d.chunk_count }))})</span>
            </div>
            <button class="btn" data-delete-doc="${escapeHtml(d.document_id)}" style="height:26px; font-size:11px; color:var(--red);">${escapeHtml(t("common.delete"))}</button>
          </div>
          <pre class="code-readonly" style="margin-top:6px; max-height:110px; overflow:auto; font-size:11.5px;">${escapeHtml(d.content)}</pre>
        </div>
      `).join("");

      container.querySelectorAll("[data-delete-doc]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const res = await adminFetch(`/api/admin/rag/documents/${encodeURIComponent(btn.dataset.deleteDoc)}`, { method: "DELETE" });
          if (res.ok && selectedAdminLabelId) {
            await loadAdminRagDocs(selectedAdminLabelId);
            await loadAdminLabels();
          }
        });
      });
    }

    async function uploadAdminRagFile() {
      const t = window.i18n.t;
      const alertEl = document.getElementById("adminAlert");
      const fileEl = document.getElementById("adminRagFileInput");
      if (!selectedAdminLabelId || !fileEl.files.length) {
        showAlert(alertEl, "error", t("admin.selectFileFirst"));
        return;
      }
      const fd = new FormData();
      fd.append("label_id", selectedAdminLabelId);
      fd.append("file", fileEl.files[0]);
      const res = await adminFetch("/api/admin/rag/documents/upload", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showAlert(alertEl, "error", data.detail || `HTTP ${res.status}`);
        return;
      }
      fileEl.value = "";
      showAlert(alertEl, "success", t("admin.uploadSuccess"));
      await loadAdminRagDocs(selectedAdminLabelId);
      await loadAdminLabels();
    }

    async function createAdminRagTextDoc() {
      const t = window.i18n.t;
      const alertEl = document.getElementById("adminAlert");
      const filename = document.getElementById("adminRagDocFilename").value.trim();
      const content = document.getElementById("adminRagDocContent").value.trim();
      if (!selectedAdminLabelId || !filename || !content) {
        showAlert(alertEl, "error", t("admin.enterDocContent"));
        return;
      }
      const res = await adminFetch("/api/admin/rag/documents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label_id: selectedAdminLabelId, filename, file_type: "md", content }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showAlert(alertEl, "error", data.detail || `HTTP ${res.status}`);
        return;
      }
      document.getElementById("adminRagDocFilename").value = "";
      document.getElementById("adminRagDocContent").value = "";
      showAlert(alertEl, "success", t("admin.createDocSuccess"));
      await loadAdminRagDocs(selectedAdminLabelId);
      await loadAdminLabels();
    }

    async function loadAdminAnnotations() {
      const t = window.i18n.t;
      const alertEl = document.getElementById("adminAlert");
      const listEl = document.getElementById("adminVerifyList");
      const status = document.getElementById("adminVerifyStatusFilter")?.value || "";
      const res = await adminFetch(`/api/admin/annotations?status=${encodeURIComponent(status)}&limit=30`);
      if (!res.ok) {
        showAlert(alertEl, "error", `HTTP ${res.status}`);
        return;
      }
      const data = await res.json();
      const items = data.items || [];
      if (!items.length) {
        listEl.innerHTML = `<div style="color:var(--text-muted); font-size:13px;">${escapeHtml(t("admin.noAnnotations"))}</div>`;
        return;
      }
      listEl.innerHTML = items.map((item) => `
        <div class="stat-box" style="padding:12px;">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
              <strong>${escapeHtml(item.submission_id)}</strong> (${escapeHtml(item.problem_id || "—")})
              <span class="status-pill">${escapeHtml(localizedStatus(item.original_verdict || "—"))}</span>
              <span class="status-pill warn">${escapeHtml(localizedStatus(item.verification_status))}</span>
            </div>
            <div style="display:flex; gap:6px;">
              <button class="btn btn-submit" data-review-action="ACCEPT" data-sub-id="${escapeHtml(item.submission_id)}" style="height:26px; font-size:11px;">${escapeHtml(t("admin.approve"))}</button>
              <button class="btn" data-review-action="MARK_UNCERTAIN" data-sub-id="${escapeHtml(item.submission_id)}" style="height:26px; font-size:11px;">? ${escapeHtml(t("admin.statusUncertain"))}</button>
              <button class="btn" data-review-action="REJECT" data-sub-id="${escapeHtml(item.submission_id)}" style="height:26px; font-size:11px; color:var(--red);">${escapeHtml(t("admin.reject"))}</button>
            </div>
          </div>
          <div style="margin-top:6px; font-size:12px;">
            <strong>${escapeHtml(t("admin.labels"))}</strong>
            ${(item.labels || []).map((l) => `<code>${escapeHtml(l.label_id)}</code> (${escapeHtml(l.evidence || "")})`).join(" | ")}
          </div>
          <pre class="code-readonly" style="margin-top:6px; max-height:120px; overflow:auto; font-size:11.5px;">${escapeHtml(item.source_code)}</pre>
        </div>
      `).join("");

      listEl.querySelectorAll("[data-review-action]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const resRev = await adminFetch(`/api/admin/annotations/${encodeURIComponent(btn.dataset.subId)}/review`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: btn.dataset.reviewAction, note: "Reviewed via Admin UI" }),
          });
          if (resRev.ok) {
            await loadAdminAnnotations();
            await loadAdminLabels();
          }
        });
      });
    }

    async function exportAdminVerified() {
      const t = window.i18n.t;
      const alertEl = document.getElementById("adminAlert");
      const res = await adminFetch("/api/admin/annotations/export", { method: "POST" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showAlert(alertEl, "error", data.detail || `HTTP ${res.status}`);
        return;
      }
      showAlert(alertEl, "success", t("admin.exportSuccess", { count: data.verified_count ?? 0 }));
    }

    // -------------------------------------------------------------------------
    // Initialize App & i18n
    // -------------------------------------------------------------------------
    document.querySelectorAll("#langSwitcher .lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        window.i18n.setLang(btn.getAttribute("data-lang"));
      });
    });

    window.i18n.onChange(() => {
      renderLeftPane();
      renderConsole();
      renderDrawerList(drawerSearch?.value || "");
      const hash = window.location.hash || "#ide";
      if (hash === "#account" && state.user) {
        document.getElementById("acctEmail").textContent = state.user.email || window.i18n.t("common.none");
        document.getElementById("acctCreatedAt").textContent = formatDateTime(state.user.created_at);
        renderLabeledErrorStats();
        renderHistoryTable(state.historyItems || []);
        if (typeof renderAdminLabelsTable === "function" && adminLabelsCache.length) {
          renderAdminLabelsTable();
        }
        if (selectedAdminLabelId && document.getElementById("adminLabelDetailBox")?.style.display !== "none") {
          selectAdminLabel(selectedAdminLabelId);
        }
        if (document.getElementById("adminVerifyPanel")?.style.display !== "none") {
          loadAdminAnnotations();
        }
      } else if (hash.startsWith("#submission/") && state.user) {
        const id = hash.slice("#submission/".length);
        if (id) loadSubmissionDetail(id);
      }
    });

    window.i18n.applyDOMTranslations();

    if (window.initEditorEvents) {
      window.initEditorEvents();
    }
    codeEditor.value = starterTemplates["C++"] || "";
    if (typeof updateEditor === "function") {
      updateEditor();
    }
    loadProblemList();
    restoreSession();
