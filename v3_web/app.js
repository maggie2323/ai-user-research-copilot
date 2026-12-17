const $ = (id) => document.getElementById(id),
  esc = (v) =>
    String(v ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
const labels = {
    negative: "负面",
    positive: "正面",
    neutral: "中性",
    mixed: "混合",
    unclassified: "待分类",
  },
  colors = {
    negative: "#c5655c",
    positive: "#378775",
    neutral: "#9aabb6",
    mixed: "#a48cb8",
    unclassified: "#d5dce0",
  };
const pages = [
  ["overview", "▥", "反馈总览", "Overview"],
  ["library", "▤", "反馈库", "Feedback Library"],
  ["research", "✳", "AI 研究", "AI Research"],
  ["insights", "◇", "洞察与行动", "Insights & Actions"],
  ["history", "◷", "研究历史", "Research History"],
  ["evaluation", "◉", "AI 质量评估", "AI Evaluation"],
];
let w = "demo",
  page = "overview",
  filters = {},
  sent = "negative",
  last = null,
  records = [],
  renderSeq = 0,
  busy = false,
  toastTimer;
const pct = (n, d) =>
  d ? `${((100 * n) / d).toFixed(1).replace(/\.0$/, "")}%` : "—";
const qs = (o) =>
  new URLSearchParams(
    Object.entries(o).filter(([k, v]) => v !== "" && v != null),
  ).toString();
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const d = await r.json();
  if (!r.ok)
    throw Error(
      typeof d.detail === "string" ? d.detail : JSON.stringify(d.detail),
    );
  return d;
}
const post = (path, data, method = "POST") =>
  api(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
function toast(t) {
  $("toast").textContent = t;
  $("toast").style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").style.display = "none"), 5000);
}
function head(en, cn, sub, action = "") {
  return `<div class="pagehead"><div><div class="eyebrow">${en}</div><h1>${cn}</h1><p class="sub">${sub}</p></div><div class="actions">${action}</div></div>`;
}
function btn(t, a, primary = false) {
  return `<button class="btn ${primary ? "primary" : ""}" data-action="${a}">${t}</button>`;
}
function tag(s) {
  return `<span class="tag ${esc(s)}">${esc(labels[s] || s || "待分类")}</span>`;
}
function options(vals, selected) {
  return vals
    .map(
      (v) =>
        `<option value="${esc(v)}" ${v === selected ? "selected" : ""}>${esc(labels[v] || v || "全部")}</option>`,
    )
    .join("");
}
function filterHTML(sources = []) {
  return `<div class="filters"><select id="fsource" aria-label="来源">${options(["", ...sources], filters.source || "")}</select><input type="date" aria-label="开始日期" id="fstart" value="${esc(filters.start)}"><span class="muted small">至</span><input type="date" aria-label="结束日期" id="fend" value="${esc(filters.end)}"><input id="fq" placeholder="搜索反馈或 ID" value="${esc(filters.q)}">${btn("应用筛选", "apply")}${btn("重置", "reset")}</div>${filters.topic ? `<div class="notice">当前主题：${esc(filters.topic)} · ${esc(labels[filters.aspect_sentiment] || "全部情感")}</div>` : ""}`;
}
function kpi(t, v, d, c = "") {
  return `<div class="panel kpi"><small>${t}</small><strong class="${c}">${v}</strong><div class="foot">${d}</div></div>`;
}
function topicBars(d, s) {
  let rows = d.topics.filter((r) => r.sentiment === s);
  return rows.length
    ? rows
        .map(
          (r) =>
            `<button class="baritem" data-action="drill" data-topic="${esc(r.topic)}" data-sent="${s}"><div class="row between"><b>${esc(r.topic)}</b><span class="small">${r.n} 条 · ${pct(r.n, d.denominators[s])}</span></div><div class="bartrack"><div class="barfill" style="width:${d.denominators[s] ? (100 * r.n) / d.denominators[s] : 0}%;background:${colors[s]}"></div></div><div class="small muted">占全部反馈 ${pct(r.n, d.total)}${r.high ? ` · ${r.high} 条 High` : ""}</div></button>`,
        )
        .join("")
    : '<div class="empty">当前范围没有该类反馈</div>';
}
function donut(d) {
  let at = 0;
  const stops = Object.keys(labels).map((s) => {
    let a = at;
    at += d.total ? (100 * (d.sentiments[s] || 0)) / d.total : 0;
    return `${colors[s]} ${a}% ${at}%`;
  });
  return `<div class="chartrow"><div class="donut" style="background:${d.total ? "conic-gradient(" + stops.join(",") + ")" : "#e5eaed"}"><div class="donutcenter"><b>${d.total}</b><span class="small muted">反馈总数</span></div></div><div class="legend">${Object.keys(
    labels,
  )
    .map(
      (s) =>
        `<div class="row"><span><i class="swatch" style="background:${colors[s]}"></i>${labels[s]}</span><b>${pct(d.sentiments[s] || 0, d.total)}</b></div>`,
    )
    .join("")}</div></div>`;
}
function overview(d) {
  const neg = d.topics.find((x) => x.sentiment === "negative"),
    pos = d.topics.find((x) => x.sentiment === "positive");
  let max = Math.max(1, ...d.trend.map((x) => x.n));
  return (
    head(
      "VOICE OF CUSTOMER",
      "用户反馈总览",
      "发现用户痛点、体验优势与产品优化机会。",
      btn("查看全部反馈", "library") + btn("＋ 导入反馈", "import", true),
    ) +
    filterHTML(d.sources) +
    `${d.sentiments.unclassified ? '<div class="notice">当前有 ' + d.sentiments.unclassified + ' 条待分类。主题排行仅含已识别的反馈，请先核对分类覆盖率。</div>' : ""}<div class="grid kpis">${kpi("全部反馈", d.total, `${d.dated} 条有反馈日期`)}${kpi("负面反馈", (d.sentiments.unclassified === d.total ? "—" : pct(d.sentiments.negative || 0, d.total)), `${d.sentiments.negative || 0} 条纯负面`, "negative")}${kpi("正面反馈", (d.sentiments.unclassified === d.total ? "—" : pct(d.sentiments.positive || 0, d.total)), `${d.sentiments.positive || 0} 条纯正面`, "positive")}${kpi("待分类", d.sentiments.unclassified || 0, "未分析的原始反馈")}</div><div class="grid two"><section class="panel"><h2>情感分布</h2><p class="sub">按整条反馈统计，混合单列</p>${donut(d)}</section><section class="panel"><div class="row between"><h2>反馈主题排行</h2><div class="tabs"><button data-action="sent" data-sent="negative" class="${sent === "negative" ? "active" : ""}">负面</button><button data-action="sent" data-sent="positive" class="${sent === "positive" ? "active" : ""}">正面</button></div></div><p class="sub">分母：含该情感主题的 ${d.denominators[sent] || 0} 条反馈 · 点击下钻</p>${topicBars(d, sent)}<p class="small muted">多标签可能重叠，占比之和可超过 100%。</p></section></div><div class="grid two"><section class="panel"><h2>反馈时间分布</h2><p class="sub">按有日期的反馈计数；未填日期不参与。</p>${d.trend.length ? `<div class="trend">${d.trend.map((x) => `<div style="height:${(100 * x.n) / max}%" title="${esc(x.day)}：${x.n} 条"></div>`).join("")}</div><div class="row between small muted"><span>${esc(d.trend[0].day)}</span><span>${esc(d.trend.at(-1).day)}</span></div>` : '<div class="empty">暂无带日期的数据</div>'}</section><section class="panel"><div class="row between"><h2>关键发现</h2><span class="pill">SQL 统计摘要</span></div><div class="stack" style="margin-top:14px">${neg ? `<div><h3>优先调查 · ${esc(neg.topic)}</h3><p class="sub">${neg.n} 条负面主题反馈，占该情感主题反馈 ${pct(neg.n, d.denominators.negative)}。${neg.high ? `其中 ${neg.high} 条标为 High。` : ""}</p></div>` : '<p class="muted">暂无负面主题</p>'}${pos ? `<div><h3>值得保留 · ${esc(pos.topic)}</h3><p class="sub">${pos.n} 条正面主题反馈，占该情感主题反馈 ${pct(pos.n, d.denominators.positive)}。</p></div>` : ""}${btn("进入 AI 深度研究", "research", true)}</div></section></div><p class="small muted">反馈占比不等于用户发生率；优先级还需考虑影响、业务目标和开发成本。AI 标签可能存在误差。</p>`
  );
}
function library(d, rows) {
  records = rows;
  return (
    head(
      "FEEDBACK LIBRARY",
      "全部用户反馈",
      "查看原文、筛选主题、管理数据与修正 AI 标签。",
      btn("导入 V2 资料", "migrate") +
        btn("AI 分类（最多10条）", "classify") +
        btn("＋ 导入反馈", "import", true),
    ) +
    filterHTML(d.sources) +
    `<div class="filters"><select id="fsent" aria-label="整体情感">${options(["", ...Object.keys(labels).filter((x) => x !== "unclassified")], filters.sentiment || "")}</select>${btn("筛选情感", "apply")}${filters.topic ? btn("研究当前主题", "research", true) : ""}</div><section class="panel"><div class="row between" style="margin-bottom:12px"><h2>${rows.length} 条反馈</h2><span class="small muted">点击原文查看与编辑</span></div><div class="tablewrap"><table><thead><tr><th>原始反馈</th><th>情感</th><th>主题</th><th>来源 / 日期</th><th>标签来源</th></tr></thead><tbody>${rows.map((r, i) => `<tr><td><button class="link" data-action="detail" data-i="${i}">${esc(r.text)}</button><div class="small muted">${esc(r.id)}</div></td><td>${tag(r.sentiment || "unclassified")}</td><td>${r.aspects.map((a) => `<span class="tag">${esc(a.topic)} · ${esc(labels[a.sentiment])}${a.severity ? " · " + esc(a.severity) : ""}</span>`).join("")}</td><td>${esc(r.source)}<div class="small muted">${esc(r.feedback_date || "未填写")}</div></td><td>${esc({ ai: "AI 初判", human: "人工修正", synthetic: "模拟预设" }[r.label_origin] || "待分类")}</td></tr>`).join("")}</tbody></table>${rows.length ? "" : '<div class="empty">没有符合条件的反馈。导入资料或重置筛选。</div>'}</div></section>`
  );
}
function statsResult(d) {
  return `<div class="grid kpis">${kpi("范围内反馈", d.total, "SQL COUNT")}${kpi("负面主题反馈", d.denominators.negative || 0, "含混合反馈")}${kpi("正面主题反馈", d.denominators.positive || 0, "含混合反馈")}${kpi("待分类", d.sentiments.unclassified || 0, "不参与主题统计")}</div><table><thead><tr><th>主题</th><th>情感</th><th>条数</th><th>占全部</th><th>占该情感</th></tr></thead><tbody>${d.topics.map((r) => `<tr><td>${esc(r.topic)}</td><td>${tag(r.sentiment)}</td><td>${r.n}</td><td>${pct(r.n, d.total)}</td><td>${pct(r.n, d.denominators[r.sentiment])}</td></tr>`).join("")}</tbody></table>`;
}
function analyticsView(a) {
  const topic =
    ["topic_share", "topic_ranking"].includes(a.metric) ||
    (a.metric === "count" && a.rows.some((x) => "high" in x));
  if (a.coverage_note && !a.classified)
    return `<div class="notice">${esc(a.coverage_note)}</div>`;
  const extra = topic && a.sentiment;
  const mood = esc(labels[a.sentiment] || "");
  return `<div class="research-section"><h3>精确数据统计</h3><p class="sub">当前范围 ${a.total} 条 · 已分类 ${a.classified} 条${extra ? " · 含" + mood + "主题 " + a.denominator + " 条" : ""}</p><div class="tablewrap"><table><thead><tr><th>${a.metric === "trend" ? "日期" : "统计项"}</th><th>反馈数</th><th>占当前全部反馈</th>${extra ? "<th>占含" + mood + "主题反馈</th>" : ""}${topic ? "<th>高严重度</th>" : ""}</tr></thead><tbody>${a.rows.map((x) => `<tr><td>${esc(x.label)}</td><td>${x.n}</td><td>${x.share_all == null ? "—" : x.share_all + "%"}</td>${extra ? `<td>${x.share_denominator == null ? "—" : x.share_denominator + "%"}</td>` : ""}${topic ? `<td>${x.high ?? 0}</td>` : ""}</tr>`).join("")}</tbody></table></div>${a.rows.length ? "" : '<p class="sub">暂无匹配数据</p>'}<p class="sub">${esc(a.note)}</p></div>`;
}
function reportView(r) {
  const refs = (ids) =>
    ids
      .map((i) => `<a class="cite-link" href="#ev-${esc(i)}">${esc(i)}</a>`)
      .join(" ");
  return `<div class="report-body"><div class="research-section"><div class="eyebrow">01 / EXECUTIVE SUMMARY</div><h3>核心结论</h3><p class="answer">${esc(r.summary)}</p></div><div class="research-section"><div class="eyebrow">02 / KEY FINDINGS</div><h3>核心发现</h3>${r.findings.map((f, i) => `<div class="finding"><h3>${i + 1}. ${esc(f.title)}</h3><p class="answer">${esc(f.observation)}</p><p class="sub">潜在影响（待验证）：${esc(f.impact)}</p><div class="citation-row">${refs(f.evidence_ids)}</div></div>`).join("")}</div><div class="research-section"><div class="eyebrow">03 / PRODUCT ACTIONS</div><h3>产品优化建议</h3>${r.actions.length ? r.actions.map((a, i) => `<div class="finding"><h3>${i + 1}. ${esc(a.proposal)}</h3><p class="answer">${esc(a.rationale)}</p><p class="metric-line">验证指标：${esc(a.metric)}</p><div class="citation-row">${refs(a.evidence_ids)}</div></div>`).join("") : '<p class="sub">暂无充分证据支持具体方案。</p>'}</div><div class="research-section"><div class="eyebrow">04 / LIMITATIONS</div><h3>证据局限与下一步</h3><p class="answer">${esc(r.limitations)}</p></div></div>`;
}
function research(d) {
  const r = last?.result,
    ids = new Set(r?.evidence_ids || []);
  let cited = (r?.candidates || []).filter((x) => ids.has(x.id));
  if (r?.record) cited = [r.record];
  return (
    head(
      "AI RESEARCH",
      "智能研究工作台",
      "从反馈数据出发，结合统计与原文证据深入研究。",
      btn("新建研究", "newresearch"),
    ) +
    `<div class="notice">研究范围：${d.total} 条反馈 · ${esc(filters.topic || "全部主题")} · ${esc(filters.source || "全部来源")} ${filters.start ? "· " + esc(filters.start) : ""} ${filters.end ? "至 " + esc(filters.end) : ""} ${filters.q ? "· 搜索 " + esc(filters.q) : ""} ${filters.sentiment ? "· " + esc(labels[filters.sentiment]) : ""} ${filters.aspect_sentiment ? "· 主题" + esc(labels[filters.aspect_sentiment]) : ""} ${btn("清除范围", "reset")}</div><div class="grid researchlayout"><div class="stack"><section class="panel"><h2>${last ? "继续研究" : "提出研究问题"}</h2><p class="sub">直接提出问题，系统自动选择精确统计、深度研究或原文查询。部分任务会调用 Qwen 与 Embedding。</p><div class="field"><textarea id="question" placeholder="例如：退款体验主要有哪些问题？">${esc(last ? "" : filters.topic ? "分析" + filters.topic + "的主要反馈与优化机会。" : "")}</textarea></div><div class="row">${btn("开始研究", "run", true)}<span class="small muted">智能选择分析方式</span></div><div class="row" style="margin-top:12px">${["退款问题占全部反馈的百分之多少？", "退款问题占负面反馈的比例", "全面分析退款体验并给出优化建议", "比较加载性能与搜索筛选体验", "查看 interview_004 的原文"].map((q) => `<button class="btn small" data-action="example" data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div><p class="sub" id="runstatus"></p></section>${r ? `<section class="panel"><div class="row between"><h2>研究结果</h2><span class="pill">${esc(r.status)} · ${esc({ stats: "精确统计", deep: "深度研究", research: "证据研究", agent: "多步骤研究", id_lookup: "原文查询", sql: "统计概览" }[last.decision?.route] || last.decision?.route || "")}</span></div><p class="sub">${esc(last.question)}</p>${r.effective_scope?.start || r.effective_scope?.end ? `<p class="sub">实际统计日期：${esc(r.effective_scope.start || "不限")} 至 ${esc(r.effective_scope.end || "不限")}</p>` : ""}${r.analytics ? analyticsView(r.analytics) : ""}${r.report?.has_evidence ? reportView(r.report) : `<div class="answer" style="margin:14px 0">${esc(r.answer || r.message || r.record?.text || "")}</div>`}${r.notice ? `<div class="notice">${esc(r.notice)}</div>` : ""}${r.statistics ? statsResult(r.statistics) : ""}${r.issues ? `<div class="stack">${r.issues.map((x) => `<div class="evidence">${esc(x.pain_point)} · ${esc(x.category)} · ${esc(x.severity)}<br>${esc(x.evidence)}</div>`).join("")}</div>` : ""}${r.status === "pending_review" ? btn("审核并保存痛点", "review", true) + btn("拒绝草稿", "reject") : r.status === "success" ? btn("保存为洞察", "save", true) : ""}<details><summary class="small muted">执行 Trace</summary><pre>${esc(JSON.stringify(last.trace, null, 2))}</pre></details></section>` : ""}</div><section class="panel"><h2>引用证据</h2><p class="sub">仅显示本轮引用或精确查询的原文</p>${cited.map((x) => `<div class="evidence" id="ev-${esc(x.id)}"><div class="small muted">${esc(x.id)} · ${esc(x.source)}</div>${esc(x.text)}</div>`).join("") || '<div class="empty">研究完成后显示证据</div>'}</section></div>`
  );
}
function insights(rows) {
  return (
    head(
      "PRODUCT OPPORTUNITIES",
      "洞察与行动",
      "由 PM 审核研究结论、设定优先级和跟踪状态。",
      btn("＋ 新建洞察", "manualinsight", true),
    ) +
    `<div class="stack">${rows.map((r, i) => `<section class="panel"><div class="row between"><h2>${esc(r.title)}</h2><span class="pill">${esc(r.priority)}</span></div><p class="answer" style="margin:12px 0">${esc(r.body)}</p><p class="small muted">证据：${esc(r.evidence.join("、") || "未关联")} · ${esc(r.created_at)}</p><div class="row" style="margin-top:10px"><select id="priority${i}">${options(["待评估", "P0", "P1", "P2"], r.priority)}</select><select id="status${i}">${options(["待处理", "研究中", "已完成"], r.status)}</select><button class="btn" data-action="updateinsight" data-id="${esc(r.id)}" data-i="${i}">保存状态</button></div></section>`).join("") || '<section class="panel empty">还没有已保存洞察。可从 AI 研究结果保存，或手动新建。</section>'}</div>`
  );
}
let hist = [];
function history(rows) {
  hist = rows;
  return (
    head(
      "RESEARCH HISTORY",
      "研究历史",
      "恢复已保存的研究范围、问题、结果与执行记录。",
      btn("新建研究", "newresearch", true),
    ) +
    `<div class="stack">${rows.map((r, i) => `<section class="panel"><div class="row between"><div><h2>${esc(r.question)}</h2><p class="sub">${esc(r.created_at)} · ${esc(r.result.result.status)} · ${esc(r.result.decision?.route || "")}</p></div><button class="btn" data-action="restore" data-i="${i}">打开研究</button></div></section>`).join("") || '<section class="panel empty">暂无研究记录</section>'}</div>`
  );
}
function evaluation(d) {
  return (
    head(
      "MODEL QUALITY",
      "AI 质量评估",
      "V2 单次开发集评估，独立于用户反馈统计。",
    ) +
    (!d.available
      ? '<section class="panel empty">未找到 evaluation.db。请按 README 导入 V2 评估记录。</section>'
      : `<div class="notice">历史 V2 基线 · ${esc(d.run)} · 不代表 V3 的评估结果</div><div class="grid kpis">${kpi("任务成功率", pct(d.metrics.passed, d.metrics.n), `${d.metrics.n} 条用例`)}${kpi("PASS", d.metrics.passed, "通过")}${kpi("FAIL", d.metrics.failed, "失败")}${kpi("P95 延迟", d.metrics.p95?.toFixed(2) + "s", "历史基线")}</div><section class="panel"><h2>模块表现</h2>${d.groups.map((r) => `<div class="baritem"><div class="row between"><span>${esc(r.group_name)}</span><b>${r.passed}/${r.n}</b></div><div class="bartrack"><div class="barfill" style="width:${r.success_pct}%;background:#378775"></div></div></div>`).join("")}</section><section class="panel" style="margin-top:16px"><h2>失败用例</h2>${d.cases.map((r) => `<details><summary>${esc(r.case_id)} · ${esc(r.question)}</summary><pre>${esc(JSON.stringify(r, null, 2))}</pre></details>`).join("")}</section>`)
  );
}
async function render() {
  let seq = ++renderSeq;
  $("nav").innerHTML = pages
    .map(
      ([id, ic, cn]) =>
        `<button data-action="${id}" class="${page === id ? "active" : ""}"><span class="navicon">${ic}</span>${cn}</button>`,
    )
    .join("");
  $("crumb").textContent = "Workspace / " + pages.find((p) => p[0] === page)[3];
  $("scopebadge").textContent =
    w === "demo" ? "模拟数据 · 非真实用户反馈" : "我的工作区";
  $("main").innerHTML = '<div class="empty">正在加载…</div>';
  try {
    let html;
    if (["overview", "library", "research"].includes(page)) {
      const d = await api("/api/overview?" + qs({ w, ...filters }));
      if (page === "overview") html = overview(d);
      else if (page === "library")
        html = library(d, await api("/api/feedback?" + qs({ w, ...filters })));
      else html = research(d);
    } else if (page === "insights")
      html = insights(await api("/api/insights?" + qs({ w })));
    else if (page === "history")
      html = history(await api("/api/history?" + qs({ w })));
    else html = evaluation(await api("/api/evaluation"));
    if (seq === renderSeq) $("main").innerHTML = html;
  } catch (e) {
    if (seq === renderSeq)
      $("main").innerHTML =
        `<section class="panel empty">${esc(e.message)} ${btn("重试", "refresh")}</section>`;
  }
}
function modal(html) {
  $("modalcontent").innerHTML = html;
  $("modal").showModal();
}
const close = () => $("modal").close();
function importModal() {
  modal(
    `<div class="row between"><h2>导入用户反馈</h2>${btn("关闭", "close")}</div><p class="sub">数据将写入我的工作区，与模拟数据隔离。</p><div class="field"><label>原始反馈</label><textarea id="raw" placeholder="输入一条完整反馈"></textarea></div><div class="field"><label>来源</label><input id="source" value="手动录入"></div><div class="field"><label>反馈日期（可空）</label><input id="date" type="date"></div>${btn("保存单条反馈", "addraw", true)}<hr style="border:0;border-top:1px solid #e3e9ed;margin:20px 0"><h3>批量导入 CSV / XLSX</h3><p class="sub">表头：text, source, date（或 反馈内容、来源、日期）。原文必填，日期可空。</p><div class="field"><input type="file" id="upload" accept=".csv,.xlsx"></div>${btn("上传文件", "upload", true)} <a href="/feedback_template.csv" download>下载模板</a>`,
  );
}
function labelRow(
  a = { topic: "", sentiment: "negative", severity: "Medium", evidence: "" },
) {
  return `<div class="labelrow"><input class="ltopic" placeholder="主题" value="${esc(a.topic)}"><div class="row"><select class="lsent">${options(["negative", "positive", "neutral"], a.sentiment)}</select><select class="llevel">${options(["", "High", "Medium", "Low"], a.severity || "")}</select>${btn("删除主题", "removelabel")}</div><textarea class="levidence" placeholder="逐字证据">${esc(a.evidence)}</textarea></div>`;
}
let detailRecord = null;
function detail(r) {
  detailRecord = r;
  modal(
    `<div class="row between"><h2>反馈详情</h2>${btn("关闭", "close")}</div><div class="evidence">${esc(r.text)}<p class="small muted">${esc(r.id)} · ${esc(r.source)}</p></div><div class="field"><label>整体情感</label><select id="lsentiment">${options(["negative", "positive", "neutral", "mixed"], r.sentiment || "negative")}</select></div><div id="labelrows">${(r.aspects.length ? r.aspects : [{ topic: "", sentiment: "negative", severity: "Medium", evidence: r.text }]).map(labelRow).join("")}</div><div class="row">${btn("＋ 添加主题", "addlabel")}${btn("人工确认标签", "savelabel", true)}${w === "workspace" ? btn("AI 重新分类", "classifyone") : ""}</div>`,
  );
}
let saveEvidence = [];
function insightModal(title = "", body = "", evidence = []) {
  saveEvidence = evidence;
  modal(
    `<div class="row between"><h2>人工确认洞察</h2>${btn("关闭", "close")}</div><div class="field"><label>标题</label><input id="ititle" value="${esc(title)}"></div><div class="field"><label>内容（可编辑）</label><textarea id="ibody" rows="8">${esc(body)}</textarea></div><p class="small muted">关联证据：${esc(evidence.join("、") || "无")}</p><div class="field"><label>优先级（人工决定）</label><select id="ipriority">${options(["待评估", "P0", "P1", "P2"], "待评估")}</select></div>${btn("确认保存", "commitinsight", true)}`,
  );
}
function reviewModal() {
  const r = last.result;
  modal(
    `<div class="row between"><h2>审核 AI 痛点草稿</h2>${btn("关闭 / 不保存", "close")}</div><div class="evidence">${esc(r.feedback)}</div>${r.issues.map((x) => `<div class="labelrow reviewrow"><input class="pain" value="${esc(x.pain_point)}"><select class="category">${options(["Navigation", "Performance", "Information", "Functionality", "Usability", "Other"], x.category)}</select><select class="severity">${options(["High", "Medium", "Low"], x.severity)}</select><p class="small muted">${esc(x.evidence)}</p></div>`).join("")}${btn("批准并保存为洞察", "commitreview", true)}`,
  );
}
async function act(b) {
  const a = b.dataset.action;
  if (pages.some((p) => p[0] === a)) {
    page = a;
    if (a === "research") last = null;
    return render();
  }
  if (a === "close") return close();
  if (a === "refresh") return render();
  if (a === "sent") {
    sent = b.dataset.sent;
    return render();
  }
  if (a === "reset") {
    filters = {};
    last = null;
    return render();
  }
  if (a === "apply") {
    filters = {
      ...filters,
      source: $("fsource")?.value || "",
      start: $("fstart")?.value || "",
      end: $("fend")?.value || "",
      q: $("fq")?.value || "",
      sentiment: $("fsent") ? $("fsent").value : filters.sentiment || "",
    };
    if (filters.start && filters.end && filters.start > filters.end)
      throw Error("开始日期不能晚于结束日期");
    return render();
  }
  if (a === "drill") {
    filters = {
      ...filters,
      topic: b.dataset.topic,
      aspect_sentiment: b.dataset.sent,
    };
    page = "library";
    return render();
  }
  if (a === "import") return importModal();
  if (a === "addraw") {
    await post("/api/import", {
      rows: [
        {
          text: $("raw").value,
          source: $("source").value,
          date: $("date").value,
        },
      ],
    });
    w = "workspace";
    $("workspace").value = w;
    filters = {};
    last = null;
    page = "library";
    close();
    toast("已保存反馈，等待分类");
    return render();
  }
  if (a === "upload") {
    const f = $("upload").files[0];
    if (!f) throw Error("请选择文件");
    const d = await api("/api/upload?" + qs({ filename: f.name }), {
      method: "POST",
      body: f,
    });
    w = "workspace";
    $("workspace").value = w;
    filters = {};
    last = null;
    page = "library";
    close();
    toast(`已导入 ${d.count} 条`);
    return render();
  }
  if (a === "migrate") {
    if (!confirm("复制旧 Chroma 原文到我的工作区？不修改旧知识库。")) return;
    const d = await api("/api/migrate-v2", { method: "POST" });
    w = "workspace";
    $("workspace").value = w;
    filters = {};
    last = null;
    toast(`已复制 ${d.count} 条新记录`);
    return render();
  }
  if (a === "classify" || a === "classifyone") {
    if (w !== "workspace")
      throw Error("演示数据使用预设标签，请切换我的工作区");
    if (!confirm("将调用 Qwen API 进行分类，可能产生费用。继续？")) return;
    toast("正在分析，请等待…");
    const d = await api(
      "/api/classify?" +
        qs({ w, i: a === "classifyone" ? detailRecord.id : null }),
      { method: "POST" },
    );
    if ($("modal").open) close();
    toast(
      `完成 ${d.count} 条${d.errors.length ? "；" + d.errors[0].message : ""}`,
    );
    return render();
  }
  if (a === "detail") return detail(records[+b.dataset.i]);
  if (a === "addlabel") {
    $("labelrows").insertAdjacentHTML("beforeend", labelRow());
    return;
  }
  if (a === "removelabel") {
    b.closest(".labelrow").remove();
    return;
  }
  if (a === "savelabel") {
    const aspects = [...document.querySelectorAll("#labelrows .labelrow")].map(
      (el) => {
        const s = el.querySelector(".lsent").value;
        return {
          topic: el.querySelector(".ltopic").value,
          sentiment: s,
          severity: s === "negative" ? el.querySelector(".llevel").value : null,
          evidence: el.querySelector(".levidence").value,
        };
      },
    );
    await post(
      "/api/feedback/" + encodeURIComponent(detailRecord.id) + "/labels",
      { w, sentiment: $("lsentiment").value, aspects },
      "PUT",
    );
    close();
    toast("标签已保存");
    return render();
  }
  if (a === "newresearch") {
    last = null;
    filters = {};
    page = "research";
    return render();
  }
  if (a === "example") {
    $("question").value = b.dataset.q;
    return;
  }
  if (a === "run") {
    const q = $("question").value,
      mode = "auto";
    if (!q.trim()) throw Error("请输入问题");
    if (
      !confirm(
        "智能研究可能调用 Qwen 与 Embedding，产生费用并需要一定时间。常见精确统计可直接计算。继续？",
      )
    )
      return;
    $("runstatus").textContent =
      "正在识别研究意图、统计数据与收集证据… 深度研究可能需要较长时间。";
    try {
      last = await post("/api/research", {
        w,
        question: q,
        mode,
        filters,
        previous_id: last?.id,
      });
      return render();
    } catch (e) {
      $("runstatus").textContent = e.message;
      throw e;
    }
  }
  if (a === "restore") {
    const r = hist[+b.dataset.i];
    last = { id: r.id, question: r.question, ...r.result };
    filters = r.scope;
    page = "research";
    return render();
  }
  if (a === "save") {
    const r = last.result;
    return insightModal(
      last.question,
      r.statistics
        ? JSON.stringify(r.statistics, null, 2)
        : (r.answer || r.record?.text || "") +
            (r.analytics
              ? "\n\n统计口径：" +
                r.analytics.note +
                "\n" +
                JSON.stringify(r.analytics.rows, null, 2)
              : ""),
      r.evidence_ids || (r.record ? [r.record.id] : []),
    );
  }
  if (a === "manualinsight") return insightModal();
  if (a === "commitinsight") {
    await post("/api/insights", {
      w,
      title: $("ititle").value,
      body: $("ibody").value,
      evidence: saveEvidence,
      priority: $("ipriority").value,
    });
    close();
    toast("洞察已保存");
    page = "insights";
    return render();
  }
  if (a === "updateinsight") {
    const i = b.dataset.i;
    await api(
      "/api/insights/" +
        b.dataset.id +
        "?" +
        qs({
          w,
          priority: $("priority" + i).value,
          status: $("status" + i).value,
        }),
      { method: "PATCH" },
    );
    toast("状态已更新");
    return render();
  }
  if (a === "reject") {
    await api("/api/reject?" + qs({ w, history_id: last.id }), {
      method: "POST",
    });
    last.result.status = "rejected";
    toast("已拒绝，未保存洞察");
    return render();
  }
  if (a === "review") return reviewModal();
  if (a === "commitreview") {
    const r = last.result;
    const issues = [...document.querySelectorAll(".reviewrow")].map(
      (el, i) => ({
        pain_point: el.querySelector(".pain").value,
        category: el.querySelector(".category").value,
        severity: el.querySelector(".severity").value,
        evidence: r.issues[i].evidence,
      }),
    );
    await post("/api/review", { w, history_id: last.id, issues });
    close();
    toast("审核成果已保存");
    page = "insights";
    return render();
  }
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-action]");
  if (!b || busy) return;
  busy = true;
  b.disabled = true;
  try {
    await act(b);
  } catch (err) {
    toast(err.message);
  } finally {
    busy = false;
    b.disabled = false;
  }
});
$("workspace").addEventListener("change", () => {
  if (busy) {
    $("workspace").value = w;
    return;
  }
  w = $("workspace").value;
  filters = {};
  last = null;
  page = "overview";
  render();
});
render();
