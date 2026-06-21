import { useState, useMemo } from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, LineChart, Line } from "recharts";

/* ========== Shared Utils ========== */
const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, x))));
const Z90 = 1.2816;
const p90toStd = (mu, p90) => Math.max(0.01, (p90 - mu) / Z90);

const C = {
  bg: "#0f1117", card: "#181b24", border: "#2a2e3a", text: "#e2e4e9",
  muted: "#8b8fa3", a1: "#6c5ce7", a2: "#00cec9", a3: "#fd79a8",
  a5: "#55efc4", grid: "#252830", warn: "#fdcb6e", danger: "#ff6b6b",
  method1: "#00cec9", method2: "#fd79a8",
};

function computeOptimalDR(c0, c1, price, lambda) {
  const cvr0 = sigmoid(c0);
  const maxQ = Math.floor(price * 0.15);
  let bestQ = 0, bestProfit = 0;
  const details = [{ q: 0, profit: 0, cvr: cvr0, deltaCvr: 0 }];
  for (let q = 1; q <= maxQ; q++) {
    const dr = q / price;
    const cvrq = sigmoid(c0 + c1 * dr);
    const profit = cvrq * (price - q) - cvr0 * price - lambda * cvrq * q;
    details.push({
      q, profit: Math.round(profit * 10000) / 10000,
      cvr: Math.round(cvrq * 10000) / 10000,
      deltaCvr: Math.round((cvrq - cvr0) * 10000) / 10000,
    });
    if (profit > bestProfit) { bestProfit = profit; bestQ = q; }
  }
  return { bestQ, bestProfit, cvr0, details, maxQ };
}

/* ========== Shared Components ========== */
function SliderInput({ label, value, onChange, min, max, step, unit = "", color = C.a2, width }) {
  const decimals = step < 1 ? Math.max(1, -Math.floor(Math.log10(step))) : 0;
  const display = decimals > 0 ? value.toFixed(decimals) : String(value);
  const handleText = (e) => {
    const v = parseFloat(e.target.value);
    if (!isNaN(v)) onChange(Math.min(max, Math.max(min, v)));
  };
  return (
    <div style={{ marginBottom: 8, width }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 2 }}>
        <span style={{ color: C.muted, fontSize: 12 }}>{label}</span>
        <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
          <input type="number" value={display} onChange={handleText} step={step} min={min} max={max}
            style={{ width: 60, padding: "1px 4px", fontSize: 12, fontFamily: "monospace",
              background: C.bg, color, border: `1px solid ${C.border}`, borderRadius: 4,
              textAlign: "right", outline: "none" }} />
          {unit && <span style={{ color: C.muted, fontSize: 11 }}>{unit}</span>}
        </div>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(parseFloat(e.target.value))} style={{ width: "100%", accentColor: color }} />
    </div>
  );
}

function Check({ label, checked, onChange, color }) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer", fontSize: 12, color: C.text, userSelect: "none" }}>
      <div onClick={() => onChange(!checked)}
        style={{ width: 16, height: 16, borderRadius: 4, border: `2px solid ${checked ? color : C.border}`,
          background: checked ? color : "transparent", display: "flex", alignItems: "center",
          justifyContent: "center", transition: "all 0.15s", flexShrink: 0 }}>
        {checked && <span style={{ color: "#fff", fontSize: 11, lineHeight: 1 }}>✓</span>}
      </div>
      {label}
    </label>
  );
}

/* =====================================================================
   PAGE 1: 发券分布模拟器
   ===================================================================== */
function seededRandom(seed) {
  let s = seed;
  return () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
}
function gaussianPair(rand) {
  const u1 = rand(), u2 = rand();
  return [
    Math.sqrt(-2 * Math.log(Math.max(u1, 1e-10))) * Math.cos(2 * Math.PI * u2),
    Math.sqrt(-2 * Math.log(Math.max(u1, 1e-10))) * Math.sin(2 * Math.PI * u2),
  ];
}
function fitLogNormal(p10, p50, p90) {
  const lp10 = Math.log(Math.max(p10, 0.001));
  const lp50 = Math.log(Math.max(p50, 0.001));
  const lp90 = Math.log(Math.max(p90, 0.001));
  return { mu_ln: lp50, sigma_ln: Math.max(0.01, (lp90 - lp10) / (2 * Z90)) };
}
function sampleLogNormal(mu_ln, sigma_ln, z) { return Math.exp(mu_ln + sigma_ln * z); }

function simulate({ N, price, lambda, c0Mean, c0Std,
  c1DrPositive, c1DrMean, c1DrStd, c1DrP10, c1DrP50, c1DrP90,
  c1QPositive, c1QMean, c1QStd, c1QP10, c1QP50, c1QP90, seed = 42 }) {
  const rand = seededRandom(seed);
  const maxQdr = Math.floor(price * 0.15);
  const maxQq = 50;
  const dist_dr = new Array(maxQdr + 1).fill(0);
  const dist_q = new Array(maxQq + 1).fill(0);
  const drLN = c1DrPositive ? fitLogNormal(c1DrP10, c1DrP50, c1DrP90) : null;
  const qLN = c1QPositive ? fitLogNormal(c1QP10, c1QP50, c1QP90) : null;

  for (let i = 0; i < N; i++) {
    const [z1, z2] = gaussianPair(rand);
    const [z3] = gaussianPair(rand);
    const c0 = c0Mean + c0Std * z1;
    const c1_dr = c1DrPositive ? sampleLogNormal(drLN.mu_ln, drLN.sigma_ln, z2) : Math.max(0, c1DrMean + c1DrStd * z2);
    const c1_q = c1QPositive ? Math.tanh(sampleLogNormal(qLN.mu_ln, qLN.sigma_ln, z3)) : Math.tanh(c1QMean + c1QStd * z3);
    const cvr0 = sigmoid(c0);

    let bQ1 = 0, bP1 = 0;
    for (let q = 1; q <= maxQdr; q++) {
      const p = sigmoid(c0 + c1_dr * (q / price)) * (price - q) - cvr0 * price - lambda * sigmoid(c0 + c1_dr * (q / price)) * q;
      if (p > bP1) { bP1 = p; bQ1 = q; }
    }
    dist_dr[bQ1]++;

    let bQ2 = 0, bP2 = 0;
    for (let q = 1; q <= maxQq; q++) {
      const p = sigmoid(c0 + c1_q * q) * (price - q) - cvr0 * price - lambda * sigmoid(c0 + c1_q * q) * q;
      if (p > bP2) { bP2 = p; bQ2 = q; }
    }
    dist_q[bQ2]++;
  }
  return { dist_dr, dist_q, maxQdr, maxQq };
}

function computeStats(dist, maxQ) {
  const total = dist.reduce((a, b) => a + b, 0);
  const noIssue = dist[0];
  const ic = total - noIssue;
  let sum = 0, sumSq = 0;
  for (let q = 1; q < dist.length; q++) { sum += q * dist[q]; sumSq += q * q * dist[q]; }
  const avgQ = ic > 0 ? sum / ic : 0;
  const varQ = ic > 0 ? sumSq / ic - avgQ * avgQ : 0;
  let mode = 0, mc = 0;
  for (let q = 1; q < dist.length; q++) { if (dist[q] > mc) { mc = dist[q]; mode = q; } }
  const lo = (dist[1] || 0) + (dist[2] || 0);
  const hi = (dist[maxQ] || 0) + (dist[Math.max(0, maxQ - 1)] || 0);
  return { issueRate: ((ic / total) * 100).toFixed(1), avgQ: avgQ.toFixed(1),
    stdQ: Math.sqrt(Math.max(0, varQ)).toFixed(1), mode, boundaryRatio: (ic > 0 ? ((lo + hi) / ic) * 100 : 0).toFixed(1) };
}

function DistChart({ data, color, label, maxQ }) {
  const filtered = data.map((c, q) => ({ q: q === 0 ? "不发" : `${q}`, count: c, idx: q })).filter(d => d.count > 0);
  const stats = computeStats(data, maxQ);
  return (
    <div>
      <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginBottom: 6 }}>
        <div style={{ fontSize: 14, fontWeight: 600, color }}>{label}</div>
        <span style={{ fontSize: 11, color: C.muted }}>券上限 ¥{maxQ}</span>
      </div>
      <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 8, fontSize: 12 }}>
        <span style={{ color: C.muted }}>发券率: <b style={{ color: C.text }}>{stats.issueRate}%</b></span>
        <span style={{ color: C.muted }}>均值: <b style={{ color: C.text }}>¥{stats.avgQ}</b></span>
        <span style={{ color: C.muted }}>标准差: <b style={{ color: C.text }}>¥{stats.stdQ}</b></span>
        <span style={{ color: C.muted }}>众数: <b style={{ color: C.text }}>¥{stats.mode}</b></span>
        <span style={{ color: C.muted }}>边界占比: <b style={{ color: parseFloat(stats.boundaryRatio) > 50 ? C.danger : C.a5 }}>{stats.boundaryRatio}%</b></span>
      </div>
      <ResponsiveContainer width="100%" height={180}>
        <BarChart data={filtered} margin={{ top: 5, right: 10, bottom: 20, left: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={C.grid} />
          <XAxis dataKey="q" tick={{ fill: C.muted, fontSize: 9 }} interval={0}
            label={{ value: "券面额", position: "insideBottom", offset: -10, fill: C.muted, fontSize: 10 }} />
          <YAxis tick={{ fill: C.muted, fontSize: 10 }} />
          <Tooltip contentStyle={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 6, fontSize: 11 }}
            formatter={(v) => [v + " 人", "用户数"]} />
          <Bar dataKey="count" fill={color} radius={[2, 2, 0, 0]}>
            {filtered.map((d, i) => <Cell key={i} fill={d.idx === 0 ? C.grid : color} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function C1Panel({ color, title, subtitle, positive, onPositiveChange, mean, onMeanChange,
  p90, onP90Change, p10, onP10Change, p50, onP50Change, showDistInfo }) {
  const lnInfo = positive && p10 > 0 && p50 > p10 && p90 > p50 ? (() => {
    const { mu_ln, sigma_ln } = fitLogNormal(p10, p50, p90);
    return { mu_ln: mu_ln.toFixed(3), sigma_ln: sigma_ln.toFixed(3), fitMean: Math.exp(mu_ln + sigma_ln * sigma_ln / 2).toFixed(2) };
  })() : null;
  return (
    <div style={{ padding: "10px 12px", background: `${color}08`, borderRadius: 8, border: `1px solid ${color}25` }}>
      <div style={{ fontSize: 12, fontWeight: 600, color, marginBottom: 2 }}>{title}</div>
      <div style={{ fontSize: 11, color: C.muted, marginBottom: 6 }}>{subtitle}</div>
      <div style={{ marginBottom: 8 }}><Check label="约束 c1 > 0（右偏 LogNormal）" checked={positive} onChange={onPositiveChange} color={color} /></div>
      {positive ? (
        <div>
          <div style={{ fontSize: 11, color: C.warn, marginBottom: 6, lineHeight: 1.6 }}>
            μ_ln=ln(P50)　σ_ln=(lnP90−lnP10)/{(2*Z90).toFixed(4)}
            {lnInfo && <span style={{ color: C.muted }}> → μ_ln={lnInfo.mu_ln} σ_ln={lnInfo.sigma_ln} 均值={lnInfo.fitMean}</span>}
          </div>
          <SliderInput label="P10" value={p10} onChange={onP10Change} min={0.01} max={90} step={0.1} color={color} />
          <SliderInput label="P50 (中位数)" value={p50} onChange={onP50Change} min={0.01} max={90} step={0.1} color={color} />
          <SliderInput label="P90" value={p90} onChange={onP90Change} min={0.01} max={90} step={0.1} color={color} />
          {(p10 >= p50 || p50 >= p90) && <div style={{ fontSize: 11, color: C.danger }}>⚠ 需 P10{"<"}P50{"<"}P90</div>}
        </div>
      ) : (
        <div>
          <div style={{ fontSize: 11, color: C.muted, marginBottom: 4 }}>
            {showDistInfo} → σ=<span style={{ color, fontFamily: "monospace" }}>{p90toStd(mean, p90).toFixed(2)}</span>
          </div>
          <SliderInput label="μ (均值)" value={mean} onChange={onMeanChange} min={-5} max={40} step={0.5} color={color} />
          <SliderInput label="P90" value={p90} onChange={onP90Change} min={-4} max={90} step={0.5} color={color} />
        </div>
      )}
    </div>
  );
}

function SimulatorPage() {
  const [N] = useState(3000);
  const [price, setPrice] = useState(100);
  const [lambda, setLambda] = useState(0.5);
  const [c0Mean, setC0Mean] = useState(-0.5);
  const [c0P90, setC0P90] = useState(1.4);
  const [c1DrPositive, setC1DrPositive] = useState(false);
  const [c1DrMean, setC1DrMean] = useState(8);
  const [c1DrP90, setC1DrP90] = useState(15.7);
  const [c1DrP10, setC1DrP10] = useState(2);
  const [c1DrP50, setC1DrP50] = useState(6);
  const [c1QPositive, setC1QPositive] = useState(false);
  const [c1QMean, setC1QMean] = useState(0);
  const [c1QP90, setC1QP90] = useState(0.6);
  const [c1QP10, setC1QP10] = useState(0.05);
  const [c1QP50, setC1QP50] = useState(0.2);
  const c0Std = p90toStd(c0Mean, c0P90);
  const c1DrStd = p90toStd(c1DrMean, c1DrP90);
  const c1QStd = p90toStd(c1QMean, c1QP90);
  const result = useMemo(() => simulate({ N, price, lambda, c0Mean, c0Std,
    c1DrPositive, c1DrMean, c1DrStd, c1DrP10, c1DrP50, c1DrP90,
    c1QPositive, c1QMean, c1QStd, c1QP10, c1QP50, c1QP90 }),
    [N, price, lambda, c0Mean, c0Std, c1DrPositive, c1DrMean, c1DrStd, c1DrP10, c1DrP50, c1DrP90,
      c1QPositive, c1QMean, c1QStd, c1QP10, c1QP50, c1QP90]);

  return (
    <div>
      <div style={{ background: C.card, borderRadius: 10, border: `1px solid ${C.border}`, padding: 14, marginBottom: 16 }}>
        <div style={{ display: "flex", gap: 16, marginBottom: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
          <SliderInput label="price" value={price} onChange={setPrice} min={50} max={500} step={10} unit="元" color={C.a1} width="140px" />
          <SliderInput label="λ" value={lambda} onChange={setLambda} min={0} max={10} step={0.1} color={C.a1} width="160px" />
          <div style={{ fontSize: 12, color: C.muted, paddingBottom: 10 }}>DR券上限: <b style={{ color: C.warn }}>¥{Math.floor(price * 0.15)}</b></div>
        </div>
        <div style={{ marginBottom: 12, padding: "10px 12px", background: "rgba(108,92,231,0.06)", borderRadius: 8, border: "1px solid rgba(108,92,231,0.15)" }}>
          <div style={{ fontSize: 12, fontWeight: 600, color: C.a1, marginBottom: 2 }}>c0 分布（共享）</div>
          <div style={{ fontSize: 11, color: C.muted, marginBottom: 6 }}>N(μ,σ²) → σ=<span style={{ color: C.a1, fontFamily: "monospace" }}>{c0Std.toFixed(2)}</span></div>
          <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
            <SliderInput label="μ" value={c0Mean} onChange={setC0Mean} min={-10} max={5} step={0.1} color={C.a1} width="200px" />
            <SliderInput label="P90" value={c0P90} onChange={setC0P90} min={-4} max={90} step={0.1} color={C.a1} width="200px" />
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <C1Panel color={C.method1} title="c1 — DR 法" subtitle="默认 relu(N(μ,σ²))，勾选后 LogNormal"
            positive={c1DrPositive} onPositiveChange={setC1DrPositive} mean={c1DrMean} onMeanChange={setC1DrMean}
            p90={c1DrP90} onP90Change={setC1DrP90} p10={c1DrP10} onP10Change={setC1DrP10}
            p50={c1DrP50} onP50Change={setC1DrP50} showDistInfo="relu(N(μ,σ²))" />
          <C1Panel color={C.method2} title="c1 — Q 法" subtitle="默认 tanh(N(μ,σ²))，勾选后 tanh(LN)"
            positive={c1QPositive} onPositiveChange={setC1QPositive} mean={c1QMean} onMeanChange={setC1QMean}
            p90={c1QP90} onP90Change={setC1QP90} p10={c1QP10} onP10Change={setC1QP10}
            p50={c1QP50} onP50Change={setC1QP50} showDistInfo="tanh(N(μ,σ²))" />
        </div>
      </div>
      <div style={{ background: C.card, borderRadius: 10, border: `1px solid ${C.border}`, padding: 16, marginBottom: 12 }}>
        <DistChart data={result.dist_dr} color={C.method1} label="discount_ratio 法" maxQ={result.maxQdr} />
      </div>
      <div style={{ background: C.card, borderRadius: 10, border: `1px solid ${C.border}`, padding: 16 }}>
        <DistChart data={result.dist_q} color={C.method2} label="面额 q 法" maxQ={result.maxQq} />
      </div>
    </div>
  );
}

/* =====================================================================
   PAGE 2: 发券面额验证器
   ===================================================================== */
function ValidatorPage() {
  const [c0, setC0] = useState(-1);
  const [c1, setC1] = useState(8);
  const [price, setPrice] = useState(100);
  const [lambda, setLambda] = useState(0.5);
  const [jsonText, setJsonText] = useState('');
  const [batchResults, setBatchResults] = useState(null);
  const [batchError, setBatchError] = useState('');

  const result = useMemo(() => computeOptimalDR(c0, c1, price, lambda), [c0, c1, price, lambda]);
  const cvrBest = result.bestQ > 0 ? sigmoid(c0 + c1 * result.bestQ / price) : result.cvr0;

  const handleJsonCalc = () => {
    setBatchError('');
    setBatchResults(null);
    try {
      const raw = jsonText.trim();
      if (!raw) { setBatchError('请输入 JSON'); return; }
      let parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) parsed = [parsed];
      const results = parsed.map((item, idx) => {
        const oc0 = item.over_c0 ?? item.c0;
        const oc1 = item.over_c1 ?? item.c1;
        const pr = item.price ?? price;
        const lam = item.lambda ?? lambda;
        if (oc0 === undefined || oc1 === undefined) return { idx, error: '缺少 over_c0 或 over_c1' };
        const r = computeOptimalDR(oc0, oc1, pr, lam);
        const cvrOpt = r.bestQ > 0 ? sigmoid(oc0 + oc1 * r.bestQ / pr) : r.cvr0;
        return {
          idx, c0: oc0, c1: oc1, price: pr, lambda: lam,
          cvr0: (r.cvr0 * 100).toFixed(2),
          bestQ: r.bestQ,
          cvrOpt: (cvrOpt * 100).toFixed(2),
          profit: r.bestProfit.toFixed(4),
          maxQ: r.maxQ,
        };
      });
      setBatchResults(results);
    } catch (e) {
      setBatchError('JSON 解析失败: ' + e.message);
    }
  };

  const jsonExample = `[
  {"over_c0": -2, "over_c1": 12, "price": 100},
  {"over_c0": -0.5, "over_c1": 6, "price": 200},
  {"over_c0": 1, "over_c1": 20, "price": 80}
]`;

  return (
    <div>
      {/* Manual input */}
      <div style={{ background: C.card, borderRadius: 10, border: `1px solid ${C.border}`, padding: 14, marginBottom: 16 }}>
        <div style={{ fontSize: 14, fontWeight: 600, color: C.text, marginBottom: 10 }}>手动输入</div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px 20px" }}>
          <SliderInput label="c0 (基线)" value={c0} onChange={setC0} min={-10} max={5} step={0.1} color={C.a2} />
          <SliderInput label="c1 (敏感度)" value={c1} onChange={setC1} min={-5} max={90} step={0.5} color={C.a3} />
          <SliderInput label="price" value={price} onChange={setPrice} min={10} max={1000} step={1} unit="元" color={C.a1} />
          <SliderInput label="λ" value={lambda} onChange={setLambda} min={0} max={10} step={0.1} color={C.a1} />
        </div>

        {/* Result cards */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8, marginTop: 12 }}>
          {[
            { label: "基线 CVR", value: (result.cvr0 * 100).toFixed(2) + "%", color: C.a2 },
            { label: "最优券额", value: `¥${result.bestQ}`, color: result.bestQ > 0 ? C.a1 : C.muted },
            { label: "最优 CVR", value: (cvrBest * 100).toFixed(2) + "%", color: C.a5 },
            { label: "CVR 提升", value: result.bestQ > 0 ? "+" + ((cvrBest - result.cvr0) / result.cvr0 * 100).toFixed(1) + "%" : "0%", color: C.warn },
            { label: "券上限", value: `¥${result.maxQ}`, color: C.muted },
          ].map((c, i) => (
            <div key={i} style={{ background: C.bg, borderRadius: 8, padding: "8px 10px", textAlign: "center" }}>
              <div style={{ fontSize: 11, color: C.muted, marginBottom: 4 }}>{c.label}</div>
              <div style={{ fontSize: 18, fontWeight: 700, color: c.color, fontFamily: "monospace" }}>{c.value}</div>
            </div>
          ))}
        </div>

        {/* Profit curve */}
        <div style={{ marginTop: 12 }}>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={result.details} margin={{ top: 5, right: 20, bottom: 20, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.grid} />
              <XAxis dataKey="q" tick={{ fill: C.muted, fontSize: 11 }}
                label={{ value: "券面额 q (元)", position: "insideBottom", offset: -10, fill: C.muted, fontSize: 11 }} />
              <YAxis tick={{ fill: C.muted, fontSize: 11 }} />
              <Tooltip contentStyle={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 6, fontSize: 12 }}
                formatter={(v, n) => [v.toFixed(4), n]} labelFormatter={v => `q = ¥${v}`} />
              <Line type="monotone" dataKey="profit" name="决策利润" stroke={C.a1} strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="deltaCvr" name="增量CVR" stroke={C.a2} strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="cvr" name="绝对CVR" stroke={C.warn} strokeWidth={1.5} dot={false} strokeDasharray="4 3" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* JSON batch input */}
      <div style={{ background: C.card, borderRadius: 10, border: `1px solid ${C.border}`, padding: 14 }}>
        <div style={{ fontSize: 14, fontWeight: 600, color: C.text, marginBottom: 4 }}>JSON 批量计算</div>
        <div style={{ fontSize: 12, color: C.muted, marginBottom: 8, lineHeight: 1.6 }}>
          输入包含 <code style={{ color: C.a2 }}>over_c0</code>、<code style={{ color: C.a3 }}>over_c1</code>、
          <code style={{ color: C.a1 }}>price</code> 的 JSON 对象或数组。可选字段：<code style={{ color: C.a1 }}>lambda</code>（默认使用上方滑块值 {lambda}）。
        </div>

        <div style={{ display: "flex", gap: 8, marginBottom: 8 }}>
          <button onClick={() => setJsonText(jsonExample)}
            style={{ padding: "4px 10px", fontSize: 11, background: "transparent", color: C.a1,
              border: `1px solid ${C.a1}`, borderRadius: 5, cursor: "pointer" }}>
            填入示例
          </button>
          <button onClick={() => { setJsonText(''); setBatchResults(null); setBatchError(''); }}
            style={{ padding: "4px 10px", fontSize: 11, background: "transparent", color: C.muted,
              border: `1px solid ${C.border}`, borderRadius: 5, cursor: "pointer" }}>
            清空
          </button>
        </div>

        <textarea
          value={jsonText}
          onChange={e => setJsonText(e.target.value)}
          placeholder={`{"over_c0": -1, "over_c1": 10, "price": 100}\n或数组 [{...}, {...}]`}
          style={{
            width: "100%", minHeight: 120, padding: 10, fontSize: 12, fontFamily: "monospace",
            background: C.bg, color: C.text, border: `1px solid ${C.border}`, borderRadius: 6,
            outline: "none", resize: "vertical", lineHeight: 1.5,
          }}
        />

        <button onClick={handleJsonCalc}
          style={{ marginTop: 8, padding: "8px 24px", fontSize: 13, fontWeight: 600,
            background: C.a1, color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}>
          计算最优券面额
        </button>

        {batchError && <div style={{ marginTop: 8, fontSize: 12, color: C.danger }}>{batchError}</div>}

        {batchResults && (
          <div style={{ marginTop: 12, overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
              <thead>
                <tr style={{ borderBottom: `2px solid ${C.border}` }}>
                  {["#", "c0", "c1", "price", "λ", "基线CVR", "最优q", "最优CVR", "利润", "券上限"].map(h =>
                    <th key={h} style={{ padding: "8px 6px", textAlign: "left", color: C.muted, fontWeight: 500, whiteSpace: "nowrap" }}>{h}</th>
                  )}
                </tr>
              </thead>
              <tbody>
                {batchResults.map((r, i) => (
                  <tr key={i} style={{ borderBottom: `1px solid ${C.border}` }}>
                    {r.error ? (
                      <><td style={{ padding: "5px", color: C.muted }}>{r.idx + 1}</td>
                        <td colSpan={9} style={{ padding: "5px", color: C.danger }}>{r.error}</td></>
                    ) : (
                      <>
                        <td style={{ padding: "5px", color: C.muted }}>{r.idx + 1}</td>
                        <td style={{ padding: "5px", color: C.a2, fontFamily: "monospace" }}>{r.c0}</td>
                        <td style={{ padding: "5px", color: C.a3, fontFamily: "monospace" }}>{r.c1}</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", color: C.text }}>{r.price}</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", color: C.muted }}>{r.lambda}</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", color: C.text }}>{r.cvr0}%</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", fontWeight: 700, color: r.bestQ > 0 ? C.a1 : C.muted }}>¥{r.bestQ}</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", color: C.a5 }}>{r.cvrOpt}%</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", color: C.text }}>{r.profit}</td>
                        <td style={{ padding: "5px", fontFamily: "monospace", color: C.muted }}>¥{r.maxQ}</td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

/* =====================================================================
   ROOT APP
   ===================================================================== */
export default function App() {
  const [page, setPage] = useState("simulator");
  const pages = [
    { id: "simulator", label: "发券分布模拟器" },
    { id: "validator", label: "发券面额验证器" },
  ];

  return (
    <div style={{ background: C.bg, color: C.text, minHeight: "100vh", padding: 16, fontFamily: "'Inter',-apple-system,sans-serif" }}>
      <div style={{ maxWidth: 760, margin: "0 auto" }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 4, letterSpacing: "-0.02em" }}>
          C0/C1 券决策工具箱
        </h1>
        <p style={{ fontSize: 12, color: C.muted, marginBottom: 16 }}>
          σ(c0 + c1·discount_ratio) 模型的决策分析与验证
        </p>

        {/* Page tabs */}
        <div style={{ display: "flex", gap: 2, marginBottom: 16, background: C.card, borderRadius: 8, padding: 3 }}>
          {pages.map(p =>
            <button key={p.id} onClick={() => setPage(p.id)}
              style={{
                flex: 1, padding: "9px 12px", fontSize: 14, fontWeight: page === p.id ? 600 : 400,
                background: page === p.id ? C.a1 : "transparent", color: page === p.id ? "#fff" : C.muted,
                border: "none", borderRadius: 6, cursor: "pointer", transition: "all 0.15s",
              }}>
              {p.label}
            </button>
          )}
        </div>

        {page === "simulator" && <SimulatorPage />}
        {page === "validator" && <ValidatorPage />}
      </div>
    </div>
  );
}
