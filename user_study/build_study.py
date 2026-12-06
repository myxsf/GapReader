"""Builds study.html: a self-contained page (images embedded) for the human-AI map-reading study.
Participants open the file in a browser, read the consent note, answer 36 questions in three blocks of 12 (alone, with the AI
answer, with the AI answer and the checker's evidence), fill in a short questionnaire, and download a JSON file of their
answers to send back. The organizer assigns the group (1-3) so that the Latin square stays balanced (or uses ?g=1 in the URL).
usage: python build_study.py   ->  study.html
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "stimuli.json").read_text(encoding="utf-8"))
DOM = {
    "pm25": ("PM2.5 浓度", "µg/m³"),
    "precip": ("日降水量", "mm/天"),
    "sst": ("海表温度", "°C"),
    "terrain": ("海拔", "m"),
    "z500": ("500 hPa 位势高度", "gpm"),
    "olr": ("射出长波辐射", "W/m²"),
}
for s in S["stimuli"]:
    q, u = DOM[s["domain"]]
    rel = "高于" if s["rel"] == "gt" else "低于或等于"
    s["question"] = f"A 和 B 是否位于同一片「{q}{rel} {s['T']:g} {u}」的连通区域内？"
    s.pop("prompt", None)
data = json.dumps(S, ensure_ascii=False)

HTML = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>科学地图读图研究</title>
<style>
:root{--ink:#1f2328;--sub:#59636e;--line:#d0d7de;--bg:#ffffff;--soft:#f6f8fa;--acc:#2f5f9e;--warn:#9a6700}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:22px;margin:8px 0 12px} h2{font-size:18px;margin:18px 0 8px}
.card{border:1px solid var(--line);border-radius:8px;padding:16px;margin:12px 0;background:#fff}
.soft{background:var(--soft)} .sub{color:var(--sub);font-size:13px}
img.map{max-width:100%;border:1px solid var(--line);border-radius:4px;display:block;margin:8px 0}
.opts label{display:inline-block;margin:6px 14px 6px 0;cursor:pointer} .conf label{margin-right:10px}
button{font:inherit;padding:8px 18px;border-radius:6px;border:1px solid var(--acc);background:var(--acc);color:#fff;cursor:pointer}
button:disabled{opacity:.4;cursor:default} .row{display:flex;gap:16px;flex-wrap:wrap;align-items:center}
.ai{border-left:4px solid var(--warn);background:#fff8e6;padding:10px 12px;border-radius:4px;margin:8px 0}
.chk{border-left:4px solid var(--acc);background:#eef4fb;padding:10px 12px;border-radius:4px;margin:8px 0}
.prog{height:6px;background:var(--soft);border-radius:3px;overflow:hidden;margin:6px 0 14px}.prog>div{height:100%;background:var(--acc)}
textarea{width:100%;min-height:80px;font:13px monospace} select,input[type=text]{font:inherit;padding:4px 6px}
</style></head><body><main id="app"></main>
<script>
const DATA = __DATA__;
const byId = Object.fromEntries(DATA.stimuli.map(s => [s.id, s]));
const COND = ['alone', 'ai', 'ai_evidence'];
const COND_ZH = {alone: '第一部分：独立读图', ai: '第二部分：参考 AI 助手的回答', ai_evidence: '第三部分：参考 AI 助手的回答和检查工具的结果'};
const ANS = {Supported: '是', Refuted: '否', NotEnoughInfo: '从这张图无法判断'};
const CHK = {
  Supported: '检查工具：<b>是</b>。蓝线是一条只经过“一定满足条件”的格子的路径，把 A 和 B 连了起来。',
  Refuted: '检查工具：<b>否</b>。红框围出了 A 所在的、所有“可能满足条件”的格子组成的区域，B 不在其中，所以无论真实数值是多少，A 和 B 都不相连。',
  NotEnoughInfo: '检查工具：<b>从这张图无法判断</b>。斜线格所在的颜色档包含阈值，真实数值可能在阈值两侧。蓝线经过斜线格能把 A 和 B 连起来，但只用“一定满足条件”的格子连不起来（红框是 A 周围一定满足条件的区域）。要判断，需要向数据提供方要这些斜线格的信息。'};
const app = document.getElementById('app');
const rnd = s => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return () => ((h = Math.imul(h ^ (h >>> 15), 2246822507) ^ Math.imul(h ^ (h >>> 13), 3266489909)) >>> 0) / 4294967296; };
const code = 'P' + Math.random().toString(36).slice(2, 8).toUpperCase();
const params = new URLSearchParams(location.search);
const R = {participant: code, started: new Date().toISOString(), group: null, background: null, trials: [], questionnaire: null, user_agent: navigator.userAgent};
let plan = [], k = 0, t0 = 0;

function intro() {
  app.innerHTML = `<h1>科学地图读图研究</h1>
  <div class="card soft"><b>说明与知情同意。</b>本研究考察人在读科学地图时如何判断，以及 AI 助手和检查工具的提示有什么作用。共 36 道题，分三部分，约 25 分钟。
  研究完全匿名：不收集姓名、学号或联系方式，只记录你的作答、信心、用时和下面几个问题的回答，仅用于学术研究。你可以随时退出，退出后不保留任何数据。
  点击“同意并开始”即表示你同意参加。</div>
  <div class="card soft"><b>参与要求。</b>年满 18 岁、色觉正常（无红绿色盲等色觉异常），能看懂带图例的彩色地图，不需要专业背景。请用电脑（屏幕不小于 13 英寸）在安静环境中一次做完，中途不要离开或与他人讨论；独立判断，不要使用搜索、截图测量工具或任何 AI 助手，可以放大页面查看细节。每人只做一次。</div>
  <div class="card"><div class="row"><span>组号（由组织者告诉你）：</span><select id="g"><option value="">请选择</option><option>1</option><option>2</option><option>3</option></select></div>
  <div class="row" style="margin-top:8px"><span>你读气象、环境或科学数据地图的经验：</span><select id="bg"><option value="">请选择</option>
  <option value="none">几乎没有</option><option value="some">偶尔读</option><option value="regular">经常读或做相关研究</option></select></div>
  <p class="sub">你的匿名编号：${code}</p><button id="go" disabled>同意并开始</button></div>`;
  const g = document.getElementById('g'), bg = document.getElementById('bg'), go = document.getElementById('go');
  if (['1','2','3'].includes(params.get('g'))) g.value = params.get('g');
  const ok = () => go.disabled = !(g.value && bg.value); g.onchange = ok; bg.onchange = ok; ok();
  go.onclick = () => { R.group = +g.value; R.background = bg.value; tutorial(); };
}

function tutorial() {
  app.innerHTML = `<h1>怎么读这些地图</h1><div class="card">
  <p>每张地图把一个科学量（如 PM2.5 浓度、海温、海拔）画在网格上。<b>每种颜色代表一个数值范围</b>，范围写在右侧图例里；灰色表示没有数据。</p>
  <p>图上用黑框标出两个位置 <b>A</b> 和 <b>B</b>（黑框中心的那个格子）。每道题问：<b>A 和 B 是否位于同一片满足条件的连通区域内</b>。两个格子<b>共享一条边</b>才算相连，只碰到角不算。</p>
  <p>注意：一种颜色只告诉你数值落在某个范围内。如果阈值恰好落在某个颜色的范围<b>内部</b>，这种颜色的格子可能在阈值上方，也可能在下方。<b>如果凭这张图确实无法确定答案，请选“从这张图无法判断”</b>，这是一个正当的答案。</p>
  <p>研究分三部分，每部分 12 题：第一部分独立判断；第二部分会给出一个 AI 助手的回答；第三部分还会给出一个检查工具的结果和图上的标注。<b>AI 助手的回答可能对也可能错</b>，请按你自己的判断作答。</p></div>
  <button id="go">开始第一部分</button>`;
  document.getElementById('go').onclick = () => { build(); trial(); };
}

function build() {
  const r = rnd(code); plan = [];
  COND.forEach((c, ci) => {
    const ids = DATA.blocks[(R.group - 1 + ci) % 3].slice();
    for (let i = ids.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [ids[i], ids[j]] = [ids[j], ids[i]]; }
    ids.forEach(id => plan.push({id, cond: c}));
  });
}

function trial() {
  if (k >= plan.length) return survey();
  const per = plan.length / 3, p = plan[k], s = byId[p.id], newBlock = k % per === 0;
  const img = p.cond === 'ai_evidence' ? s.evidence : s.map;
  let help = '';
  if (p.cond !== 'alone') help += `<div class="ai">AI 助手的回答：<b>${ANS[s.ai_answer]}</b>。<span class="sub">（AI 的回答可能有误）</span></div>`;
  if (p.cond === 'ai_evidence') help += `<div class="chk">${CHK[s.truth_label]}</div>`;
  app.innerHTML = `${newBlock ? `<h2>${COND_ZH[p.cond]}</h2>` : ''}
  <div class="prog"><div style="width:${100 * k / plan.length}%"></div></div><div class="sub">第 ${k + 1} / ${plan.length} 题</div>
  <div class="card"><div><b>${s.question}</b></div><img class="map" src="data:image/png;base64,${img}" alt="map">${help}
  <div class="opts">${['Supported','Refuted','NotEnoughInfo'].map(a => `<label><input type="radio" name="a" value="${a}"> ${ANS[a]}</label>`).join('')}</div>
  <div class="conf"><span class="sub">你对这个答案的把握：</span>${[1,2,3,4,5].map(v => `<label><input type="radio" name="c" value="${v}"> ${v}</label>`).join('')}
  <span class="sub">（1 = 完全没把握，5 = 非常有把握）</span></div>
  <div style="margin-top:10px"><button id="nx" disabled>下一题</button></div></div>`;
  window.scrollTo(0, 0); t0 = performance.now();
  const nx = document.getElementById('nx');
  const ok = () => nx.disabled = !(document.querySelector('input[name=a]:checked') && document.querySelector('input[name=c]:checked'));
  document.querySelectorAll('input').forEach(i => i.onchange = ok);
  nx.onclick = () => {
    R.trials.push({k, id: p.id, cond: p.cond, answer: document.querySelector('input[name=a]:checked').value,
      confidence: +document.querySelector('input[name=c]:checked').value, rt_ms: Math.round(performance.now() - t0),
      truth_label: s.truth_label, ai_answer: s.ai_answer});
    k++; trial();
  };
}

function survey() {
  const L = (n, q) => `<div style="margin:10px 0"><div>${q}</div>${[1,2,3,4,5,6,7].map(v => `<label style="margin-right:10px"><input type="radio" name="${n}" value="${v}"> ${v}</label>`).join('')}<span class="sub">（1 = 完全不，7 = 完全是）</span></div>`;
  app.innerHTML = `<h1>最后几个问题</h1><div class="card">
  ${L('trust', '1. 你在多大程度上信任 AI 助手的回答？')}
  ${L('useful', '2. 检查工具的结果和图上的标注，对你的判断有帮助吗？')}
  ${L('hard', '3. 没有任何提示时，判断“从这张图无法判断”的情况难吗？')}
  ${L('want', '4. 如果你的工作需要读这类地图，你希望 AI 助手附带这样的检查结果吗？')}
  <div style="margin:10px 0">5. 其他想法（可选）：<textarea id="cm"></textarea></div>
  <button id="go" disabled>提交</button></div>`;
  const go = document.getElementById('go'), names = ['trust','useful','hard','want'];
  const ok = () => go.disabled = !names.every(n => document.querySelector(`input[name=${n}]:checked`));
  document.querySelectorAll('input').forEach(i => i.onchange = ok);
  go.onclick = () => {
    R.questionnaire = Object.fromEntries(names.map(n => [n, +document.querySelector(`input[name=${n}]:checked`).value]));
    R.questionnaire.comment = document.getElementById('cm').value; R.finished = new Date().toISOString(); done();
  };
}

function done() {
  const txt = JSON.stringify(R, null, 1), name = `study_${R.participant}_g${R.group}.json`;
  app.innerHTML = `<h1>谢谢参与！</h1><div class="card"><p>请点击下面的按钮下载结果文件 <b>${name}</b>，然后发给组织者。如果下载不了，也可以复制下方文本发给组织者。</p>
  <button id="dl">下载结果文件</button><textarea readonly style="margin-top:10px">${txt.replace(/</g, '&lt;')}</textarea></div>`;
  document.getElementById('dl').onclick = () => { const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([txt], {type: 'application/json'})); a.download = name; a.click(); };
}
intro();
</script></body></html>"""
(HERE / "study.html").write_text(HTML.replace("__DATA__", data), encoding="utf-8")
print("study.html", round(len(HTML.replace("__DATA__", data)) / 1e6, 2), "MB")
