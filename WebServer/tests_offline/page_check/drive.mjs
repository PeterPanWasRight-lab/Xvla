// 无头 Chrome 驱动：对着假环境（harness.py）打开视觉调试页，按现场会走的顺序点一遍，截图并收集控制台错误。
// 需要本机的 Google Chrome 和 Node ≥ 22（用自带的 WebSocket / fetch）。
// 用法：node WebServer/tests_offline/page_check/drive.mjs http://127.0.0.1:18944 [只要跑的步骤,逗号分隔]
// 截图和报告在系统临时目录的 xvla_page_shots/ 下。
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

process.env.NO_PROXY = '127.0.0.1,localhost';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const BASE = process.argv[2] || 'http://127.0.0.1:18944';
const OUT = path.join(os.tmpdir(), 'xvla_page_shots');
const ONLY = process.argv[3] ? new Set(process.argv[3].split(',')) : null;
fs.mkdirSync(OUT, {recursive: true});
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'xvla_chrome_'));
const PORT = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--no-proxy-server', '--hide-scrollbars',
  // 和 Playwright 一样：后台页面不节流定时器，否则开久了 1 秒一次的轮询会被压成 1 分钟一次
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
  '--window-size=1440,900', 'about:blank'], {stdio: 'ignore'});

const sleep = ms => new Promise(r => setTimeout(r, ms));
const report = {checks: [], errors: [], warnings: [], badResponses: []};
const check = (name, ok, detail) => { report.checks.push({name, ok: Boolean(ok), detail}); };

async function target() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const hit = list.find(t => t.type === 'page');
      if (hit) return hit;
    } catch { /* 调试口还没开 */ }
    await sleep(200);
  }
  throw new Error('Chrome 的调试口没起来');
}

const page = await target();
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error('调试口连不上')); });
let seq = 0;
const pending = new Map();
let offline = null;   // 不为 null 时：把 /api/mission/* 拦成 502 + 这段 JSON，模拟 ps 后面没有任务后端
ws.onmessage = (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) {
    const p = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? p.rej(new Error(msg.error.message)) : p.res(msg.result);
    return;
  }
  if (msg.method === 'Fetch.requestPaused') {
    if (offline) {
      send('Fetch.fulfillRequest', {requestId: msg.params.requestId, responseCode: 502,
        responseHeaders: [{name: 'Content-Type', value: 'application/json'}],
        body: Buffer.from(JSON.stringify(offline)).toString('base64')}).catch(() => {});
    } else send('Fetch.continueRequest', {requestId: msg.params.requestId}).catch(() => {});
  } else if (msg.method === 'Runtime.exceptionThrown') {
    const d = msg.params.exceptionDetails;
    report.errors.push(`exception: ${d.exception?.description || d.text} @${(d.url || '').split('/').pop()}:${d.lineNumber}`);
  } else if (msg.method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'assert'].includes(msg.params.type)) {
    const bucket = msg.params.type === 'warning' ? 'warnings' : 'errors';
    report[bucket].push(`console.${msg.params.type}: ${msg.params.args.map(a => a.description ?? a.value).join(' ')}`);
  } else if (msg.method === 'Log.entryAdded' && ['error', 'warning'].includes(msg.params.entry.level)) {
    report[msg.params.entry.level === 'warning' ? 'warnings' : 'errors'].push(`log.${msg.params.entry.level}: ${msg.params.entry.text} ${(msg.params.entry.url || '').split('?')[0]}`);
  } else if (msg.method === 'Network.responseReceived' && msg.params.response.status >= 400) {
    report.badResponses.push(`${msg.params.response.status} ${msg.params.response.url.split(BASE)[1]}`);
  }
};
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq;
  pending.set(id, {res, rej});
  ws.send(JSON.stringify({id, method, params}));
});
const ev = async (expression) => {
  const r = await send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true});
  if (r.exceptionDetails) throw new Error(`页面脚本出错: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
  return r.result.value;
};
const waitFor = async (expression, timeout = 10000, step = 100) => {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (await ev(expression)) return true;
    await sleep(step);
  }
  throw new Error(`等待超时: ${expression}`);
};
const shot = async (name, scrollSel = null) => {
  if (scrollSel) {
    await ev(`(() => { const el = document.querySelector(${JSON.stringify(scrollSel)}); if (el) el.scrollIntoView({block: 'start'}); return true; })()`);
    await sleep(300);
  }
  const r = await send('Page.captureScreenshot', {format: 'png'});
  fs.writeFileSync(path.join(OUT, `${name}.png`), Buffer.from(r.data, 'base64'));
};
const T = id => `article.tool[data-tool="${id}"]`;
const click = sel => ev(`(() => { const el = document.querySelector(${JSON.stringify(sel)}); if (!el) throw new Error('找不到元素 ' + ${JSON.stringify(sel)}); el.click(); return true; })()`);
const typeInto = (sel, value, event = 'input') => ev(`(() => { const el = document.querySelector(${JSON.stringify(sel)}); if (!el) throw new Error('找不到元素 ' + ${JSON.stringify(sel)}); el.value = ${JSON.stringify(value)}; el.dispatchEvent(new Event(${JSON.stringify(event)}, {bubbles: true})); return true; })()`);
const idle = `document.getElementById('b-tool').textContent === '没有调试工具在跑' && document.getElementById('c-state').textContent !== '正在启动'`;
const starting = `document.getElementById('c-state').textContent === '正在启动' || document.getElementById('c-state').textContent === '运行中'`;
const viewport = (width, height) => send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
const open = async () => {
  await send('Page.navigate', {url: `${BASE}/vision-tools.html`});
  await waitFor(`document.querySelectorAll('#catalog article.tool').length > 0 && document.querySelectorAll('#facts-list .fact').length > 0`, 20000);
  await sleep(1500);
};
const want = step => !ONLY || ONLY.has(step);
const step = async (name, fn) => {
  if (!want(name)) return;
  process.stdout.write(`[${name}] `);
  try { await fn(); process.stdout.write('ok\n'); } catch (e) { check(`${name} 这一步没走完`, false, e.message); process.stdout.write(`失败：${e.message}\n`); }
};

const readTool = id => ev(`(() => { const a = document.querySelector(${JSON.stringify(T(id))}); return {
  checked: [...a.querySelectorAll('[role=radio]')].filter(r => r.getAttribute('aria-checked') === 'true').map(r => r.dataset.mode),
  cmd: a.querySelector('.cmd code').textContent, help: a.querySelector('.mode-help .help').textContent,
  tags: [...a.querySelectorAll('.mode-help .tag')].map(t => t.textContent),
  runLabel: a.querySelector('.btn-run').textContent, kind: a.querySelector('.btn-run').dataset.kind,
  disabled: a.querySelector('.btn-run').disabled, why: a.querySelector('.why').textContent,
  shownParams: [...a.querySelectorAll('.field')].filter(f => !f.hidden).map(f => f.dataset.param)}; })()`);
const readRun = () => ev(`({state: document.getElementById('c-state').textContent, cls: document.getElementById('c-state').className,
  title: document.getElementById('c-title').textContent, time: document.getElementById('c-time').textContent,
  bTool: document.getElementById('b-tool').textContent, resultsHidden: document.getElementById('results').hidden,
  dir: document.getElementById('results-dir').textContent, shots: [...document.querySelectorAll('#shots .shot')].map(s => s.title),
  files: [...document.querySelectorAll('#files summary')].map(s => s.textContent),
  log: document.getElementById('log').textContent.slice(0, 400), stopDisabled: document.getElementById('b-stop').disabled,
  inputHidden: document.getElementById('input-row').hidden})`);
const STATS = `(() => {
  const vis = el => !el.hidden && el.offsetParent !== null;
  const tools = [...document.querySelectorAll('#catalog article.tool')];
  const fams = [...document.querySelectorAll('#catalog details.family')];
  return {tools: tools.length, visibleTools: tools.filter(vis).length, families: fams.length, visibleFamilies: fams.filter(vis).length,
    openFamilies: fams.filter(f => f.open).length, overflow: document.documentElement.scrollWidth - window.innerWidth,
    badges: [...document.querySelectorAll('header .badge')].map(b => b.textContent + ' | ' + b.className),
    facts: [...document.querySelectorAll('#facts-list .fact')].map(f => f.textContent),
    title: document.title, h1: document.querySelector('h1').textContent,
    missingIcons: [...document.querySelectorAll('svg use')].filter(u => !document.querySelector(u.getAttribute('href'))).map(u => u.getAttribute('href')),
    links: [...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href') + ' → ' + a.textContent.trim())};
})()`;
const post = async (route, body) => {
  const res = await fetch(`${BASE}/api/mission${route}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  return {status: res.status, body: (await res.text()).slice(0, 200)};
};

try {
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Network.enable');
  await send('Fetch.enable', {patterns: [{urlPattern: '*/api/mission/*', requestStage: 'Request'}]});
  await send('Page.addScriptToEvaluateOnNewDocument', {source: `(() => {
    window.__log = []; const t0 = performance.now();
    const at = () => (performance.now() - t0).toFixed(0).padStart(6) + 'ms';
    for (const name of ['showModal', 'close']) {
      const orig = HTMLDialogElement.prototype[name];
      HTMLDialogElement.prototype[name] = function (...a) { window.__log.push(at() + ' ' + this.id + '.' + name + ' open=' + this.open); return orig.apply(this, a); };
    }
    document.addEventListener('close', e => window.__log.push(at() + ' ' + e.target.id + ' event close'), true);
    document.addEventListener('cancel', e => window.__log.push(at() + ' ' + e.target.id + ' event cancel'), true);
    document.addEventListener('click', e => window.__log.push(at() + ' click ' + (e.target.id || e.target.className || e.target.tagName)), true);
  })();`});
  await viewport(1440, 900);

  await step('idle', async () => {
    await open();
    const s = await ev(STATS);
    report.idle = s;
    check('25 个工具都渲染了', s.tools === 25, s.tools);
    check('图标都有对应的符号', s.missingIcons.length === 0, s.missingIcons);
    check('1440 宽没有横向溢出', s.overflow <= 1, s.overflow);
    check('后端、mission2 两个徽标都读到了', !s.badges.some(b => b.includes('检测中')), s.badges);
    check('当前配置读到了', s.facts.length >= 5, s.facts);
    for (const href of s.links.map(l => l.split(' → ')[0])) {
      const res = await fetch(`${BASE}${href}`);
      check(`页面里的链接 ${href} 能打开`, res.status === 200, res.status);
    }
    await shot('01-idle-1440');
    await shot('02-idle-1440-lower', '#t-tam_pick_lift');
  });

  await step('mode', async () => {
    const a = await readTool('tam_pick_lift');
    await click(`${T('tam_pick_lift')} [role=radio][data-mode="plan"]`);
    const b = await readTool('tam_pick_lift');
    await click(`${T('tam_pick_lift')} [role=radio][data-mode="execute"]`);
    const c = await readTool('tam_pick_lift');
    report.modes = {perception: a, plan: b, execute: c};
    check('默认是「只拍照检查」，命令不带 --execute', a.checked.join() === 'perception' && !a.cmd.includes('--execute'), a.cmd);
    check('切到「生成计划」后命令和标签跟着变（这种跑法不带额外参数）', !b.cmd.includes('--perception-only') && !b.cmd.includes('--execute') && b.tags.includes('读机器人'), `${b.cmd} ${b.tags}`);
    check('切到「真机执行」后带 --execute、标动臂', c.cmd.includes('--execute') && c.tags.includes('动臂') && c.kind === 'motion' && !c.disabled, `${c.cmd} ${c.tags}`);
    await ev(`(() => { const r = document.querySelector(${JSON.stringify(`${T('tam_pick_lift')} [role=radio][data-mode="plan"]`)}); r.focus(); r.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true})); return true; })()`);
    const k = await readTool('tam_pick_lift');
    check('方向键右从「生成计划」跳到「真机执行」，焦点跟着走', k.checked.join() === 'execute' && await ev('document.activeElement.dataset.mode') === 'execute', k.checked);
    await shot('03-tool-execute', T('tam_pick_lift'));
    await click(`${T('component_cycle')} [role=radio][data-mode="execute"]`);
    const d = await readTool('component_cycle');
    check('按元件抓放：三个下拉都在命令里', /--component \S+ .*--state \S+ .*--destination \S+/.test(d.cmd), d.cmd);
  });

  await step('validate', async () => {
    await click(`${T('tam_pick_lift')} [role=radio][data-mode="execute"]`);
    await typeInto('#p-tam_pick_lift-pregrasp', '999');
    await click(`${T('tam_pick_lift')} .btn-run`);
    const v = await ev(`({open: document.getElementById('confirm').open, invalid: document.getElementById('p-tam_pick_lift-pregrasp').getAttribute('aria-invalid'),
      err: document.getElementById('p-tam_pick_lift-pregrasp-err').textContent, focus: document.activeElement.id})`);
    check('参数越界：不弹确认、标出错误、焦点落到出错的输入框', !v.open && v.invalid === 'true' && v.err.includes('之间') && v.focus === 'p-tam_pick_lift-pregrasp', v);
    await shot('04-validation', T('tam_pick_lift'));
    await typeInto('#p-tam_pick_lift-pregrasp', '');
    const blank = await readTool('tam_pick_lift');
    check('参数清空：命令里留占位符', blank.cmd.includes('<'), blank.cmd);
    await typeInto('#p-tam_pick_lift-pregrasp', '60');
  });

  await step('confirm-run', async () => {
    await click(`${T('tam_pick_lift')} .btn-run`);
    const dlg = await ev(`({open: document.getElementById('confirm').open, title: document.getElementById('confirm-title').textContent,
      risks: [...document.querySelectorAll('#confirm-risks .tag')].map(t => t.textContent), note: document.getElementById('confirm-note').textContent,
      cmd: document.getElementById('confirm-cmd').textContent, count: document.getElementById('confirm-count').value,
      countHidden: document.getElementById('confirm-count-wrap').hidden, focus: document.activeElement.id,
      ok: document.getElementById('confirm-ok').textContent, okClass: document.getElementById('confirm-ok').className})`);
    report.confirm = dlg;
    check('动臂的指令先弹确认：标题、三类风险、倒计时默认 3 秒', dlg.open && dlg.title.includes('TAM 电感') && dlg.risks.join() === '开相机,动臂,动夹爪' && dlg.count === '3' && !dlg.countHidden && dlg.okClass === 'danger', dlg);
    await shot('05-confirm-dialog');
    await typeInto('#confirm-count', '0');
    await click('#confirm-ok');
    await waitFor(starting, 8000);
    await waitFor(idle, 20000);
    await sleep(1500);
    await ev(`(() => { document.getElementById('results').scrollIntoView({block: 'start'}); return true; })()`);
    await sleep(1500);
    const r = await readRun();
    report.afterRun = r;
    check('运行后：状态「已完成」、标题和日志都换成了这次的', r.state === '已完成' && r.title.includes('TAM 电感') && r.log.includes('抓取'), r);
    check('运行后：结果区出现这一轮的图片和文件', !r.resultsHidden && r.shots.length === 1 && r.files.join() === 'predictions.json', r);
    const img = await ev(`[...document.querySelectorAll('#shots img')].map(i => i.complete && i.naturalWidth > 0)`);
    check('结果图能显示', img.every(Boolean), img);
    await click('#files summary');
    await waitFor(`document.querySelector('#files details pre') !== null`, 8000);
    const pre = await ev(`document.querySelector('#files details pre').textContent`);
    check('结果 JSON 展开后排了版', pre.includes('"class": "TAM电感"'), pre.slice(0, 80));
    await shot('06-after-run');
    await click('#shots .shot');
    await waitFor(`document.getElementById('lightbox').open`);
    await sleep(400);
    await shot('07-lightbox');
    await click('#lb-close');
    check('大图能关', !(await ev(`document.getElementById('lightbox').open`)));
  });

  await step('yolo', async () => {
    await click(`${T('yolo_capture')} .btn-run`);
    const noDialog = await ev(`document.getElementById('confirm').open`);
    try { await waitFor(starting, 8000); } catch (e) {
      console.log('诊断：', JSON.stringify(await ev(`({alerts: [...document.querySelectorAll('#alerts .alert')].map(a => a.textContent), state: document.getElementById('c-state').textContent, bTool: document.getElementById('b-tool').textContent, disabled: document.querySelector('article.tool[data-tool=yolo_capture] .btn-run').disabled, reqs: performance.getEntriesByType('resource').filter(e => e.name.includes('/tools/')).slice(-5).map(e => e.name.split('/api/mission')[1] + ' ' + Math.round(e.duration) + 'ms')})`), null, 1));
      throw e; }
    await waitFor(idle, 20000);
    await sleep(1500);
    await ev(`(() => { document.getElementById('results').scrollIntoView({block: 'start'}); return true; })()`);
    await sleep(1200);
    const r = await readRun();
    report.afterYolo = r;
    check('只拍照的指令不弹确认', !noDialog);
    check('只拍照识别：两张结果图 + 预测文件', r.state === '已完成' && r.shots.length === 2 && r.dir.includes('yolo_live_test'), r);
    await shot('08-after-yolo');
  });

  await step('hints', async () => {
    const y = await ev(`(() => { const a = document.querySelector('article.tool[data-tool="yolo_saved"]'); const i = a.querySelector('input[type=text]');
      return {value: i.value, options: [...a.querySelectorAll('datalist option')].map(o => o.value), cmd: a.querySelector('.cmd code').textContent}; })()`);
    check('离线识别：采集目录默认选最新采过的一组，下拉里只有采过图的目录', y.value === 'camera_reports/20261204T161018_832266Z_rgbd' && y.options.length === 2 && y.cmd.includes('--capture-dir camera_reports/20261204T161018_832266Z_rgbd'), y);
    await click(`${T('yolo_saved')} .btn-run`);
    await waitFor(starting, 8000);
    await waitFor(idle, 20000);
    await sleep(600);
    const ok = await ev(`[...document.querySelectorAll('#alerts .alert')].map(a => a.textContent)`);
    check('正常结束时不弹失败提示', !ok.some(x => x.includes('没有跑完')), ok);
    await click(`${T('tam_pick_lift')} [role=radio][data-mode="perception"]`);
    await click(`${T('tam_pick_lift')} .btn-run`);
    await waitFor(starting, 8000);
    await waitFor(idle, 20000);
    await sleep(600);
    const h = await ev(`({alerts: [...document.querySelectorAll('#alerts .alert')].map(a => a.textContent), state: document.getElementById('c-state').textContent,
      dirs: [...document.querySelectorAll('#results-dir')].map(e => e.textContent), shots: document.querySelectorAll('#shots .shot').length})`);
    check('失败时提示最后一句和下一步（没找到料盘）', h.state.includes('失败') && h.alerts.some(x => x.includes('没有跑完') && x.includes('未定位到深蓝料盘') && x.includes('结果图')), h);
    await click(`${T('camera_capture')} .btn-run`);
    await waitFor(starting, 8000);
    await waitFor(idle, 20000);
    await sleep(1500);
    const c = await readRun();
    check('只采 RGB-D 的工具：结果区显示 camera_reports 下的图', c.dir.includes('camera_reports/20261204T161018_832266Z_rgbd') && c.shots.length === 1 && c.state === '已完成', c);
    const gone = await ev(`document.querySelectorAll('#alerts .alert').length`);
    check('再跑一个正常的指令，上一次的失败提示会清掉', gone === 0, gone);
    await ev(`(() => { document.getElementById('alerts').scrollIntoView({block: 'start'}); return true; })()`);
    await shot('17-failure-hint');
  });

  await step('filter', async () => {
    await typeInto('#q', '标定');
    await sleep(250);
    const f = await ev(`({tools: [...document.querySelectorAll('#catalog article.tool')].filter(a => !a.hidden).map(a => a.dataset.tool),
      families: [...document.querySelectorAll('details.family')].filter(d => !d.hidden).map(d => d.dataset.family),
      open: [...document.querySelectorAll('details.family')].filter(d => !d.hidden && d.open).length})`);
    check('筛选「标定」：只剩手眼标定一族、自动展开', f.families.length === 1 && f.families[0] === 'calibration' && f.open === 1, f);
    await shot('09-filter', 'aside');
    await typeInto('#q', 'zzzz');
    const none = await ev(`({tools: [...document.querySelectorAll('#catalog article.tool')].filter(a => !a.hidden).length,
      text: document.getElementById('catalog').textContent.slice(0, 80)})`);
    check('筛选没有命中：一个都不剩', none.tools === 0, none);
    await typeInto('#q', '');
    const all = await ev(`[...document.querySelectorAll('#catalog article.tool')].filter(a => !a.hidden).length`);
    check('清空筛选：全部回来', all === 25, all);
  });

  await step('interactive', async () => {
    await click(`${T('film_state_references')} .btn-run`);
    await waitFor(`!document.getElementById('input-row').hidden`, 10000);
    await click('#input-row [data-text="START"]');
    try { await waitFor(`document.getElementById('log').textContent.includes('已拍照 1')`, 10000); }
    catch (e) { console.log('诊断：', JSON.stringify(await ev(`({alerts: [...document.querySelectorAll('#alerts .alert')].map(a => a.textContent), inputHidden: document.getElementById('input-row').hidden, log: document.getElementById('log').textContent.slice(-300), state: document.getElementById('c-state').textContent})`))); throw e; }
    await ev(`(() => { document.getElementById('console-title').scrollIntoView({block: 'start'}); return true; })()`);
    await shot('10-interactive');
    await click('#input-row [data-text=""]');
    await click('#input-row [data-text=""]');
    await waitFor(idle, 20000);
    await sleep(800);
    const r = await readRun();
    check('交互式：快捷键发得出去、采满后自己结束', r.state === '已完成' && r.inputHidden && r.log.includes('已拍照 3'), r.log.slice(-120));
    await click(`${T('film_state_references')} .btn-run`);
    await waitFor(`!document.getElementById('input-row').hidden`, 10000);
    await typeInto('#i-text', 'START', 'keydown');
    await ev(`(() => { const i = document.getElementById('i-text'); i.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true})); return true; })()`);
    await waitFor(`document.getElementById('log').textContent.includes('已拍照 1')`, 10000);
    await click('#b-stop');
    await waitFor(`document.getElementById('c-state').textContent === '已停止'`, 20000);
    const s = await readRun();
    check('停止键：最后显示「已停止」、停止键变灰', s.stopDisabled && s.inputHidden, s.state);
    await shot('11-stopped', '#console-title');
  });

  await step('mission', async () => {
    await fetch(`${BASE}/__ctl/mission_on`);
    await waitFor(`document.querySelector(${JSON.stringify(`${T('tam_pick_lift')} .btn-run`)}).disabled`, 10000);
    const a = await readTool('tam_pick_lift'), b = await readTool('yolo_capture');
    const api = await post('/tools/run', {tool: 'yolo_capture', mode: 'run', params: {}, confirm: true});
    check('mission2 在跑：页面禁用运行键并写明原因，后端也拒绝', a.disabled && a.why === 'mission2 正在运行' && b.disabled && api.status >= 400 && api.body.includes('mission2'), `${a.why} | ${api.status} ${api.body}`);
    await shot('12-mission-running', T('yolo_capture'));
    await fetch(`${BASE}/__ctl/mission_off`);
    await waitFor(`!document.querySelector(${JSON.stringify(`${T('tam_pick_lift')} .btn-run`)}).disabled`, 10000);
  });

  await step('nomotion', async () => {
    await fetch(`${BASE}/__ctl/nomotion`);
    await waitFor(`document.getElementById('b-backend').textContent.includes('只读')`, 10000);
    await click(`${T('tam_pick_lift')} [role=radio][data-mode="execute"]`);
    await waitFor(`document.querySelector(${JSON.stringify(`${T('tam_pick_lift')} .btn-run`)}).disabled`, 10000);
    await sleep(200);
    const a = await readTool('tam_pick_lift'), b = await readTool('yolo_capture');
    await click(`${T('left_gripper')} [role=radio][data-mode="position"]`);
    const c = await readTool('left_gripper');
    await click(`${T('left_gripper')} [role=radio][data-mode="read"]`);
    const d = await readTool('left_gripper');
    const api = await post('/tools/run', {tool: 'left_gripper', mode: 'position', params: {position: 0}, confirm: true});
    check('只读模式：动臂/动夹爪的指令禁用，拍照和只读的照常', a.disabled && a.why.includes('只读') && !b.disabled && c.disabled && !d.disabled, `${a.why} | ${b.runLabel} | ${c.why} | ${d.runLabel}`);
    check('只读模式：绕过页面直接调接口也被拒绝', api.status === 403, api);
    await shot('13-nomotion', 'header');
    await fetch(`${BASE}/__ctl/motion`);
    await waitFor(`document.getElementById('b-backend').textContent.includes('在线')`, 10000);
    await click(`${T('tam_pick_lift')} [role=radio][data-mode="perception"]`);
    await click(`${T('left_gripper')} [role=radio][data-mode="read"]`);
    await waitFor(`!document.querySelector(${JSON.stringify(`${T('tam_pick_lift')} .btn-run`)}).disabled`, 10000);
  });

  await step('graspz', async () => {
    await ev(`(() => { document.querySelector('article.tool[data-tool="grasp_z"]').scrollIntoView({block: 'start'}); return true; })()`);
    await waitFor(`document.querySelector('article.tool[data-tool="grasp_z"] table.z tbody tr') !== null`, 10000);
    const z = await ev(`({rows: [...document.querySelectorAll('table.z tbody tr')].map(tr => tr.textContent), line: document.querySelector('article.tool[data-tool="grasp_z"] .state-line').textContent})`);
    report.graspZ = z;
    await click('article.tool[data-tool="grasp_z"] .btn-run');
    const dlg = await ev(`({open: document.getElementById('confirm').open, title: document.getElementById('confirm-title').textContent, cmd: document.getElementById('confirm-cmd').textContent, countHidden: document.getElementById('confirm-count-wrap').hidden, ok: document.getElementById('confirm-ok').textContent, okClass: document.getElementById('confirm-ok').className})`);
    check('改抓取 Z：先弹确认、写明改哪个、不是动臂样式', dlg.open && dlg.title.startsWith('确认修改抓取 Z') && dlg.countHidden && dlg.ok === '确认写入' && dlg.okClass === '', dlg);
    await shot('14-grasp-z-confirm');
    await click('#confirm-cancel');
    check('确认框能取消', !(await ev(`document.getElementById('confirm').open`)));
  });

  await step('countdown', async () => {
    const before = await ev(`document.getElementById('c-state').textContent`);
    const mark = await ev('window.__log.length');
    await click(`${T('zlpfc_pick_lift')} [role=radio][data-mode="execute"]`);
    await click(`${T('zlpfc_pick_lift')} .btn-run`);
    await ev(`(() => { document.getElementById('confirm-count').value = '2'; return true; })()`);
    await click('#confirm-ok');
    await sleep(600);
    const a = await ev(`({open: document.getElementById('confirm').open, ok: document.getElementById('confirm-ok').textContent, cancel: document.getElementById('confirm-cancel').disabled, state: document.getElementById('c-state').textContent})`);
    await shot('15-countdown');
    await click('#confirm-ok');
    await sleep(2600);   // 等过倒计时该结束的时刻，确认没有启动
    const b = await ev(`({open: document.getElementById('confirm').open, state: document.getElementById('c-state').textContent, bTool: document.getElementById('b-tool').textContent})`);
    check('倒计时中：确认键变成「取消启动」，点了就不启动', a.open && a.ok.includes('取消启动（2）') && a.cancel && b.open === false && b.state === before && b.bTool === '没有调试工具在跑', `${JSON.stringify(a)} → ${JSON.stringify(b)}`);
    await click(`${T('zlpfc_pick_lift')} .btn-run`);
    await click('#confirm-ok');
    await sleep(400);
    const esc = async () => {
      for (const type of ['keyDown', 'keyUp']) await send('Input.dispatchKeyEvent', {type, key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27});
    };
    await esc();
    await sleep(2600);
    const c = await ev(`({open: document.getElementById('confirm').open, state: document.getElementById('c-state').textContent, bTool: document.getElementById('b-tool').textContent})`);
    check('倒计时中按 Esc：取消启动', c.open === false && c.state === before && c.bTool === '没有调试工具在跑', c);
    // 倒计时走完：真的启动
    await click(`${T('zlpfc_pick_lift')} .btn-run`);
    await ev(`(() => { document.getElementById('confirm-count').value = '1'; return true; })()`);
    await click('#confirm-ok');
    await sleep(1300);
    const d = await ev(`({open: document.getElementById('confirm').open, state: document.getElementById('c-state').textContent, bTool: document.getElementById('b-tool').textContent})`);
    check('倒计时走完会启动（最后存的秒数是 1）', !d.open && (d.state === '正在启动' || d.state === '运行中' || d.state === '已完成'), d);
    await waitFor(idle, 20000);
    console.log((await ev(`window.__log.slice(${mark})`)).join('\n'));
  });

  await step('offline', async () => {
    offline = {error: '任务后端不可达：[Errno 111] Connection refused'};
    await send('Page.navigate', {url: `${BASE}/vision-tools.html`});
    await waitFor(`document.getElementById('catalog').textContent.includes('指令清单读不到')`, 10000);
    await sleep(13000);
    const s = await ev(STATS);
    const alerts = await ev(`[...document.querySelectorAll('#alerts .alert')].map(a => a.textContent)`);
    check('后端断开：清单处显示原因和重试键', s.tools === 0 && (await ev(`document.getElementById('catalog').textContent`)).includes('Connection refused'), s.tools);
    check('后端断开：徽标变「连不上」，三次失败后出一条提示', s.badges.some(b => b.includes('连不上')) && alerts.length === 1 && alerts[0].includes('8934'), `${s.badges} ${alerts}`);
    await shot('16-offline');
    offline = null;
    await click('#catalog button');
    await waitFor(`document.querySelectorAll('#catalog article.tool').length > 0`, 10000);
    await waitFor(`document.getElementById('b-backend').textContent.includes('在线')`, 15000);
    await sleep(300);
    const back = await ev(`({badges: [...document.querySelectorAll('header .badge')].map(b => b.textContent), alerts: document.querySelectorAll('#alerts .alert').length})`);
    check('后端恢复：点重试后清单回来，断线提示撤掉', back.badges.some(b => b.includes('在线')) && back.alerts === 0, back);
  });

  await step('widths', async () => {
    for (const [w, h, sideBySide] of [[1024, 800, true], [768, 1024, false], [390, 844, false]]) {
      await viewport(w, h);
      await open();
      const s = await ev(STATS);
      const layout = await ev(`(() => { const a = document.querySelector('aside').getBoundingClientRect(), m = document.querySelector('main').getBoundingClientRect();
        return {side: a.right <= m.left + 1, factsHidden: document.getElementById('facts-list').hidden, factsH: Math.round(document.querySelector('.facts').getBoundingClientRect().height),
          up: getComputedStyle(document.getElementById('b-up')).display !== 'none'}; })()`);
      check(`宽度 ${w}：没有横向溢出、25 个工具都在、${sideBySide ? '目录和输出台左右并排' : '目录在上、输出台在下'}`,
        s.overflow <= 1 && s.visibleTools === 25 && layout.side === sideBySide && layout.up === !sideBySide && layout.factsHidden === (w <= 620), JSON.stringify({overflow: s.overflow, ...layout}));
      if (w === 1440) {}
      await shot(`20-w${w}-top`);
      await shot(`21-w${w}-tool`, T('tam_pick_lift'));
      if (!sideBySide) {
        await click(`${T('yolo_capture')} .btn-run`);
        await waitFor(starting, 8000);
        await sleep(300);
        const v = await ev(`(() => { const r = document.getElementById('console-title').getBoundingClientRect(); return {top: Math.round(r.top), bottom: Math.round(r.bottom), h: window.innerHeight}; })()`);
        check(`宽度 ${w}：点了运行自动滚到输出台`, v.top >= 0 && v.top < v.h, v);
        await shot(`22-w${w}-console`);
        await click('#b-up');
        await sleep(300);
        const u = await ev(`(() => { const r = document.getElementById('q').getBoundingClientRect(); return r.top >= 0 && r.bottom <= window.innerHeight; })()`);
        check(`宽度 ${w}：「指令目录」键回到筛选框`, u);
        await waitFor(idle, 20000);
      } else await shot(`22-w${w}-console`, '#console-title');
    }
  });

  await step('facts-strip', async () => {
    await viewport(1440, 900);
    await open();
    const f = await ev(`({h: Math.round(document.querySelector('.facts').getBoundingClientRect().height), n: document.querySelectorAll('#facts-list .fact').length,
      tops: [...new Set([...document.querySelectorAll('#facts-list .fact')].map(e => Math.round(e.getBoundingClientRect().top)))].length})`);
    check('当前配置：六项排成一行、整条不到 120px（改之前 150px）', f.n === 6 && f.tops === 1 && f.h < 120, f);
    await click(`${T('yolo_capture')} .btn-run`);
    await waitFor(starting, 8000);
    await waitFor(idle, 20000);
    await sleep(1500);
    const c = await ev(`(() => { const sub = document.querySelector('.console-sub').getBoundingClientRect(), log = document.querySelector('.log-wrap').getBoundingClientRect(), code = document.querySelector('.console-sub code').getBoundingClientRect();
      return {subBottom: Math.round(sub.bottom), logTop: Math.round(log.top), codeBottom: Math.round(code.bottom), codeLines: Math.round(code.height / 16.5)}; })()`);
    check('结果区出现后，输出台的命令行没有被挤掉', c.codeBottom <= c.logTop && c.codeLines === 2, c);
    await shot('23-after-run-1440');
  });

  await step('facts', async () => {
    await viewport(1440, 900);
    await open();
    await click('#facts-toggle');
    const a = await ev(`({hidden: document.getElementById('facts-list').hidden, expanded: document.getElementById('facts-toggle').getAttribute('aria-expanded')})`);
    await click('#facts-toggle');
    const b = await ev(`({hidden: document.getElementById('facts-list').hidden, expanded: document.getElementById('facts-toggle').getAttribute('aria-expanded')})`);
    check('当前配置能折叠、展开', a.hidden && a.expanded === 'false' && !b.hidden && b.expanded === 'true', `${JSON.stringify(a)} ${JSON.stringify(b)}`);
  });
} finally {
  ws.close();
  chrome.kill('SIGKILL');
  await sleep(500);
  try { fs.rmSync(profile, {recursive: true, force: true}); } catch { /* 没删掉也不影响 */ }
}

const failed = report.checks.filter(c => !c.ok);
console.log(`\n检查 ${report.checks.length} 项，没过 ${failed.length} 项；控制台错误 ${report.errors.length} 条，警告 ${report.warnings.length} 条，4xx/5xx ${report.badResponses.length} 条`);
for (const c of failed) console.log(`  ✗ ${c.name}\n      ${typeof c.detail === 'string' ? c.detail : JSON.stringify(c.detail)}`);
for (const e of report.errors) console.log(`  error: ${e}`);
for (const w of report.warnings) console.log(`  warning: ${w}`);
for (const r of report.badResponses) console.log(`  http: ${r}`);
fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify(report, null, 1));
process.exit(0);
