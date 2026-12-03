// HS 双臂「数字孪生」窗口
// ---------------------------------------------------------------------------
// 用 three.js 直接解析 URDF（不引 urdf-loader，避免 python -m http.server 下
// 那套 package:// 解析规则再踩一遍），把状态桥读到的关节角实时灌进去。
//
// 数据来源：window.__hsState（robot.html 每次轮询 /api/robot/state 后写入）
//   state.arms.left.joints  = [J1..J9]  gp=2  左臂
//   state.arms.right.joints = [J1..J9]  gp=1  右臂
//   state.end_effectors[ch].position_raw (0=全开, 255=全闭，厂商约定)
//
// 关节映射：
//   Jn_L -> Jn_L_Link   (n=1..7，单位：度)
//   Jn_R -> Jn_R_Link
//   ch2（乐白夹爪，左）-> gripper_l_*   开合按 0..255 线性折成角度
//   ch1（LinkerHand O6，右）-> rh_*
//   腰 waist / 头 H1,H2 控制器没给（gp=0 那 3 个数含义待确认）→ 固定在 0

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';

const BASE = '/twin/robot/';
const ARM_JOINTS = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7'];
const D2R = Math.PI / 180;

// ------------------------------------------------------------------ URDF 解析

function vec3(s, def = [0, 0, 0]) {
  if (!s) return def;
  const p = s.trim().split(/\s+/).map(Number);
  return p.length === 3 && p.every(Number.isFinite) ? p : def;
}

function num(s, def = 0) {
  const v = Number(s);
  return Number.isFinite(v) ? v : def;
}

function childEl(el, tag) {
  for (const c of el.children) if (c.tagName === tag) return c;
  return null;
}

function readOrigin(el) {
  const o = childEl(el, 'origin');
  const pos = new THREE.Vector3(...vec3(o && o.getAttribute('xyz')));
  const [r, p, y] = vec3(o && o.getAttribute('rpy'));
  // URDF 的 rpy 是定轴 XYZ ⇒ R = Rz(y) Ry(p) Rx(r)，对应 three 的 ZYX 序
  const quat = new THREE.Quaternion().setFromEuler(new THREE.Euler(r, p, y, 'ZYX'));
  return { pos, quat };
}

function readColor(el) {
  const mat = childEl(el, 'material');
  if (!mat) return null;
  const c = childEl(mat, 'color');
  if (!c) return null;
  const v = vec3(c.getAttribute('rgba'), [0.72, 0.75, 0.8, 1]);
  return new THREE.Color(v[0], v[1], v[2]);
}

export function parseUrdf(text) {
  const doc = new DOMParser().parseFromString(text, 'application/xml');
  if (doc.querySelector('parsererror')) throw new Error('URDF 解析失败');
  const root = doc.documentElement;
  const links = [];
  const joints = [];
  for (const el of root.children) {
    if (el.tagName === 'link') {
      const name = el.getAttribute('name');
      const visuals = [];
      for (const v of el.children) {
        if (v.tagName !== 'visual') continue;
        const mesh = childEl(childEl(v, 'geometry') || v, 'mesh');
        if (!mesh) continue;
        const file = (mesh.getAttribute('filename') || '').replace(/^package:\/\/[^/]+\//, '');
        if (!file) continue;
        visuals.push({ url: BASE + file, ...readOrigin(v), color: readColor(v) });
      }
      links.push({ name, visuals });
    } else if (el.tagName === 'joint') {
      const ax = childEl(el, 'axis');
      const lim = childEl(el, 'limit');
      const a = vec3(ax && ax.getAttribute('xyz'), [0, 0, 1]);
      joints.push({
        name: el.getAttribute('name'),
        type: el.getAttribute('type') || 'fixed',
        parent: childEl(el, 'parent').getAttribute('link'),
        child: childEl(el, 'child').getAttribute('link'),
        axis: new THREE.Vector3(a[0], a[1], a[2]).normalize(),
        lower: lim && lim.hasAttribute('lower') ? num(lim.getAttribute('lower')) : null,
        upper: lim && lim.hasAttribute('upper') ? num(lim.getAttribute('upper')) : null,
        ...readOrigin(el),
      });
    }
  }
  return { name: root.getAttribute('name') || 'robot', links, joints };
}

// ------------------------------------------------------------------ 网格加载

async function loadMeshes(spec, onProgress) {
  const urls = [...new Set(spec.links.flatMap((l) => l.visuals.map((v) => v.url)))];
  const stl = new STLLoader();
  const gltf = new GLTFLoader();
  const collada = new ColladaLoader();
  const cache = new Map();
  let done = 0;
  await Promise.all(
    urls.map(async (url) => {
      const ext = url.split('.').pop().toLowerCase();
      try {
        if (ext === 'stl') {
          const geo = await stl.loadAsync(url);
          if (!geo.getAttribute('normal')) geo.computeVertexNormals();
          cache.set(url, { kind: 'stl', geo });
        } else if (ext === 'glb' || ext === 'gltf') {
          const g = await gltf.loadAsync(url);
          cache.set(url, { kind: 'obj', obj: g.scene });
        } else if (ext === 'dae') {
          const c = await collada.loadAsync(url);
          // ColladaLoader 见到 <up_axis>Z_UP</up_axis> 会自动给根节点加 -90°X，
          // 但我们的 URDF/three 场景本来就是 Z 向上，要把它撤掉，否则夹爪整体躺倒。
          c.scene.rotation.set(0, 0, 0);
          cache.set(url, { kind: 'obj', obj: c.scene });
        }
      } catch (e) {
        console.warn('[twin] 网格加载失败', url, e);
        cache.set(url, { kind: 'error' });
      }
      done += 1;
      onProgress?.(done, urls.length);
    })
  );
  return cache;
}

function buildVisual(v, cache, fallback) {
  const holder = new THREE.Group();
  holder.position.copy(v.pos);
  holder.quaternion.copy(v.quat);
  const entry = cache.get(v.url);
  if (!entry || entry.kind === 'error') return holder;
  if (entry.kind === 'stl') {
    const mat = new THREE.MeshStandardMaterial({
      color: v.color || fallback,
      metalness: 0.25,
      roughness: 0.52,
    });
    holder.add(new THREE.Mesh(entry.geo, mat));
  } else {
    const obj = entry.obj.clone(true);
    obj.traverse((n) => {
      if (n.isMesh) {
        n.frustumCulled = true;
        if (n.material) n.material.side = THREE.FrontSide;
      }
    });
    holder.add(obj);
  }
  return holder;
}

// ------------------------------------------------------------------ 关节限位

function wrapDeg(v, lowerDeg, upperDeg) {
  if (!Number.isFinite(v)) return { value: 0, wrapped: false, clamped: false };
  if (lowerDeg == null || upperDeg == null) return { value: v, wrapped: false, clamped: false };
  const span = upperDeg - lowerDeg;
  if (span >= 359) {
    // 连续轴：折到 (-180,180]，视觉上等价，也避免数值越滚越大
    const w = ((((v + 180) % 360) + 360) % 360) - 180;
    return { value: w, wrapped: Math.abs(w - v) > 1e-6, clamped: false };
  }
  let d = v;
  while (d > upperDeg) d -= 360;
  while (d < lowerDeg) d += 360;
  const c = Math.min(upperDeg, Math.max(lowerDeg, d));
  return { value: c, wrapped: Math.abs(d - v) > 1e-6, clamped: Math.abs(c - d) > 1e-6 };
}

// ------------------------------------------------------------------ 主体

export async function createTwin(host, opts = {}) {
  const el = typeof host === 'string' ? document.querySelector(host) : host;
  if (!el) throw new Error('找不到孪生容器');
  const onProgress = opts.onProgress || (() => {});
  const onReady = opts.onReady || (() => {});

  const res = await fetch(BASE + 'model.urdf', { cache: 'force-cache' });
  if (!res.ok) throw new Error(`URDF 取不到：HTTP ${res.status}`);
  const spec = parseUrdf(await res.text());
  const cache = await loadMeshes(spec, onProgress);

  // ---------------- 场景
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x0a0c11, 1);
  renderer.domElement.style.display = 'block';
  el.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x0a0c11, 3.4, 7.5);

  // 初始视角和「复位视角」共用；robot.html 用默认，任务页传 { pos, target } 聚焦交接区
  const view = opts.view || { pos: [1.28, -1.30, 1.02], target: [0, 0, 0.44] };

  const camera = new THREE.PerspectiveCamera(40, 1, 0.03, 30);
  camera.up.set(0, 0, 1); // URDF 是 Z 向上
  camera.position.set(...view.pos);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...view.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 0.5;
  controls.maxDistance = 6;
  controls.update();

  scene.add(new THREE.HemisphereLight(0xdce6ff, 0x191d26, 1.5));
  const key = new THREE.DirectionalLight(0xffffff, 2.0);
  key.position.set(1.6, -1.9, 2.4);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x9fc0ff, 0.7);
  fill.position.set(-1.8, 1.4, 1.1);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0x6f8fd8, 0.5);
  rim.position.set(-0.6, -2.0, 0.6);
  scene.add(rim);

  const grid = new THREE.GridHelper(2.4, 24, 0x2c3444, 0x1a1f28);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0.001;
  scene.add(grid);

  // ---------------- 组装机器人
  const linkObjs = new Map();
  const joints = new Map(); // name -> {pivot, axis, lower, upper, cur, tgt}
  for (const l of spec.links) {
    const g = new THREE.Group();
    g.name = l.name;
    for (const v of l.visuals) g.add(buildVisual(v, cache, 0xb9c1cf));
    linkObjs.set(l.name, g);
  }
  const childSet = new Set(spec.joints.map((j) => j.child));
  const rootLink = spec.links.find((l) => !childSet.has(l.name));
  if (!rootLink) throw new Error('URDF 没有根 link');

  for (const j of spec.joints) {
    const parent = linkObjs.get(j.parent);
    const child = linkObjs.get(j.child);
    if (!parent || !child) continue;
    const holder = new THREE.Group();
    holder.position.copy(j.pos);
    holder.quaternion.copy(j.quat);
    const pivot = new THREE.Group();
    holder.add(pivot);
    pivot.add(child);
    parent.add(holder);
    if (j.type === 'revolute' || j.type === 'continuous') {
      joints.set(j.name, {
        pivot,
        axis: j.axis,
        lower: j.lower == null ? null : j.lower / D2R,
        upper: j.upper == null ? null : j.upper / D2R,
        cur: 0,
        tgt: 0,
        wrapped: false,
        clamped: false,
      });
      pivot.quaternion.setFromAxisAngle(j.axis, 0);
    }
  }

  const robot = new THREE.Group();
  robot.add(linkObjs.get(rootLink.name));
  scene.add(robot);

  // ---------------- 关节写入
  // 目标值用度存，渲染时 lerp，避免 200 ms 一次的快照把模型抽帧。
  function setJointDeg(name, deg) {
    const j = joints.get(name);
    if (!j) return null;
    const r = wrapDeg(deg, j.lower, j.upper);
    j.tgt = r.value * D2R;
    j.wrapped = r.wrapped;
    j.clamped = r.clamped;
    j.raw = deg;
    return r;
  }

  // 末端开合：控制器 0 = 全开，255 = 全闭（厂商约定）
  function applyEndEffectors(state) {
    if (!state || !state.end_effectors) return;
    for (const [ch, ee] of Object.entries(state.end_effectors)) {
      const raw = ee?.position_raw;
      if (!Number.isFinite(raw)) continue;
      const closed = Math.min(1, Math.max(0, raw / 255));
      if (ee.kind === 'gripper' || ee.arm === 'left' || String(ch) === '2') {
        // 乐白两指夹爪：joint1 正转、joint2/finger 反转
        const a = closed * (60 * D2R);
        setJointDeg('gripper_l_joint1', a);
        setJointDeg('gripper_l_joint2', -a);
        setJointDeg('gripper_l_joint_finger', -a);
        setJointDeg('gripper_l_link_finger_end_connection_joint', a);
      } else {
        // LinkerHand O6：11 个关节按比例蜷曲
        const f = closed;
        setJointDeg('rh_thumb_cmc_yaw', f * 1.36 * 57.2958);
        setJointDeg('rh_thumb_cmc_pitch', f * 0.58 * 57.2958);
        setJointDeg('rh_thumb_ip', f * 1.08 * 57.2958);
        for (const finger of ['index', 'middle', 'ring', 'pinky']) {
          setJointDeg(`rh_${finger}_mcp_pitch`, f * 1.6 * 57.2958);
          setJointDeg(`rh_${finger}_dip`, f * 1.43 * 57.2958);
        }
      }
    }
  }

  let live = true;
  let lastState = null;

  function applyState(state) {
    if (!state || !state.arms) return;
    lastState = state;
    if (!live) return;
    for (const side of ['left', 'right']) {
      const arm = state.arms[side];
      const vals = arm?.joints;
      if (!Array.isArray(vals)) continue;
      const suf = side === 'left' ? '_L' : '_R';
      for (let i = 0; i < ARM_JOINTS.length; i++) {
        if (Number.isFinite(vals[i])) setJointDeg(ARM_JOINTS[i] + suf, vals[i]);
      }
    }
    applyEndEffectors(state);
  }

  // ---------------- 渲染循环
  let visible = true;
  const io = new IntersectionObserver(
    (es) => { visible = es.some((e) => e.isIntersecting); },
    { threshold: 0.01 }
  );
  io.observe(el);

  function resize() {
    const w = el.clientWidth || 640;
    const h = el.clientHeight || 420;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(el);
  resize();

  let last = performance.now();
  let fpsAcc = 0;
  let fpsN = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.12, (now - last) / 1000);
    last = now;
    const k = 1 - Math.exp(-dt * 14); // 平滑系数：与快照 200 ms 解耦
    for (const j of joints.values()) {
      if (Math.abs(j.tgt - j.cur) < 1e-5) {
        if (j.cur !== j.tgt) {
          j.cur = j.tgt;
          j.pivot.quaternion.setFromAxisAngle(j.axis, j.cur);
        }
        continue;
      }
      j.cur += (j.tgt - j.cur) * k;
      j.pivot.quaternion.setFromAxisAngle(j.axis, j.cur);
    }
    if (!visible) return;
    controls.update();
    renderer.render(scene, camera);
    fpsAcc += dt;
    fpsN += 1;
  }
  requestAnimationFrame(frame);

  // ---------------- 对外接口
  const api = {
    spec,
    setJointDeg,
    applyState,
    joints,
    scene,                       // 任务页往里加轨迹线、标记用；robot.html 不用
    add(obj) { scene.add(obj); },
    remove(obj) { scene.remove(obj); },
    fps: () => (fpsAcc > 0 ? fpsN / fpsAcc : 0),
    resetView() {
      camera.position.set(...view.pos);
      controls.target.set(...view.target);
      controls.update();
    },
    frontView() {
      camera.position.set(1.95, 0, 0.62);
      controls.target.set(0, 0, 0.5);
      controls.update();
    },
    sideView() {
      camera.position.set(0.1, -2.05, 0.62);
      controls.target.set(0, 0, 0.5);
      controls.update();
    },
    setLive(v) { live = !!v; if (v && lastState) applyState(lastState); },
    get live() { return live; },
    dispose() {
      io.disconnect();
      ro.disconnect();
      renderer.dispose();
      el.innerHTML = '';
    },
  };
  onReady(api);
  return api;
}
