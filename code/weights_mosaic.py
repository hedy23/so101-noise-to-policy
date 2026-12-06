"""Interactive weight mosaic: every weight is one pixel; hover/click shows its exact value.

usage: python weights_mosaic.py ../weights/rgb_policy_final.pt ../docs/weights_mosaic.html
"""
import base64
import json
import sys

import numpy as np
import torch

# (name prefix, group id, title, plain-language intro)
GROUPS = [
    ("enc.0.", "left", "① 왼쪽 카메라 인코더", "rgb_scene_left 화면을 보고 특징 256개를 뽑습니다. 합성곱 5층(conv1–conv5)과 GroupNorm 4층으로 이루어져 있습니다."),
    ("enc.1.", "right", "② 오른쪽 카메라 인코더", "rgb_scene_right 화면용입니다. 구조는 ①과 같고, 값은 따로 학습됐습니다."),
    ("enc.2.", "wrist", "③ 손목 카메라 인코더", "wrist_rgb(그리퍼에 달린 카메라) 화면용입니다. 구조는 ①과 같습니다."),
    ("head.", "head", "④ 결합 MLP", "카메라 3대의 특징 768개(256×3)를 합쳐, 앞으로 4스텝 동안의 행동 24개(4스텝 × 관절 5개 + 그리퍼)를 냅니다."),
    ("a_", "norm", "⑤ 출력 정규화 값", "신경망 출력은 표준화된 값입니다. ‘출력 × a_std + a_mean’을 해야 실제 관절 각도(rad)와 그리퍼 간격(mm)이 됩니다."),
]

ROLE = {
    "net.0.weight": "화면에서 색 경계·모서리 같은 가장 기본적인 무늬를 찾는 5×5 필터 32개입니다. 입력 9칸 = RGB 3색 × 시점 3개(t, t−0.2 s, t−0.6 s). 한 줄 안에서 시점끼리 색이 다르면 ‘움직임’에 반응하는 필터입니다.",
    "net.3.weight": "conv1이 찾은 무늬 32종을 조합해 조금 더 큰 모양을 찾는 3×3 필터 64개입니다.",
    "net.6.weight": "더 큰 모양(캔 윤곽, 셔틀 가장자리 등)을 찾는 3×3 필터 96개입니다.",
    "net.9.weight": "화면을 한 번 더 줄이면서 물체 단위 특징을 만드는 3×3 필터 96개입니다.",
    "net.12.weight": "마지막 합성곱. 출력 96채널이 각각 ‘어디에 무엇이 있는지’를 나타내는 지도가 됩니다.",
    "pool_fc.weight": "화면 전체를 평균 낸 특징 96개를 요약값 64개로 바꿉니다(장면 전체 분위기).",
    "head.0.weight": "카메라 3대 특징을 합치는 층. 열 0–255 = 왼쪽, 256–511 = 오른쪽, 512–767 = 손목 카메라입니다. 카메라마다 앞 192개는 물체 위치(keypoint x·y), 뒤 64개는 평균 특징입니다.",
    "head.3.weight": "은닉층. 뉴런 512개가 서로 정보를 섞습니다.",
    "head.5.weight": "출력층. 행 24개 = 4스텝 × 6값. 행 0–5가 지금 실행할 1스텝째(관절 5개 + 그리퍼)입니다.",
    "a_mean": "행동 평균. [0–4] 관절(rad), [5] 그리퍼 간격(mm).",
    "a_std": "행동 표준편차. 그리퍼 간격이 18.5 mm로 가장 큽니다(쥐었다 놓기).",
}
CONV_BIAS = "필터마다 더하는 상수입니다."
GN_W = "GroupNorm 크기 조절값. 1 근처면 정상입니다(채널 출력을 몇 배로 키울지)."
GN_B = "GroupNorm 기준점. 0 근처면 정상입니다."
FC_BIAS = "뉴런마다 더하는 상수입니다."

KIND = {"net.0.": "conv1 5×5", "net.3.": "conv2 3×3", "net.6.": "conv3 3×3", "net.9.": "conv4 3×3",
        "net.12.": "conv5 3×3", "net.1.": "GroupNorm 1", "net.4.": "GroupNorm 2", "net.7.": "GroupNorm 3",
        "net.10.": "GroupNorm 4", "pool_fc.": "평균 풀링 FC", "head.0.": "FC 768→512", "head.3.": "FC 512→512",
        "head.5.": "출력 FC 512→24", "a_mean": "행동 평균", "a_std": "행동 표준편차"}


def describe(name):
    kind = next((v for k, v in KIND.items() if k in name), name)
    suffix = " 가중치" if name.endswith("weight") else " 편향" if name.endswith("bias") else ""
    role = next((v for k, v in ROLE.items() if name.endswith(k)), None)
    if role is None:
        if "GroupNorm" in kind:
            role = GN_W if name.endswith("weight") else GN_B
        elif "conv" in kind:
            role = CONV_BIAS
        else:
            role = FC_BIAS
    return kind + suffix, role


def main(src, out):
    sd = torch.load(src, map_location="cpu")
    layers = []
    for name, t in sd.items():
        a = t.float().numpy()
        gid = next(g for p, g, *_ in GROUPS if name.startswith(p))
        title, role = describe(name)
        layers.append({"name": name, "group": gid, "title": title, "role": role, "shape": list(a.shape),
                       "mean": float(a.mean()), "std": float(a.std()) if a.size > 1 else 0.0,
                       "absmax": float(np.abs(a).max()),
                       "lim": float(np.percentile(np.abs(a), 99)) or 1e-8,
                       "data": base64.b64encode(a.astype("<f4").ravel().tobytes()).decode()})
    order = [g for _, g, *_ in GROUPS]
    layers.sort(key=lambda l: order.index(l["group"]))  # stable: keeps layer order inside each group
    groups = [{"id": g, "title": t, "intro": i,
               "count": int(sum(np.prod(l["shape"]) for l in layers if l["group"] == g))} for _, g, t, i in GROUPS]
    total = int(sum(np.prod(l["shape"]) for l in layers))
    html = (TEMPLATE.replace("__DATA__", json.dumps(layers)).replace("__GROUPS__", json.dumps(groups, ensure_ascii=False))
            .replace("__TOTAL__", f"{total:,}").replace("__NT__", str(len(layers))))
    open(out, "w", encoding="utf-8").write(html)
    print(out, f"{len(layers)} tensors, {total:,} values")


TEMPLATE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weight Mosaic</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--fg:#1b1d1f;--mut:#62676d;--line:#e2e3e5;--acc:#2f5fd0;--zero:#f4f4f2;--soft:#eef1f7}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121315;--card:#1b1d20;--fg:#e7e8ea;--mut:#9aa0a7;--line:#2b2e33;--acc:#86a8ff;--zero:#202226;--soft:#1f2430}}
:root[data-theme=dark]{--bg:#121315;--card:#1b1d20;--fg:#e7e8ea;--mut:#9aa0a7;--line:#2b2e33;--acc:#86a8ff;--zero:#202226;--soft:#1f2430}
*{box-sizing:border-box}
html{scroll-padding-top:120px}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif}
header{position:sticky;top:0;z-index:5;background:color-mix(in srgb,var(--bg) 94%,transparent);backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:10px 20px}
.top{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center}
h1{font-size:17px;margin:0;white-space:nowrap}
nav{display:flex;flex-wrap:wrap;gap:6px}
nav a{font-size:12.5px;color:var(--fg);text-decoration:none;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:2px 10px}
nav a:hover{border-color:var(--acc);color:var(--acc)}
.bar{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin-top:8px}
.bar label{font-size:12.5px;color:var(--mut);display:flex;gap:6px;align-items:center}
select{font:inherit;font-size:12.5px;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:2px 6px}
#pin{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 10px;min-height:28px;flex:1 1 380px;overflow-wrap:anywhere}
#pin.empty{color:var(--mut);font-family:inherit}
.legend{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--mut)}
.legend i{display:block;width:110px;height:10px;border-radius:2px;background:linear-gradient(90deg,#2b5fd9,var(--zero),#d9352b);border:1px solid var(--line)}
main{padding:18px 20px 70px;max-width:1400px}
.intro{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.box h3{font-size:14px;margin:0 0 6px}
.box p,.box li{font-size:13px;margin:0}
.box ul{margin:0;padding-left:18px}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:12.5px;margin-top:4px}
.flow span{background:var(--soft);border-radius:6px;padding:2px 8px}
.flow b{color:var(--mut);font-weight:400}
.tile{display:inline-grid;grid-template-columns:repeat(3,auto);gap:3px;margin:6px 0 2px;font-size:11px}
.tile div{border:1px solid var(--line);background:var(--soft);padding:2px 6px;border-radius:3px;text-align:center}
section{margin-top:30px}
section > h2{font-size:16px;margin:0}
.gi{color:var(--mut);font-size:13px;margin:2px 0 12px}
.grid{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;max-width:100%}
.card.wide{flex:1 1 100%}
.card h3{font-size:13.5px;margin:0}
.card code{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:var(--mut);font-weight:400;margin-left:6px}
.role{font-size:12.5px;margin:2px 0 4px;max-width:760px}
.stat{font-size:11.5px;color:var(--mut);font-variant-numeric:tabular-nums;margin-bottom:6px}
.wrap{overflow:auto;max-width:100%}
canvas{display:block;image-rendering:pixelated;cursor:crosshair;background:var(--zero)}
#tip{position:fixed;pointer-events:none;z-index:9;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:5px 9px;font:12px/1.5 ui-monospace,Consolas,monospace;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;white-space:nowrap}
#tip b{font-size:13.5px}
#tip .m{color:var(--mut);font-family:system-ui,"Malgun Gothic",sans-serif}
@media (max-width:640px){header{position:static}main{padding:14px 16px 60px}}
</style></head><body>
<header>
  <div class="top">
    <h1>가중치 모자이크 · rgb_policy_final.pt</h1>
    <nav id="nav"></nav>
  </div>
  <div class="bar">
    <label>확대 <select id="zoom"><option value="1">1×</option><option value="2" selected>2×</option><option value="3">3×</option><option value="4">4×</option><option value="6">6×</option></select></label>
    <label>색 범위 <select id="scale"><option value="layer" selected>층마다 상위 1% 기준</option><option value="max">층마다 최댓값 기준</option></select></label>
    <span class="legend">− 음수<i></i>양수 +</span>
    <div id="pin" class="empty">픽셀을 클릭하면 정확한 값이 여기에 고정됩니다</div>
  </div>
</header>
<main>
  <div class="intro">
    <div class="box">
      <h3>이 페이지는</h3>
      <p>최종 정책의 가중치 __NT__개 텐서, 값 <b>__TOTAL__</b>개를 <b>픽셀 하나 = 값 하나</b>로 그린 것입니다. 무작위 초기값에서 시작해 학습된 값이라 노이즈처럼 보이지만, 그 안에 “셔틀이 비켰으면 내려놓는다” 같은 판단이 들어 있습니다.</p>
      <div class="flow"><span>카메라 3대</span><b>→</b><span>① ② ③ 인코더</span><b>→</b><span>특징 768</span><b>→</b><span>④ MLP</span><b>→</b><span>4스텝 × 6</span><b>→</b><span>⑤ × a_std + a_mean</span><b>→</b><span>관절·그리퍼 명령</span></div>
    </div>
    <div class="box">
      <h3>읽는 법</h3>
      <ul>
        <li><b style="color:#d9352b">빨강</b> = 양수, <b style="color:#2b5fd9">파랑</b> = 음수, 흰색에 가까울수록 0. 진할수록 그 연결이 강합니다.</li>
        <li><b>마우스를 올리면</b> 값과 위치가, <b>클릭하면</b> 위쪽 칸에 고정됩니다.</li>
        <li>완전연결층(FC): <b>한 줄 = 출력 뉴런 하나</b>, 한 칸 = 그 뉴런이 입력 하나를 얼마나 쓰는지.</li>
      </ul>
    </div>
    <div class="box">
      <h3>합성곱 층 배치</h3>
      <p>한 줄 띠 = 출력 필터 하나. 그 안에 입력 채널마다 작은 커널(5×5 또는 3×3)이 옆으로 이어집니다.</p>
      <div class="tile"><div>필터0·입력0</div><div>필터0·입력1</div><div>…</div><div>필터1·입력0</div><div>필터1·입력1</div><div>…</div></div>
      <p style="color:var(--mut);font-size:12px">커널 사이 빈 줄은 구분선입니다. 가로로 긴 층은 스크롤됩니다.</p>
    </div>
  </div>
  <div id="main"></div>
</main>
<div id="tip"></div>
<script>
const LAYERS = __DATA__;
const GROUPS = __GROUPS__;
const TIMES = ["t", "t−0.2s", "t−0.6s"], RGB = ["R", "G", "B"];
const CAM = ["왼쪽", "오른쪽", "손목"];
const ACT = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "그리퍼 간격"];
for (const L of LAYERS) {
  const bin = atob(L.data), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  L.v = new Float32Array(u8.buffer); delete L.data;
  const s = L.shape;
  if (s.length === 4) { L.H = s[0] * s[2] + (s[0] - 1); L.W = s[1] * s[3] + (s[1] - 1); }
  else if (s.length === 2) { L.H = s[0]; L.W = s[1]; }
  else { L.H = 1; L.W = s[0]; }
}
function idxAt(L, x, y) {
  const s = L.shape;
  if (s.length === 4) {
    const bh = s[2] + 1, bw = s[3] + 1, o = Math.floor(y / bh), ky = y % bh, i = Math.floor(x / bw), kx = x % bw;
    if (ky === s[2] || kx === s[3] || o >= s[0] || i >= s[1]) return [-1];
    return [((o * s[1] + i) * s[2] + ky) * s[3] + kx, [o, i, ky, kx]];
  }
  if (s.length === 2) return [y * s[1] + x, [y, x]];
  return [x, [x]];
}
// plain-language meaning of a position
function meaning(L, ix) {
  const n = L.name, s = L.shape;
  if (n.endsWith("net.0.weight")) return `필터 ${ix[0]} · 입력 ${TIMES[Math.floor(ix[1] / 3)]} 프레임의 ${RGB[ix[1] % 3]} 채널 · 커널 (${ix[2]}, ${ix[3]})`;
  if (s.length === 4) return `필터 ${ix[0]} · 입력 채널 ${ix[1]} · 커널 (${ix[2]}, ${ix[3]})`;
  if (n === "head.0.weight") {
    const c = Math.floor(ix[1] / 256), r = ix[1] % 256;
    const f = r < 96 ? `keypoint x #${r}` : r < 192 ? `keypoint y #${r - 96}` : `평균 특징 #${r - 192}`;
    return `뉴런 ${ix[0]} ← ${CAM[c]} 카메라 ${f}`;
  }
  if (n === "head.5.weight") return `${Math.floor(ix[0] / 6) + 1}스텝째 ${ACT[ix[0] % 6]} ← 은닉 뉴런 ${ix[1]}`;
  if (n === "head.5.bias") return `${Math.floor(ix[0] / 6) + 1}스텝째 ${ACT[ix[0] % 6]}`;
  if (n.startsWith("a_")) return ACT[ix[0]] + (ix[0] === 5 ? " (mm)" : " (rad)");
  if (s.length === 2) return `출력 ${ix[0]} ← 입력 ${ix[1]}`;
  return `채널/뉴런 ${ix[0]}`;
}
function zeroRGB() {
  const c = getComputedStyle(document.documentElement).getPropertyValue("--zero").trim();
  const m = c.match(/^#(..)(..)(..)$/); return m ? m.slice(1).map(h => parseInt(h, 16)) : [244, 244, 242];
}
const POS = [217, 53, 43], NEG = [43, 95, 217];
function draw(L, cv) {
  const lim = document.getElementById("scale").value === "max" ? L.absmax : L.lim;
  const Z = zeroRGB(), img = new ImageData(L.W, L.H), d = img.data;
  for (let y = 0; y < L.H; y++) for (let x = 0; x < L.W; x++) {
    const p = (y * L.W + x) * 4, [k] = idxAt(L, x, y);
    if (k < 0) { d[p + 3] = 0; continue; }
    const t = Math.max(-1, Math.min(1, L.v[k] / lim)), C = t >= 0 ? POS : NEG, a = Math.abs(t);
    d[p] = Z[0] + (C[0] - Z[0]) * a; d[p + 1] = Z[1] + (C[1] - Z[1]) * a; d[p + 2] = Z[2] + (C[2] - Z[2]) * a; d[p + 3] = 255;
  }
  cv.width = L.W; cv.height = L.H; cv.getContext("2d").putImageData(img, 0, 0);
}
const fmt = v => (v >= 0 ? "+" : "") + v.toFixed(6);
const idxStr = ix => "[" + ix.join(", ") + "]";
const main = document.getElementById("main"), tip = document.getElementById("tip"), pin = document.getElementById("pin");
const nav = document.getElementById("nav"), canvases = [], grids = {};
for (const G of GROUPS) {
  const sec = document.createElement("section"); sec.id = G.id;
  sec.innerHTML = `<h2>${G.title}</h2><p class="gi">${G.intro} · 값 ${G.count.toLocaleString()}개</p>`;
  const g = document.createElement("div"); g.className = "grid"; sec.append(g); main.append(sec); grids[G.id] = g;
  const a = document.createElement("a"); a.href = "#" + G.id; a.textContent = G.title; nav.append(a);
}
for (const L of LAYERS) {
  const c = document.createElement("div"); c.className = "card" + (L.W > 400 ? " wide" : "");
  c.innerHTML = `<h3>${L.title}<code>${L.name}</code></h3><div class="role">${L.role}</div>` +
    `<div class="stat">shape (${L.shape.join(" × ")}) · 값 ${L.v.length.toLocaleString()}개 · 평균 ${L.mean.toFixed(4)} · 표준편차 ${L.std.toFixed(4)} · 절댓값 최대 ${L.absmax.toFixed(4)}</div>`;
  const w = document.createElement("div"); w.className = "wrap"; const cv = document.createElement("canvas");
  w.append(cv); c.append(w); grids[L.group].append(c); canvases.push([L, cv]);
  const hit = e => {
    const r = cv.getBoundingClientRect();
    const x = Math.floor((e.clientX - r.left) / r.width * L.W), y = Math.floor((e.clientY - r.top) / r.height * L.H);
    return idxAt(L, Math.min(x, L.W - 1), Math.min(y, L.H - 1));
  };
  cv.addEventListener("mousemove", e => {
    const [k, ix] = hit(e);
    if (k < 0) { tip.style.display = "none"; return; }
    tip.innerHTML = `<b>${fmt(L.v[k])}</b>  ${L.name}${idxStr(ix)}<br><span class="m">${meaning(L, ix)}</span>`;
    tip.style.display = "block";
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 8) + "px";
  });
  cv.addEventListener("mouseleave", () => tip.style.display = "none");
  cv.addEventListener("click", e => {
    const [k, ix] = hit(e); if (k < 0) return;
    pin.classList.remove("empty");
    pin.textContent = `${L.name}${idxStr(ix)} = ${L.v[k].toPrecision(8)}   · ${meaning(L, ix)}`;
  });
}
function redraw() {
  const z = +document.getElementById("zoom").value;
  for (const [L, cv] of canvases) {
    draw(L, cv);
    const sx = L.shape.length === 1 ? (L.W <= 64 ? Math.max(z, 16) : Math.max(z, 3)) : z;
    cv.style.width = L.W * sx + "px"; cv.style.height = (L.shape.length === 1 ? 16 : L.H * z) + "px";
  }
}
document.getElementById("zoom").onchange = redraw;
document.getElementById("scale").onchange = redraw;
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
redraw();
</script></body></html>
"""

if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ("../weights/rgb_policy_final.pt", "../docs/weights_mosaic.html")))
