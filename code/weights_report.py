"""Render a self-contained HTML report of the policy weights."""
import base64
import io
import sys

import numpy as np
import torch
from PIL import Image

CAMS = ["rgb_scene_left", "rgb_scene_right", "wrist_rgb"]
TIMES = ["t", "t-0.2s", "t-0.6s"]


def png_b64(arr, scale):
    im = Image.fromarray(arr).resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def filter_grid(w):
    """w: (32, 9, 5, 5) -> one RGB tile per (filter, time)."""
    n = w.shape[0]
    tile, pad = 5, 1
    grid = np.full((len(TIMES) * (tile + pad) + pad, n * (tile + pad) + pad, 3), 245, np.uint8)
    for f in range(n):
        for t in range(len(TIMES)):
            rgb = w[f, 3 * t:3 * t + 3].transpose(1, 2, 0)
            m = np.abs(w[f]).max() + 1e-8
            rgb = ((rgb / m) * 0.5 + 0.5) * 255
            y, x = pad + t * (tile + pad), pad + f * (tile + pad)
            grid[y:y + tile, x:x + tile] = rgb.clip(0, 255).astype(np.uint8)
    return grid


def hist_svg(v, w=220, h=46, bins=40):
    c, edges = np.histogram(v, bins=bins)
    c = c / max(c.max(), 1)
    bw = w / bins
    bars = "".join(f'<rect x="{i*bw:.1f}" y="{h-c[i]*h:.1f}" width="{bw-0.6:.1f}" height="{c[i]*h:.1f}"/>'
                   for i in range(bins))
    zero = (0 - edges[0]) / (edges[-1] - edges[0]) * w if edges[0] < 0 < edges[-1] else None
    zl = f'<line x1="{zero:.1f}" y1="0" x2="{zero:.1f}" y2="{h}" class="z"/>' if zero is not None else ""
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">{bars}{zl}</svg>'


def main(path, out, title, results):
    sd = torch.load(path, map_location="cpu")
    rows, blobs, total = [], [], 0
    for i, (k, t) in enumerate(sd.items()):
        arr = t.float().numpy()
        a = arr.ravel()
        total += a.size if not k.startswith("a_") else 0
        cols = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else a.size
        heat = ""
        if arr.ndim > 1 and a.size > 64:
            m2 = arr.reshape(arr.shape[0], -1)
            lim = np.abs(m2).max() + 1e-8
            x = m2 / lim
            rgb = np.stack([np.where(x > 0, 255, 255 * (1 + x)), 255 * (1 - np.abs(x)), np.where(x < 0, 255, 255 * (1 - x))], -1)
            rgb = rgb.clip(0, 255).astype(np.uint8)
            sc = max(1, min(6, 600 // max(m2.shape[1], 1)))
            if m2.shape[1] > 900:
                rgb = np.array(Image.fromarray(rgb).resize((900, rgb.shape[0]), Image.BOX))
            heat = (f"<div class='mut'>히트맵: 행 = 출력 {m2.shape[0]}, 열 = 입력 {m2.shape[1]} (빨강 +, 파랑 −, |max| {lim:.3f})</div>"
                    f"<img class='heat' src='data:image/png;base64,{png_b64(rgb, sc)}'/>")
        blobs.append(f"<script type='application/octet-stream' id='w{i}'>{base64.b64encode(a.astype('<f4').tobytes()).decode()}</script>")
        rows.append(f"<tr><td class='mono'>{k}</td><td class='mono'>{tuple(t.shape)}</td><td>{a.size:,}</td>"
                    f"<td>{a.mean():+.4f}</td><td>{a.std():.4f}</td><td>{np.abs(a).max():.3f}</td>"
                    f"<td>{hist_svg(a) if a.size > 8 else ''}</td></tr>"
                    f"<tr class='vals'><td colspan='7'><details data-id='w{i}' data-cols='{cols}' data-shape='{list(arr.shape)}'>"
                    f"<summary>{k} 값 보기 ({a.size:,}개)</summary>{heat}<pre class='mono'></pre></details></td></tr>")
    filt = ""
    for i, cam in enumerate(CAMS):
        w = sd[f"enc.{i}.net.0.weight"].numpy()
        filt += (f"<figure><figcaption>{cam} — conv1 32 filters × 3 frames ({', '.join(TIMES)})</figcaption>"
                 f"<img src='data:image/png;base64,{png_b64(filter_grid(w), 7)}'/></figure>")
    mean, std = sd["a_mean"].numpy(), sd["a_std"].numpy()
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gap"]
    norm = "".join(f"<tr><td>{n}</td><td>{m:+.3f}</td><td>{s:.3f}</td><td>{'mm' if n == 'gap' else 'rad'}</td></tr>"
                   for n, m, s in zip(names, mean, std))
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{title}</title>
<style>
:root{{color-scheme:light dark;--fg:#1d1f21;--mut:#6b7075;--bg:#fff;--line:#e3e5e8;--bar:#3b6fd8}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e6e7e9;--mut:#9aa0a6;--bg:#16181b;--line:#2c3036;--bar:#7aa2f7}}}}
body{{font:14px/1.5 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif;color:var(--fg);background:var(--bg);margin:0;padding:28px;max-width:1100px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 8px}} .mut{{color:var(--mut)}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:middle}}
th{{font-weight:600;color:var(--mut);font-size:12px}} .mono{{font-family:ui-monospace,Consolas,monospace;font-size:12px}}
svg rect{{fill:var(--bar)}} svg .z{{stroke:var(--mut);stroke-width:1;stroke-dasharray:2 2}}
figure{{margin:0 0 14px}} figcaption{{font-size:12px;color:var(--mut);margin-bottom:4px}}
img{{image-rendering:pixelated;max-width:100%;border:1px solid var(--line)}}
pre{{max-height:340px;overflow:auto;white-space:pre;background:color-mix(in srgb,var(--fg) 5%,transparent);padding:8px;font-size:11px}}
tr.vals td{{border-bottom:1px solid var(--line);padding-top:0}} summary{{cursor:pointer;color:var(--bar);font-size:12px}} .heat{{display:block;margin:6px 0}}
.kpi{{display:flex;gap:28px;margin:14px 0}} .kpi b{{display:block;font-size:22px}}
</style></head><body>
<h1>{title}</h1>
<div class="mut">SO-101 + R4 그리퍼 · 장애물(벽 + 움직이는 셔틀) 회피 후 내려놓기 · 입력: RGB 카메라 3대만</div>
<div class="kpi"><div><b>{total:,}</b><span class="mut">학습 파라미터</span></div>
<div><b>3 × 3 × 56 × 96 × 3</b><span class="mut">입력 (카메라 × 프레임 × H × W × RGB)</span></div>
<div><b>4 × 6</b><span class="mut">출력 (4스텝 청크 × 5관절+그리퍼)</span></div></div>
{results}
<h2>첫 번째 합성곱 필터 (카메라별)</h2>
<p class="mut">각 열이 필터 하나, 각 행이 시점입니다. 회색은 0이고, 시점마다 색이 다른 필터는 움직임(셔틀 이동)을 감지합니다.</p>
{filt}
<h2>출력 정규화</h2>
<table><tr><th>출력</th><th>평균</th><th>표준편차</th><th>단위</th></tr>{norm}</table>
<h2>레이어별 가중치 (값 포함)</h2>
<p class='mut'>각 텐서 아래 ‘값 보기’를 펼치면 히트맵과 전체 가중치 값(float32, 소수 5자리)이 나옵니다. 행 하나는 출력 채널 또는 뉴런 하나입니다.</p>
<table><tr><th>텐서</th><th>shape</th><th>개수</th><th>평균</th><th>표준편차</th><th>|max|</th><th>분포</th></tr>
{''.join(rows)}</table>
{''.join(blobs)}
<script>
document.querySelectorAll("details[data-id]").forEach(d => d.addEventListener("toggle", () => {{
  const pre = d.querySelector("pre");
  if (!d.open || pre.dataset.done) return;
  const bin = atob(document.getElementById(d.dataset.id).textContent.trim());
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  const v = new Float32Array(buf.buffer);
  const cols = +d.dataset.cols, out = [];
  out.push("shape " + d.dataset.shape + "  (행마다 첫 번째 축 하나, 나머지 축은 펼침)");
  for (let r = 0; r * cols < v.length; r++) {{
    const row = Array.from(v.subarray(r * cols, (r + 1) * cols), x => (x >= 0 ? " " : "") + x.toFixed(5));
    out.push("[" + r + "] " + row.join(" "));
  }}
  pre.textContent = out.join(String.fromCharCode(10));
  pre.dataset.done = 1;
}}));
</script>
</body></html>"""
    open(out, "w", encoding="utf-8").write(html)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
