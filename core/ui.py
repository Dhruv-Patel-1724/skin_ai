"""CSS + HTML helpers (animations)."""
import base64
import html as _h

import cv2
import streamlit as st

CSS = """
<style>
.sa-box{position:relative;max-width:460px;margin:8px auto;border-radius:16px;overflow:hidden;
  box-shadow:0 0 0 1px rgba(0,255,174,.35),0 10px 40px rgba(0,255,174,.18)}
.sa-box img{width:100%;display:block;filter:brightness(.7) saturate(.8)}
.sa-grid{position:absolute;inset:0;
  background-image:linear-gradient(rgba(0,255,174,.12) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,255,174,.12) 1px,transparent 1px);
  background-size:28px 28px;animation:sa-gridmove 4s linear infinite}
@keyframes sa-gridmove{to{background-position:0 28px,28px 0}}
.sa-line{position:absolute;left:0;width:100%;height:3px;background:#00ffae;
  box-shadow:0 0 14px 4px rgba(0,255,174,.9);animation:sa-sweep 2s ease-in-out infinite alternate}
.sa-beam{position:absolute;left:0;width:100%;height:100px;transform:translateY(-50%);
  background:linear-gradient(to bottom,transparent,rgba(0,255,174,.28),transparent);
  animation:sa-sweep 2s ease-in-out infinite alternate}
@keyframes sa-sweep{from{top:0}to{top:100%}}
.sa-dot{position:absolute;width:7px;height:7px;margin:-3px;border-radius:50%;background:#00ffae;
  box-shadow:0 0 8px #00ffae;animation:sa-pulse 1.2s ease-in-out infinite}
@keyframes sa-pulse{0%,100%{transform:scale(.5);opacity:.3}50%{transform:scale(1.4);opacity:1}}
.sa-c{position:absolute;width:26px;height:26px;border:3px solid #00ffae}
.sa-tl{top:10px;left:10px;border-right:0;border-bottom:0}
.sa-tr{top:10px;right:10px;border-left:0;border-bottom:0}
.sa-bl{bottom:10px;left:10px;border-right:0;border-top:0}
.sa-br{bottom:10px;right:10px;border-left:0;border-top:0}
.sa-status{text-align:center;font-weight:600;color:#00ffae;animation:sa-blink 1.4s ease-in-out infinite}
@keyframes sa-blink{50%{opacity:.55}}
.sa-rise{animation:sa-rise .7s ease both}
@keyframes sa-rise{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
.sa-bar{margin:12px 0}
.sa-lab{display:flex;justify-content:space-between;font-size:.95rem;margin-bottom:4px}
.sa-track{height:12px;border-radius:8px;background:rgba(128,128,128,.25);overflow:hidden}
.sa-fill{height:100%;width:0;border-radius:8px;
  animation:sa-grow 1.3s cubic-bezier(.2,.8,.2,1) forwards}
@keyframes sa-grow{to{width:var(--w)}}
.sa-badge{display:inline-block;padding:4px 14px;border-radius:999px;font-weight:700;color:#04110c}
.sa-big{font-size:2rem;font-weight:800;line-height:1.2}
.sa-glass{padding:14px 18px;border-radius:14px;border:1px solid rgba(128,128,128,.25);
  background:rgba(128,128,128,.08);margin-bottom:12px}

.sa-pgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:16px;margin:8px 0 4px}
@media (max-width:640px){
  .sa-pgrid{display:flex;overflow-x:auto;scroll-snap-type:x mandatory;gap:12px;padding-bottom:10px}
  .sa-pcard{flex:0 0 78%;scroll-snap-align:start}}
.sa-pcard{display:flex;flex-direction:column;border-radius:16px;overflow:hidden;
  background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.28);
  transition:transform .25s,box-shadow .25s;animation:sa-rise .7s ease both}
.sa-pcard:hover{transform:translateY(-5px);box-shadow:0 12px 30px rgba(0,0,0,.35)}
.sa-pimg{position:relative;aspect-ratio:1/1;background:#0b1220}
.sa-pimg img{width:100%;height:100%;object-fit:cover;display:block}
.sa-pbadge{position:absolute;top:10px;left:10px;background:#00ffae;color:#04110c;font-weight:800;
  font-size:.72rem;padding:4px 10px;border-radius:999px}
.sa-pdisc{position:absolute;top:10px;right:10px;background:#e5524a;color:#fff;font-weight:800;
  font-size:.72rem;padding:4px 9px;border-radius:999px}
.sa-psample{position:absolute;bottom:8px;left:10px;background:rgba(0,0,0,.6);color:#ffd166;
  font-size:.65rem;padding:2px 8px;border-radius:6px}
.sa-pbody{display:flex;flex-direction:column;gap:6px;padding:14px;flex:1}
.sa-pbrand{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;opacity:.65}
.sa-ptitle{font-weight:700;font-size:1.02rem;line-height:1.25}
.sa-prate{display:flex;align-items:center;gap:6px;font-size:.85rem}
.sa-stars{display:inline-block;font-size:1rem;letter-spacing:1px;
  background:linear-gradient(90deg,#f5b301 var(--r),rgba(128,128,128,.5) var(--r));
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.sa-pbought{font-size:.8rem;color:#00ffae}
.sa-pprice{display:flex;align-items:baseline;gap:8px}
.sa-pprice b{font-size:1.45rem}.sa-pprice s{opacity:.55;font-size:.9rem}
.sa-poff{color:#4ade80;font-weight:700;font-size:.85rem}
.sa-pdesc,.sa-phow{font-size:.84rem;opacity:.88;display:-webkit-box;-webkit-line-clamp:3;
  -webkit-box-orient:vertical;overflow:hidden}
.sa-phow{opacity:.7;font-size:.78rem}
.sa-chip{display:inline-block;font-size:.74rem;padding:3px 9px;border-radius:999px;
  background:rgba(0,255,174,.14);color:#00ffae;margin:2px 4px 2px 0}
.sa-chip.i{background:rgba(128,128,128,.22);color:inherit}
.sa-buy{display:block;text-align:center;margin-top:auto;padding:11px;border-radius:12px;
  background:linear-gradient(90deg,#00ffae,#00c8ff);color:#04110c !important;font-weight:800;
  text-decoration:none !important}
.sa-buy:hover{filter:brightness(1.08)}
</style>
"""

DOTS = [(50, 22), (35, 30), (65, 30), (28, 45), (72, 45), (40, 52), (60, 52),
        (50, 60), (33, 68), (67, 68), (42, 80), (58, 80), (50, 90)]


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def _b64(bgr, max_w=640):
    if bgr.shape[1] > max_w:
        bgr = cv2.resize(bgr, (max_w, int(bgr.shape[0] * max_w / bgr.shape[1])))
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def scan_html(bgr) -> str:
    dots = "".join(
        f'<i class="sa-dot" style="left:{x}%;top:{y}%;animation-delay:{i * 0.15:.2f}s"></i>'
        for i, (x, y) in enumerate(DOTS))
    return (f'<div class="sa-box"><img src="data:image/jpeg;base64,{_b64(bgr)}"/>'
            f'<div class="sa-grid"></div>{dots}<div class="sa-beam"></div><div class="sa-line"></div>'
            '<span class="sa-c sa-tl"></span><span class="sa-c sa-tr"></span>'
            '<span class="sa-c sa-bl"></span><span class="sa-c sa-br"></span></div>')


def status_html(msg: str) -> str:
    return f'<div class="sa-status">{msg}</div>'


def bar_html(label, pct, color, delay=0.0) -> str:
    return (f'<div class="sa-bar"><div class="sa-lab"><span>{label}</span><b>{pct:.0f}%</b></div>'
            f'<div class="sa-track"><div class="sa-fill" '
            f'style="--w:{pct:.1f}%;background:{color};animation-delay:{delay}s"></div></div></div>')


LEVEL_COLOR = {"Clear": "#81b29a", "Mild": "#f4d35e", "Moderate": "#f4a259", "Severe": "#e5524a"}


def zones_html(zones) -> str:
    if not zones:
        return ""
    rows = "".join(
        f'<tr><td>{z["name"]}</td><td>{z["oily"]:.0f}%</td><td>{z["dry"]:.0f}%</td><td>{z["normal"]:.0f}%</td>'
        f'<td><b>{max(("oily", "dry", "normal"), key=lambda k: z[k]).title()}</b></td></tr>' for z in zones)
    return ('<div class="sa-glass"><table style="width:100%;font-size:.9rem;text-align:left">'
            '<tr><th>Zone</th><th>Oily</th><th>Dry</th><th>Normal</th><th>Result</th></tr>'
            f'{rows}</table></div>')


def _num(v, default=0.0):
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return default


def product_grid_html(recs, src_fn) -> str:
    """E-commerce style product cards (one HTML block, responsive; swipeable on phones)."""
    esc = lambda v: _h.escape(" ".join(str(v).split()), quote=True)     # one line, HTML-safe
    cards = []
    for n, (p, why) in enumerate(recs):
        src = src_fn(p)
        price, mrp, rate = _num(p["price_inr"]), _num(p["mrp_inr"]), _num(p["rating"])
        disc = round((mrp - price) / mrp * 100) if mrp > price > 0 else 0
        h = [f'<div class="sa-pcard" style="animation-delay:{n * 0.12:.2f}s">', '<div class="sa-pimg">']
        if src:
            h.append(f'<img src="{esc(src)}" alt="{esc(p["name"])}"/>')
        h.append(f'<span class="sa-pbadge">{"⭐ Best match" if n == 0 else "Top pick"}</span>')
        if disc:
            h.append(f'<span class="sa-pdisc">-{disc}%</span>')
        if str(p["is_sample"]).strip() == "1":
            h.append('<span class="sa-psample">sample data</span>')
        h.append('</div><div class="sa-pbody">')
        if str(p["brand"]).strip():
            h.append(f'<div class="sa-pbrand">{esc(p["brand"])}</div>')
        h.append(f'<div class="sa-ptitle">{esc(p["name"])}</div>')
        if rate > 0:
            cnt = _num(p["review_count"])
            h.append(f'<div class="sa-prate"><span class="sa-stars" style="--r:{min(rate / 5 * 100, 100):.0f}%">★★★★★</span>'
                     f'<b>{rate:.1f}</b>' + (f'<span style="opacity:.7">({int(cnt):,})</span>' if cnt else "") + '</div>')
        if str(p["bought_text"]).strip():
            h.append(f'<div class="sa-pbought">🛒 {esc(p["bought_text"])}</div>')
        if price > 0:
            h.append(f'<div class="sa-pprice"><b>₹{int(price):,}</b>'
                     + (f'<s>₹{int(mrp):,}</s><span class="sa-poff">{disc}% off</span>' if disc else "") + '</div>')
        if str(p["description"]).strip():
            h.append(f'<div class="sa-pdesc">{esc(p["description"])}</div>')
        if why:
            h.append("<div>" + "".join(f'<span class="sa-chip">✔ {esc(w)}</span>' for w in why) + "</div>")
        ings = [i.strip() for i in str(p["ingredients"]).split(",") if i.strip()][:4]
        if ings:
            h.append("<div>" + "".join(f'<span class="sa-chip i">{esc(i)}</span>' for i in ings) + "</div>")
        if str(p["how_to_use"]).strip():
            h.append(f'<div class="sa-phow"><b>How to use:</b> {esc(p["how_to_use"])}</div>')
        if str(p["top_review"]).strip():
            h.append(f'<div class="sa-phow">“{esc(p["top_review"])}”</div>')
        url = str(p["buy_url"]).strip()
        if url.lower().startswith(("http://", "https://")):
            h.append(f'<a class="sa-buy" href="{esc(url)}" target="_blank" rel="noopener noreferrer">🛍️ Buy now</a>')
        h.append("</div></div>")
        cards.append("".join(h))
    return '<div class="sa-pgrid">' + "".join(cards) + "</div>"
