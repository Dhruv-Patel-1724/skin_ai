"""Skin AI - end-to-end Streamlit app (camera / upload, animations, CSV storage, admin)."""
import hmac
import os
import re
import time

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import products, storage, ui
from core.analyzer import TIPS, Analyzer, load_image

CONSENT_TEXT = ("I am 18 or older. I agree that my photo is analysed by AI and that my details "
                "(name, age, contact, results) are stored to give me my report. "
                "I can ask for my data to be deleted at any time.")
CONTACT = "your-email@example.com"          # <- put your support / data-deletion contact here
SAVE_IMAGES = os.getenv("SAVE_IMAGES", "0") == "1"
MIN_SCAN_SECONDS = 4

st.set_page_config(page_title="Skin AI", page_icon="🧴", layout="centered")


# Hide Streamlit branding and footer
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.stAppDeployButton {
    display: none;
}

[data-testid="stToolbar"] {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

ui.inject_css()

if not (hasattr(products, "save_photo") and hasattr(products, "image_src") and hasattr(ui, "product_grid_html")):
    st.error("Some project files are old. Replace core\\products.py and core\\ui.py with the new ones, "
             "then stop the app (Ctrl+C) and start it again.")
    st.stop()


@st.cache_resource(show_spinner="⏳ Loading AI models… (first run downloads them, please wait)")
def get_analyzer():
    return Analyzer()


def show_masks(recs, r):
    st.subheader("4️⃣ Face masks for you")
    st.caption("Picked from your skin type and your acne / pimple result.")
    if r.level == "Severe":
        st.warning("Many spots were found. Avoid harsh scrubs and strong acids, and consider seeing a "
                   "dermatologist. Only gentle masks are listed.")
    if not recs:
        st.info("No matching face mask in the catalogue yet.")
        return
    st.markdown(ui.product_grid_html(recs, products.image_src), unsafe_allow_html=True)
    st.caption("Patch-test any new product on a small area first. These are cosmetic suggestions, not medical advice.")


def show_result(r):
    st.markdown('<div class="sa-rise"><h3>✅ Scan complete</h3></div>', unsafe_allow_html=True)
    for w in r.warnings:
        st.warning(w)

    # ---------------- 1) skin type
    st.subheader("1️⃣ Skin type")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Pie(
            labels=["Oily", "Dry", "Normal"],
            values=[r.skin["oily"], r.skin["dry"], r.skin["normal"]],
            hole=0.62, sort=False, textinfo="label+percent",
            marker=dict(colors=["#f4b942", "#e07a5f", "#81b29a"])))
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=280, showlegend=False,
                          paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8eef7"))
        st.plotly_chart(fig)
    with c2:
        sub = ("Oily T-zone with drier cheeks" if r.skin_type == "combination"
               else f"AI confidence {r.confidence:.0f}%")
        html = (f'<div class="sa-rise sa-glass">Skin type<div class="sa-big">{r.skin_type.title()}</div>'
                f'<small>{sub}</small></div>'
                + ui.bar_html("Oily", r.skin["oily"], "#f4b942", 0.1)
                + ui.bar_html("Dry", r.skin["dry"], "#e07a5f", 0.3)
                + ui.bar_html("Normal", r.skin["normal"], "#81b29a", 0.5))
        st.markdown(html, unsafe_allow_html=True)
    if r.zones:
        st.caption("Zone-wise result (forehead, nose, cheeks, chin are checked separately)")
        st.markdown(ui.zones_html(r.zones), unsafe_allow_html=True)

    # ---------------- 2) acne vs pimples
    st.subheader("2️⃣ Acne & pimples")
    st.caption("**Acne** = blackheads / whiteheads (not red, not inflamed).  "
               "**Pimples** = red, inflamed spots (papules, pustules, nodules).")
    if r.total == 0:
        st.success("No visible acne or pimples detected.")
    else:
        col = ui.LEVEL_COLOR[r.level]
        m1, m2, m3 = st.columns(3)
        m1.metric("Acne spots", r.acne_count)
        m2.metric("Pimples", r.pimple_count)
        m3.metric("Overall", r.level)
        st.markdown(
            ui.bar_html("Acne  (share of all spots)", r.acne_share, "#4cc9f0", 0.1)
            + ui.bar_html("Pimples  (share of all spots)", r.pimple_share, "#e5524a", 0.3)
            + ui.bar_html("Acne index", r.acne_index, "#4cc9f0", 0.5)
            + ui.bar_html("Pimple index", r.pimple_index, col, 0.7), unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1:
            f1 = go.Figure(go.Pie(labels=["Acne", "Pimples"], values=[r.acne_count, r.pimple_count],
                                  hole=0.6, marker=dict(colors=["#4cc9f0", "#e5524a"]),
                                  textinfo="label+percent", sort=False))
            f1.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=260, showlegend=False,
                             title="Acne vs Pimples (%)", paper_bgcolor="rgba(0,0,0,0)",
                             font=dict(color="#e8eef7"))
            st.plotly_chart(f1)
        with g2:
            f2 = go.Figure(go.Bar(x=list(r.type_counts.keys()), y=list(r.type_counts.values()),
                                  marker_color="#e5524a"))
            f2.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=260, title="Spots by type",
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             font=dict(color="#e8eef7"))
            st.plotly_chart(f2)

    # ---------------- 3) the two images
    st.subheader("3️⃣ Where we found them")
    i1, i2 = st.columns(2)
    i1.image(r.img_acne, caption=f"Acne spots: {r.acne_count}")
    i2.image(r.img_pimple, caption=f"Pimples: {r.pimple_count}")
    if r.ignored:
        st.caption(f"ℹ️ {r.ignored} detection(s) were ignored because they were on the ear, "
                   "jewellery, hair, eyes or outside the face.")

    show_masks(st.session_state.get("recs", []), r)

    with st.expander("🔧 Technical details (model class names, every detected spot)"):
        st.write("Model classes:", ", ".join(r.class_names))
        if r.lesions:
            st.dataframe(pd.DataFrame([
                {"#": i, "type": l["type"], "group": l["group"], "decided by": l["source"],
                 "confidence": round(l["conf"], 2), "redness": l["red"]}
                for i, l in enumerate(r.lesions, 1)]))
        st.caption("redness = how much redder the spot is than nearby skin. "
                   "Spots with redness >= RED_PIMPLE_CONTRAST (core/analyzer.py) are counted as pimples.")

    st.markdown("**Cosmetic care tips**")
    for t in TIPS[r.skin_type]:
        st.write("• " + t)
    st.caption("⚠️ AI estimate for cosmetic guidance only – not a medical diagnosis. "
               "For severe acne or skin problems please consult a dermatologist.")

    rid = st.session_state.get("rid")
    if rid:
        with st.expander("Help us improve (optional)"):
            real = st.selectbox("What do you think your real skin type is?",
                                ["—", "oily", "dry", "normal", "combination"], key=f"fb_{rid}")
            if st.button("Send feedback", key=f"fbb_{rid}") and real != "—":
                storage.update_record(rid, {"user_skin_type": real})
                st.success("Thank you!")


def page_analyze():
    st.title("🧴 Skin AI")
    st.caption("Take a live photo or upload one – get oily / dry / acne analysis in seconds.")
    try:
        get_analyzer()      # load models as soon as the page opens (not on the first scan)
    except Exception as e:
        st.error(f"Could not load AI models: {e}")
        st.stop()

    a, b = st.columns(2)
    name = a.text_input("Full name *")
    age = b.number_input("Age (18+) *", min_value=18, max_value=100, value=25)
    phone = a.text_input("Mobile number")
    email = b.text_input("Email (optional)")
    gender = a.selectbox("Gender", ["Female", "Male", "Other", "Prefer not to say"])
    consent = st.checkbox(CONSENT_TEXT)

    mode = st.radio("Photo source", ["📷 Live photo", "📁 Upload photo"], horizontal=True)
    if mode == "📷 Live photo":
        photo = st.camera_input("Face the light, look straight at the camera")
        source = "camera"
    else:
        photo = st.file_uploader("Upload a clear front-facing photo", type=["jpg", "jpeg", "png"])
        source = "upload"

    if st.button("🔍 Analyze my skin", type="primary"):
        digits = re.sub(r"\D", "", phone)
        if not name.strip():
            st.error("Please enter your name.")
        elif phone and not 10 <= len(digits) <= 15:
            st.error("Please enter a valid mobile number.")
        elif not consent:
            st.error("Please tick the consent box.")
        elif photo is None:
            st.error("Please take or upload a photo.")
        else:
            st.session_state.pop("result", None)
            st.session_state.pop("rid", None)
            st.session_state.pop("recs", None)
            try:
                analyzer = get_analyzer()
            except Exception as e:
                st.error(f"Could not load AI models: {e}")
                st.stop()
            img = load_image(photo)
            slot, status, prog = st.empty(), st.empty(), st.progress(0)
            slot.markdown(ui.scan_html(img), unsafe_allow_html=True)

            def step(msg, p):
                status.markdown(ui.status_html(msg), unsafe_allow_html=True)
                prog.progress(p)

            t0 = time.time()
            try:
                res = analyzer.run(img, progress=step)
            except Exception as e:
                slot.empty(); status.empty(); prog.empty()
                st.error(f"Analysis failed: {e}")
                st.stop()
            left = MIN_SCAN_SECONDS - (time.time() - t0)
            if left > 0:
                time.sleep(left)
            prog.progress(100)
            slot.empty(); status.empty(); prog.empty()

            if res.error:
                st.error(res.error)
            else:
                recs = products.recommend(res, products.load_products())
                rid = storage.save_record({
                    "name": name, "age": age, "gender": gender, "phone": phone, "email": email,
                    "source": source, "skin_type": res.skin_type, "confidence": f"{res.confidence:.1f}",
                    "oily_pct": f"{res.skin['oily']:.1f}", "dry_pct": f"{res.skin['dry']:.1f}",
                    "normal_pct": f"{res.skin['normal']:.1f}", "acne_count": res.acne_count,
                    "acne_pct": f"{res.acne_index:.1f}", "pimple_count": res.pimple_count,
                    "pimple_pct": f"{res.pimple_index:.1f}", "total_lesions": res.total,
                    "acne_share_pct": f"{res.acne_share:.1f}",
                    "pimple_share_pct": f"{res.pimple_share:.1f}", "acne_level": res.level,
                    "recommended_ids": ";".join(str(p["id"]) for p, _ in recs),
                    "image_quality": res.quality})
                if SAVE_IMAGES:
                    storage.save_image(rid, img)
                st.session_state["result"], st.session_state["rid"] = res, rid
                st.session_state["recs"] = recs

    if st.session_state.get("result"):
        show_result(st.session_state["result"])
    st.caption(f"Data deletion / support: {CONTACT}")


def admin_clients():
    df = storage.load_records()
    st.metric("Total scans", len(df))
    st.dataframe(df)
    st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       "records.csv", "text/csv")
    if not df.empty:
        st.bar_chart(df["skin_type"].value_counts())
        st.subheader("Delete a record (data-deletion request)")
        rid = st.selectbox("Record id", df["id"].tolist())
        if st.button("Delete this record"):
            storage.delete_record(rid)
            st.success("Deleted. Reload the page.")


def admin_products():
    ver = st.session_state.get("pe_ver", 0)
    df = products.load_products()
    n_sample = int((df["is_sample"].astype(str).str.strip() == "1").sum())
    if n_sample:
        st.warning(f"{n_sample} product(s) are SAMPLE data (fake ratings/prices). Replace them with your real "
                   "products and set is_sample to 0 (or empty).")
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))

    # ---------- 1) photo
    st.subheader("1. Product photo")
    ids = [i for i in df["id"].tolist() if str(i).strip()]
    names = dict(zip(df["id"], df["name"]))
    if ids:
        pid = st.selectbox("Choose the product", ids, format_func=lambda i: f"{i} – {names.get(i, '')}")
        up = st.file_uploader("Choose a photo (jpg / png)", type=["jpg", "jpeg", "png"], key="prod_photo")
        if up is not None:
            st.image(up, caption="Preview – NOT saved yet", width=220)
            if st.button("✅ Save this photo for the selected product"):
                products.save_photo(pid, up)
                st.session_state["pe_ver"] = ver + 1          # reload the table below from the file
                st.session_state["flash"] = f"Photo saved for {pid}."
                st.rerun()
    st.markdown("**Current photos**")
    cols = st.columns(4)
    for i, (_, p) in enumerate(df.iterrows()):
        with cols[i % 4]:
            im = products.image_for(p)
            if im:
                st.image(im, caption=f"{p['id']} · {str(p['name'])[:22]}")
            else:
                st.caption(f"{p['id']}: no photo")

    # ---------- 2) table
    st.subheader("2. Edit products")
    st.caption("Edit cells, add rows at the bottom, then press Save. (Upload photos first, then edit the table.)")
    with st.expander("What do the columns mean?"):
        st.markdown(
            "- **skin_types**: oily; dry; normal; combination; or **all** (separate with ;)\n"
            "- **concerns**: acne (blackheads/whiteheads), pimple (red inflamed), dryness\n"
            "- **avoid_types**: skin types this product should NOT be shown to\n"
            "- **harsh**: 1 for strong actives (hidden when breakout is Severe)\n"
            "- **image**: a file name in assets/masks/ or a full https:// link\n"
            "- **rating / review_count / bought_text**: your real shop numbers, e.g. 4.5 / 1200 / 2K+ bought in past month\n"
            "- **buy_url**: product link for the Buy now button")
    edited = st.data_editor(df, num_rows="dynamic", key=f"prod_editor_{ver}")
    if st.button("💾 Save products"):
        products.save_products(edited)
        st.session_state["flash"] = "Saved. New scans will use this catalogue."
        st.session_state["pe_ver"] = ver + 1
        st.rerun()


def page_admin():
    st.title("🔐 Admin")
    pw = os.getenv("ADMIN_PASSWORD", "")
    if not pw:
        st.error("Set the ADMIN_PASSWORD environment variable (run start.bat / run.bat).")
        return
    entered = st.text_input("Admin password", type="password")
    if not hmac.compare_digest(entered.encode(), pw.encode()):
        st.info("Enter the admin password to continue.")
        return
    t1, t2 = st.tabs(["👥 Client records", "🧴 Face-mask products"])
    with t1:
        admin_clients()
    with t2:
        admin_products()


page = st.sidebar.radio("Menu", ["Analyze", "Admin"])
page_analyze() if page == "Analyze" else page_admin()
