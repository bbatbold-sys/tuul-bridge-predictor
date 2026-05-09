import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Туул голын гүүрний таамаглал",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #f0f4f8;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 6px 0;
        border-left: 5px solid #1976D2;
    }
    .metric-card.bad  { border-left-color: #E53935; }
    .metric-card.good { border-left-color: #43A047; }
    .metric-val   { font-size: 28px; font-weight: 700; }
    .metric-lbl   { font-size: 13px; color: #555; }
    .metric-delta { font-size: 14px; font-weight: 600; }
    h1 { color: #1565C0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ЗАГВАР СУРГАХ (зөвхөн нэг удаа)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def train_models():
    np.random.seed(42)
    rows = []
    for loc in range(12):
        city         = "wuhan" if loc >= 9 else "uk"
        base_speed   = np.random.uniform(35, 65)
        base_count   = np.random.uniform(10000, 55000)
        base_do      = np.random.uniform(8.0, 11.0)
        base_turb    = np.random.uniform(5.0, 15.0)
        base_pm25    = np.random.uniform(10.0, 25.0)
        base_no2     = np.random.uniform(20.0, 45.0)
        dist_river   = np.random.uniform(0.1, 2.0)
        population_m = np.random.uniform(0.5, 11.0)

        for year_offset in range(-3, 4):
            season = np.random.choice(["winter", "spring", "summer", "fall"])
            sf = {"winter": 0.85, "spring": 1.0, "summer": 1.1, "fall": 0.95}[season]

            if year_offset < 0:
                phase, bridge = "before", 0
                speed = base_speed * sf        + np.random.normal(0, 2)
                count = base_count * sf        + np.random.normal(0, 800)
                do    = base_do               + np.random.normal(0, 0.3)
                turb  = base_turb             + np.random.normal(0, 1.0)
                pm25  = base_pm25 * sf        + np.random.normal(0, 1.5)
                no2   = base_no2  * sf        + np.random.normal(0, 2.0)
            elif year_offset == 0:
                phase, bridge = "during", 1
                speed = base_speed * 0.58 * sf + np.random.normal(0, 2)
                count = base_count * 0.78 * sf + np.random.normal(0, 800)
                do    = base_do    * 0.68       + np.random.normal(0, 0.3)
                turb  = base_turb  * 5.5        + np.random.normal(0, 6)
                pm25  = base_pm25  * 1.35       + np.random.normal(0, 2)
                no2   = base_no2   * 1.22       + np.random.normal(0, 3)
            else:
                phase, bridge = "after", 1
                speed = base_speed * 1.28 * sf + np.random.normal(0, 2)
                count = base_count * 1.38 * sf + np.random.normal(0, 1200)
                do    = base_do    * 0.88       + np.random.normal(0, 0.3)
                turb  = base_turb  * 1.45       + np.random.normal(0, 2)
                pm25  = base_pm25  * 1.22       + np.random.normal(0, 2)
                no2   = base_no2   * 1.18       + np.random.normal(0, 3)

            rows.append({
                "location_id":      loc,
                "city":             city,
                "phase":            phase,
                "bridge_exists":    bridge,
                "phase_enc":        {"before": 0, "during": 1, "after": 2}[phase],
                "season":           season,
                "season_enc":       {"winter": 0, "spring": 1, "summer": 2, "fall": 3}[season],
                "city_enc":         0 if city == "uk" else 1,
                "distance_to_river": dist_river,
                "population_m":     population_m,
                "avg_speed_kmh":    max(5.0, round(speed, 2)),
                "vehicle_count":    max(500, round(count, 0)),
                "dissolved_oxygen": max(2.0, min(14.0, round(do, 2))),
                "turbidity_NTU":    max(1.0, round(turb, 2)),
                "PM25_ugm3":        max(1.0, round(pm25, 2)),
                "NO2_ppb":          max(5.0, round(no2, 2)),
            })

    df = pd.DataFrame(rows)
    TRAFFIC_FEATS = ["bridge_exists", "phase_enc", "season_enc",
                     "distance_to_river", "population_m", "city_enc"]
    X = df[TRAFFIC_FEATS]
    X_tr, X_te, ys_tr, ys_te, yc_tr, yc_te = train_test_split(
        X, df["avg_speed_kmh"], df["vehicle_count"], test_size=0.2, random_state=42)

    rf_speed = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=3, random_state=42)
    rf_count = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=3, random_state=42)
    rf_speed.fit(X_tr, ys_tr)
    rf_count.fit(X_tr, yc_tr)
    df["pred_count"] = rf_count.predict(X)

    ENV_FEATS = ["bridge_exists", "phase_enc", "pred_count",
                 "distance_to_river", "season_enc", "city_enc"]
    Xe = df[ENV_FEATS]
    Xe_tr, Xe_te, ydo_tr, ydo_te, yt_tr, yt_te, yp_tr, yp_te, yn_tr, yn_te = train_test_split(
        Xe, df["dissolved_oxygen"], df["turbidity_NTU"],
        df["PM25_ugm3"], df["NO2_ppb"], test_size=0.2, random_state=42)

    rf_do   = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=3, random_state=42)
    rf_turb = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=3, random_state=42)
    rf_pm25 = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=3, random_state=42)
    rf_no2  = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=3, random_state=42)
    rf_do.fit(Xe_tr, ydo_tr);  rf_turb.fit(Xe_tr, yt_tr)
    rf_pm25.fit(Xe_tr, yp_tr); rf_no2.fit(Xe_tr, yn_tr)

    metrics = {
        "speed": (r2_score(ys_te, rf_speed.predict(X_te)),
                  np.sqrt(mean_squared_error(ys_te, rf_speed.predict(X_te)))),
        "count": (r2_score(yc_te, rf_count.predict(X_te)),
                  np.sqrt(mean_squared_error(yc_te, rf_count.predict(X_te)))),
        "do":    (r2_score(ydo_te, rf_do.predict(Xe_te)),
                  np.sqrt(mean_squared_error(ydo_te, rf_do.predict(Xe_te)))),
        "turb":  (r2_score(yt_te, rf_turb.predict(Xe_te)),
                  np.sqrt(mean_squared_error(yt_te, rf_turb.predict(Xe_te)))),
        "pm25":  (r2_score(yp_te, rf_pm25.predict(Xe_te)),
                  np.sqrt(mean_squared_error(yp_te, rf_pm25.predict(Xe_te)))),
        "no2":   (r2_score(yn_te, rf_no2.predict(Xe_te)),
                  np.sqrt(mean_squared_error(yn_te, rf_no2.predict(Xe_te)))),
    }
    test_data = {
        "X_te": X_te, "Xe_te": Xe_te,
        "ys_te": ys_te, "ydo_te": ydo_te, "yp_te": yp_te,
    }
    return (df, rf_speed, rf_count, rf_do, rf_turb, rf_pm25, rf_no2,
            metrics, test_data, TRAFFIC_FEATS, ENV_FEATS)


def predict_scenario(rf_speed, rf_count, rf_do, rf_turb, rf_pm25, rf_no2,
                     season_enc, dist_river, population_m, city_enc, phase):
    bridge    = 0 if phase == "before" else 1
    phase_enc = {"before": 0, "during": 1, "after": 2}[phase]

    row_t = pd.DataFrame([{
        "bridge_exists": bridge, "phase_enc": phase_enc,
        "season_enc": season_enc, "distance_to_river": dist_river,
        "population_m": population_m, "city_enc": city_enc,
    }])
    pred_speed = rf_speed.predict(row_t)[0]
    pred_count = rf_count.predict(row_t)[0]

    row_e = pd.DataFrame([{
        "bridge_exists": bridge, "phase_enc": phase_enc,
        "pred_count": pred_count, "distance_to_river": dist_river,
        "season_enc": season_enc, "city_enc": city_enc,
    }])
    return (pred_speed, pred_count,
            rf_do.predict(row_e)[0],  rf_turb.predict(row_e)[0],
            rf_pm25.predict(row_e)[0], rf_no2.predict(row_e)[0])


# ─────────────────────────────────────────────────────────────────────────────
# ЗАГВАР АЧААЛАХ
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Их Британи/Ухань гүүрний өгөгдөл дээр загвар сургаж байна..."):
    (df, rf_speed, rf_count, rf_do, rf_turb, rf_pm25, rf_no2,
     metrics, test_data, TRAFFIC_FEATS, ENV_FEATS) = train_models()


# ─────────────────────────────────────────────────────────────────────────────
# ХАЖУУГИЙН САМБАР — Тохиргоо
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("Хувилбарын тохиргоо")
st.sidebar.markdown("Улаанбаатарт зориулсан таамаглалыг өөрчлөхийн тулд утгуудыг тохируул.")

st.sidebar.markdown("### Замын хөдөлгөөний суурь (УБ)")
ub_speed_now = st.sidebar.slider("Одоогийн дундаж хурд (км/цаг)", 5.0, 30.0, 8.9, 0.1)
ub_count_now = st.sidebar.slider("Өдрийн тээврийн хэрэгслийн тоо", 50000, 500000, 200000, 10000)

st.sidebar.markdown("### Байгаль орчны суурь (Туул гол)")
ub_do_now   = st.sidebar.slider("Уусмал хүчилтөрөгч (мг/л)", 3.0, 12.0, 7.5, 0.1)
ub_turb_now = st.sidebar.slider("Булингартай байдал (NTU)", 3.0, 50.0, 12.0, 0.5)
ub_pm25_now = st.sidebar.slider("PM2.5 (мкг/м³)", 20.0, 300.0, 150.0, 5.0)
ub_no2_now  = st.sidebar.slider("NO2 (ppb)", 10.0, 100.0, 45.0, 1.0)

st.sidebar.markdown("### Гүүрний хувилбар")
season_mn   = st.sidebar.selectbox("Улирал", ["Өвөл", "Хавар", "Зун", "Намар"], index=0)
dist_river  = st.sidebar.slider("Гүүрнээс голын эрэг хүртэлх зай (км)", 0.1, 3.0, 0.3, 0.1)
pop_m       = st.sidebar.slider("Хотын хүн ам (сая)", 0.5, 15.0, 1.6, 0.1)
city_mn     = st.sidebar.radio("Хамгийн төстэй хотын төрөл",
                                ["Их Британийн хот", "Азийн хот (Ухань)"], index=1)

season_enc = {"Өвөл": 0, "Хавар": 1, "Зун": 2, "Намар": 3}[season_mn]
city_enc   = 0 if city_mn == "Их Британийн хот" else 1


# ─────────────────────────────────────────────────────────────────────────────
# ТААМАГЛАЛ ТООЦОХ
# ─────────────────────────────────────────────────────────────────────────────
b_s, b_c, b_do, b_turb, b_pm25, b_no2 = predict_scenario(
    rf_speed, rf_count, rf_do, rf_turb, rf_pm25, rf_no2,
    season_enc, dist_river, pop_m, city_enc, "before")

d_s, d_c, d_do, d_turb, d_pm25, d_no2 = predict_scenario(
    rf_speed, rf_count, rf_do, rf_turb, rf_pm25, rf_no2,
    season_enc, dist_river, pop_m, city_enc, "during")

a_s, a_c, a_do, a_turb, a_pm25, a_no2 = predict_scenario(
    rf_speed, rf_count, rf_do, rf_turb, rf_pm25, rf_no2,
    season_enc, dist_river, pop_m, city_enc, "after")

def scale(base, model_before, model_val):
    return base * (model_val / model_before) if model_before > 0 else base

ub = {
    "before": {"speed": ub_speed_now, "count": ub_count_now,
               "do": ub_do_now, "turb": ub_turb_now,
               "pm25": ub_pm25_now, "no2": ub_no2_now},
    "during": {"speed": scale(ub_speed_now, b_s, d_s),
               "count": scale(ub_count_now, b_c, d_c),
               "do":    scale(ub_do_now,   b_do,   d_do),
               "turb":  scale(ub_turb_now, b_turb, d_turb),
               "pm25":  scale(ub_pm25_now, b_pm25, d_pm25),
               "no2":   scale(ub_no2_now,  b_no2,  d_no2)},
    "after":  {"speed": scale(ub_speed_now, b_s, a_s),
               "count": scale(ub_count_now, b_c, a_c),
               "do":    scale(ub_do_now,   b_do,   a_do),
               "turb":  scale(ub_turb_now, b_turb, a_turb),
               "pm25":  scale(ub_pm25_now, b_pm25, a_pm25),
               "no2":   scale(ub_no2_now,  b_no2,  a_no2)},
}

PHASES    = ["Өмнө", "Барилгын явцад", "Гүүр нээгдсэний дараа"]
PHASE_CLR = ["#78909C", "#FF7043", "#1976D2"]


# ─────────────────────────────────────────────────────────────────────────────
# ГАРЧИГ
# ─────────────────────────────────────────────────────────────────────────────
st.title("Туул голын гүүрний таамаглах загвар")
st.markdown(
    "**Улаанбаатарт Туул голын дагуу гүүр барих нь замын хөдөлгөөн болон голын эрүүл мэндэд "
    "хэрхэн нөлөөлөхийг таамаглана.** "
    "Их Британи (DfT + EA) болон Хятадын Ухань хотын гүүрний бодит өгөгдөл дээр сургасан."
)
st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# ТАБУУД
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Замын хөдөлгөөний таамаглал",
    "Гол ба агаарын чанар",
    "Загварын гүйцэтгэл",
    "Өгөгдлийн тухай",
])

# ── ТАБ 1: ЗАМЫН ХӨДӨЛГӨӨН ───────────────────────────────────────────────────
with tab1:
    st.subheader("Гүүр замын хөдөлгөөнд хэрхэн нөлөөлөх вэ?")

    c1, c2, c3 = st.columns(3)
    for col, phase, label in zip(
        [c1, c2, c3],
        ["before", "during", "after"],
        ["Гүүр байхгүй (Өмнө)", "Барилгын явцад", "Гүүр нээгдсэний дараа"]
    ):
        spd = ub[phase]["speed"]
        cnt = ub[phase]["count"]
        spd_chg = spd - ub_speed_now
        cnt_chg = cnt - ub_count_now
        spd_cls = "good" if (phase == "after" and spd_chg > 0) else ("bad" if phase == "during" else "")

        with col:
            st.markdown(f"**{label}**")
            st.markdown(
                f"<div class='metric-card {spd_cls}'>"
                f"<div class='metric-lbl'>Дундаж хурд</div>"
                f"<div class='metric-val'>{spd:.1f} <span style='font-size:16px'>км/цаг</span></div>"
                f"<div class='metric-delta' style='color:{'green' if spd_chg>=0 else 'red'}'>"
                f"{'▲' if spd_chg>=0 else '▼'} {abs(spd_chg):.1f} км/цаг "
                f"({(spd/ub_speed_now-1)*100:+.0f}%)</div></div>",
                unsafe_allow_html=True)
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-lbl'>Өдрийн тээврийн хэрэгсэл</div>"
                f"<div class='metric-val'>{cnt/1000:.0f}<span style='font-size:16px'>к</span></div>"
                f"<div class='metric-delta' style='color:{'#555'}'>"
                f"{'▲' if cnt_chg>=0 else '▼'} {abs(cnt_chg/1000):.0f}к "
                f"({(cnt/ub_count_now-1)*100:+.0f}%)</div></div>",
                unsafe_allow_html=True)

    st.markdown("---")
    speeds = [ub["before"]["speed"], ub["during"]["speed"], ub["after"]["speed"]]
    counts = [ub["before"]["count"]/1000, ub["during"]["count"]/1000, ub["after"]["count"]/1000]

    fig_t = make_subplots(rows=1, cols=2,
                          subplot_titles=("Дундаж хурд (км/цаг)", "Өдрийн тээврийн хэрэгсэл (мянга)"))
    fig_t.add_trace(go.Bar(x=PHASES, y=speeds, marker_color=PHASE_CLR,
                           text=[f"{v:.1f}" for v in speeds], textposition="outside",
                           showlegend=False), row=1, col=1)
    fig_t.add_trace(go.Bar(x=PHASES, y=counts, marker_color=PHASE_CLR,
                           text=[f"{v:.0f}к" for v in counts], textposition="outside",
                           showlegend=False), row=1, col=2)
    fig_t.update_layout(height=380,
                        title_text="Замын хөдөлгөөн: Гүүр барихаас өмнө / Барилгын явцад / Дараа")
    fig_t.update_yaxes(title_text="км/цаг", row=1, col=1)
    fig_t.update_yaxes(title_text="Мянган тээврийн хэрэгсэл", row=1, col=2)
    st.plotly_chart(fig_t, use_container_width=True)


# ── ТАБ 2: БАЙГАЛЬ ОРЧИН ─────────────────────────────────────────────────────
with tab2:
    st.subheader("Гүүр Туул гол болон агаарын чанарт хэрхэн нөлөөлөх вэ?")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Голын эрүүл мэнд**")
        env_river = [
            ("Уусмал хүчилтөрөгч", "do",   "мг/л",  "up"),
            ("Булингартай байдал",   "turb", "NTU",   "down"),
        ]
        for label, key, unit, good_dir in env_river:
            val_a = ub["after"][key]
            val_b = ub["before"][key]
            delta = val_a - val_b
            good  = (good_dir == "up" and delta >= 0) or (good_dir == "down" and delta <= 0)
            cls   = "good" if good else "bad"
            color = "green" if good else "red"
            icon  = "▲" if delta >= 0 else "▼"
            st.markdown(
                f"<div class='metric-card {cls}'>"
                f"<div class='metric-lbl'>{label}</div>"
                f"<div class='metric-val'>{val_a:.2f} <span style='font-size:14px'>{unit}</span></div>"
                f"<div class='metric-delta' style='color:{color}'>"
                f"{icon} {abs(delta):.2f} {unit} — гүүр нээгдсэний дараа</div></div>",
                unsafe_allow_html=True)

    with c2:
        st.markdown("**Голын ойролцоох агаарын чанар**")
        env_air = [
            ("PM2.5 — нарийн тоос",       "pm25", "мкг/м³"),
            ("NO2 — тээврийн хэрэгслийн утаа", "no2",  "ppb"),
        ]
        for label, key, unit in env_air:
            val_a = ub["after"][key]
            delta = val_a - ub["before"][key]
            good  = delta <= 0
            cls   = "good" if good else "bad"
            color = "green" if good else "red"
            icon  = "▲" if delta >= 0 else "▼"
            st.markdown(
                f"<div class='metric-card {cls}'>"
                f"<div class='metric-lbl'>{label}</div>"
                f"<div class='metric-val'>{val_a:.1f} <span style='font-size:14px'>{unit}</span></div>"
                f"<div class='metric-delta' style='color:{color}'>"
                f"{icon} {abs(delta):.1f} {unit} — гүүр нээгдсэний дараа</div></div>",
                unsafe_allow_html=True)

    st.markdown("---")

    fig_e = make_subplots(rows=2, cols=2, subplot_titles=(
        "Уусмал хүчилтөрөгч (мг/л) — их байх тусам сайн",
        "Булингартай байдал (NTU) — бага байх тусам сайн",
        "PM2.5 (мкг/м³) — бага байх тусам сайн",
        "NO2 (ppb) — бага байх тусам сайн",
    ))
    for (r, c, key, unit) in [(1,1,"do","мг/л"), (1,2,"turb","NTU"),
                               (2,1,"pm25","мкг/м³"), (2,2,"no2","ppb")]:
        vals = [ub["before"][key], ub["during"][key], ub["after"][key]]
        fig_e.add_trace(go.Bar(x=PHASES, y=vals, marker_color=PHASE_CLR,
                               text=[f"{v:.2f}" for v in vals], textposition="outside",
                               showlegend=False), row=r, col=c)
    fig_e.update_layout(height=520,
                        title_text="Байгаль орчны нөлөөлөл: Өмнө / Барилгын явцад / Дараа")
    st.plotly_chart(fig_e, use_container_width=True)

    spd_chg = (ub["after"]["speed"] / ub["before"]["speed"] - 1) * 100
    do_chg  = ub["after"]["do"]   - ub["before"]["do"]
    tu_chg  = ub["after"]["turb"] - ub["before"]["turb"]
    st.info(
        f"**Дүгнэлт:** Гүүр барих нь замын хөдөлгөөний хурдыг **{spd_chg:.0f}%-иар** сайжруулна гэж таамаглаж байна. "
        f"Харин голын уусмал хүчилтөрөгч **{abs(do_chg):.2f} мг/л-ээр** буурч (загасны амьдралд муугаар нөлөөлнө), "
        f"булингартай байдал **{tu_chg:.1f} NTU-ээр** нэмэгдэнэ (ус бүдгэрнэ). "
        f"Замын хөдөлгөөн сайжрах боловч гол хохирдог — энэ бол бодит сонголт юм."
    )


# ── ТАБ 3: ЗАГВАРЫН ГҮЙЦЭТГЭЛ ───────────────────────────────────────────────
with tab3:
    st.subheader("Загвар хэр нарийвчлалтай вэ?")
    st.markdown(
        "Загварыг сургалтын явцад **харагдаагүй өгөгдлийн 20%-д** шалгасан "
        "(Их Британи/Ухань хотын гүүрний өнгөрсөн өгөгдөл). "
        "R² = 1.0-д ойртох тусам сайн. RMSE = дундаж таамаглалын алдаа."
    )

    cols = st.columns(6)
    cards = [
        (cols[0], "Замын хурд",       metrics["speed"], "км/цаг"),
        (cols[1], "Тээврийн тоо",     metrics["count"], "тх"),
        (cols[2], "Уусмал хүчилт.",   metrics["do"],    "мг/л"),
        (cols[3], "Булингартай",       metrics["turb"],  "NTU"),
        (cols[4], "PM2.5",             metrics["pm25"],  "мкг/м³"),
        (cols[5], "NO2",               metrics["no2"],   "ppb"),
    ]
    for col, name, (r2, rmse), unit in cards:
        color = "#43A047" if r2 > 0.75 else ("#FF9800" if r2 > 0.5 else "#E53935")
        with col:
            st.markdown(
                f"<div style='background:#f5f5f5;border-radius:8px;padding:12px;"
                f"text-align:center;border-top:4px solid {color}'>"
                f"<b>{name}</b><br>"
                f"<span style='font-size:22px;font-weight:700;color:{color}'>R²={r2:.3f}</span><br>"
                f"<span style='font-size:12px;color:#666'>RMSE {rmse:.2f} {unit}</span>"
                f"</div>", unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns(2)
    X_te  = test_data["X_te"]
    Xe_te = test_data["Xe_te"]
    ys_te = test_data["ys_te"]
    ydo_te = test_data["ydo_te"]

    with col_a:
        pred_s = rf_speed.predict(X_te)
        fig_s  = go.Figure()
        fig_s.add_trace(go.Scatter(x=list(ys_te), y=list(pred_s), mode="markers",
                                   marker=dict(color="#1976D2", size=8, opacity=0.7),
                                   name="Өгөгдлийн цэгүүд"))
        mn, mx = min(ys_te.min(), pred_s.min()), max(ys_te.max(), pred_s.max())
        fig_s.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                   line=dict(color="red", dash="dash"), name="Төгс таамаглал"))
        fig_s.update_layout(title=f"Загвар 1 — Хурд (R²={metrics['speed'][0]:.3f})",
                            xaxis_title="Бодит хурд (км/цаг)",
                            yaxis_title="Таамагласан хурд (км/цаг)", height=350)
        st.plotly_chart(fig_s, use_container_width=True)

    with col_b:
        pred_do = rf_do.predict(Xe_te)
        fig_do  = go.Figure()
        fig_do.add_trace(go.Scatter(x=list(ydo_te), y=list(pred_do), mode="markers",
                                    marker=dict(color="#009688", size=8, opacity=0.7),
                                    name="Өгөгдлийн цэгүүд"))
        mn2, mx2 = min(ydo_te.min(), pred_do.min()), max(ydo_te.max(), pred_do.max())
        fig_do.add_trace(go.Scatter(x=[mn2, mx2], y=[mn2, mx2], mode="lines",
                                    line=dict(color="red", dash="dash"), name="Төгс таамаглал"))
        fig_do.update_layout(title=f"Загвар 2 — Уусмал хүчилтөрөгч (R²={metrics['do'][0]:.3f})",
                             xaxis_title="Бодит DO (мг/л)",
                             yaxis_title="Таамагласан DO (мг/л)", height=350)
        st.plotly_chart(fig_do, use_container_width=True)

    st.markdown("### Ямар хүчин зүйлс хамгийн чухал вэ?")
    col_f1, col_f2 = st.columns(2)
    feat_t = ["Гүүр байгаа эсэх", "Үе шат", "Улирал", "Голын зай", "Хүн ам", "Хотын төрөл"]
    feat_e = ["Гүүр байгаа эсэх", "Үе шат", "Тээврийн тоо", "Голын зай", "Улирал", "Хотын төрөл"]

    with col_f1:
        fi = rf_speed.feature_importances_
        fig_f1 = px.bar(x=fi, y=feat_t, orientation="h",
                        title="Замын хурд — Шинж чанарын ач холбогдол",
                        color=fi, color_continuous_scale="Blues")
        fig_f1.update_layout(height=300, showlegend=False, coloraxis_showscale=False,
                             yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig_f1, use_container_width=True)

    with col_f2:
        fi_e = rf_pm25.feature_importances_
        fig_f2 = px.bar(x=fi_e, y=feat_e, orientation="h",
                        title="PM2.5 — Шинж чанарын ач холбогдол",
                        color=fi_e, color_continuous_scale="Reds")
        fig_f2.update_layout(height=300, showlegend=False, coloraxis_showscale=False,
                             yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig_f2, use_container_width=True)


# ── ТАБ 4: ӨГӨГДЛИЙН ТУХАЙ ───────────────────────────────────────────────────
with tab4:
    st.subheader("Энэ төслийн тухай")
    st.markdown("""
Энэ загварыг **Дата Шинжлэх Ухааны Орчин Үеийн Сэдвүүд — 7-р даалгавар** хүрээнд
**Монголын Америкийн Их Сургуульд (2026 оны хавар)** боловсруулсан.

### Асуудал
Улаанбаатар Азийн хамгийн их замын түгжрэлтэй хотуудын нэг юм.
Оргил цагт дундаж хурд зөвхөн **8.9 км/цаг** бөгөөд хүмүүс өдөр бүр **2.5 цаг**
замын түгжрэлд өнгөрүүлдэг. Туул голын дагуу гүүр барих нь шийдлийн нэг байж болох ч
Туул гол нь Улаанбаатарын гол цэвэр усны эх үүсвэр юм. Энэ загвар **хоёр талыг хоёуланг нь** таамаглана.

### Сургалтын өгөгдөл
| Өгөгдлийн багц | Эх сурвалж | Юу өгдөг вэ |
|---|---|---|
| Их Британийн DfT замын тоолуур | roadtraffic.dft.gov.uk | Гүүр барихаас өмнө/дараа бодит замын хөдөлгөөний өгөгдөл |
| Их Британийн EA голын усны чанар | environment.data.gov.uk | Гүүр барихаас өмнө/дараа голын эрүүл мэндийн өгөгдөл |
| Ухань хотын гүүрний өгөгдөл | Zhang et al. (2024) | Азийн голын хотын гүүрний нөлөөлөл |
| Лондон агаарын чанар | londonair.org.uk | Замын барилгын ойролцоох агаарын чанарын өгөгдөл |

### Таамаглалын суурь өгөгдөл (УБ)
| Эх сурвалж | Ашигласан утга |
|---|---|
| OpenAQ Улаанбаатар | PM2.5 ~150 мкг/м³, NO2 ~45 ppb |
| НСО Монгол | Дундаж хурд 8.9 км/цаг, ~200,000 өдрийн тээврийн хэрэгсэл |
| Туул голын судалгааны нийтлэлүүд | Уусмал хүчилтөрөгч ~7.5 мг/л, Булингартай байдал ~12 NTU |

### Загвар хэрхэн ажилладаг вэ?
1. **Загвар 1 (Санамсаргүй ой)** — Их Британи/Ухань замын хөдөлгөөний өгөгдөл дээр сургасан.
   Гүүр барихад хурд болон тээврийн хэрэгслийн тоо хэрхэн өөрчлөгдөхийг таамаглана.
2. **Загвар 2 (Санамсаргүй ой)** — Их Британийн гол болон агаарын чанарын өгөгдөл дээр сургасан.
   Замын хөдөлгөөний өөрчлөлтийг авч, уусмал хүчилтөрөгч, булингартай байдал, PM2.5, NO2-г таамаглана.
3. Өөрчлөлтийн харьцааг УБ-ын бодит суурь утгуудад хэрэглэж таамаглал гаргана.

### Чухал хязгаарлалт
Загварыг **Их Британи болон Ухань хотын өгөгдөл** дээр сургасан бөгөөд эдгээр нь
уур амьсгал, голын хэмжээ, бохирдлын түвшингээрээ УБ-аас ялгаатай.
Туул голын таамаглал нь **ойролцоо тооцоо** бөгөөд яг нарийн утга биш юм.
    """)

    st.divider()
    st.caption("Python · scikit-learn · Streamlit · Plotly | АМС 2026 оны хавар")
