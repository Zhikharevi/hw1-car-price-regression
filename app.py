import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pickle"
TRAIN_PATH = BASE_DIR / "data" / "cars_train.csv"

st.set_page_config(page_title="Цена автомобиля", page_icon="", layout="wide")


# ---------------------------------------------------------------- загрузка
@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def to_float(series: pd.Series) -> pd.Series:
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248, ' bhp' -> NaN. Числа оставляет как есть."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def preprocess(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Те же шаги, что в ноутбуке: убираем единицы, заполняем пропуски медианами трейна."""
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        if col in df:
            df[col] = to_float(df[col])
    for col, med in art["fill_medians"].items():
        if col in df:
            df[col] = df[col].fillna(med)
    if "seats" in df:
        df["seats"] = df["seats"].astype(int)
    if "engine" in df:
        df["engine"] = df["engine"].astype(int)
    return df


@st.cache_data
def load_train(_art):
    df = pd.read_csv(TRAIN_PATH)
    features = df.columns.drop("selling_price")
    df = df.drop_duplicates(subset=features, keep="first").reset_index(drop=True)
    df = df.drop(columns="torque")
    return preprocess(df, _art)


def business_metric(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return np.mean(np.abs(y_pred - y_true) / y_true <= 0.1)


art = load_artifact()
pipeline = art["pipeline"]
FEATURES = art["num_cols"] + art["cat_cols"]
train = load_train(art)

# ---------------------------------------------------------------- шапка
st.title("Предсказание стоимости подержанного автомобиля")
st.caption(
    f"Модель: **{art['model_name']}** · R² на тесте = {art['metrics']['R2 test']:.3f} · "
    f"доля прогнозов с ошибкой ≤ 10% = {art['metrics']['business_metric (test)']:.1%}"
)

tab_eda, tab_pred, tab_weights = st.tabs(["EDA", "Предсказание", "Веса модели"])

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Обучающая выборка после предобработки")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объектов", f"{len(train):,}".replace(",", " "))
    c2.metric("Медианная цена", f"{train.selling_price.median():,.0f}".replace(",", " "))
    c3.metric("Медианный год", int(train.year.median()))
    c4.metric("Медианная мощность, bhp", f"{train.max_power.median():.0f}")

    with st.expander("Посмотреть данные"):
        st.dataframe(train.head(200), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        log_scale = st.checkbox("Логарифм цены", value=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        values = np.log1p(train.selling_price) if log_scale else train.selling_price
        sns.histplot(values, bins=50, ax=ax)
        ax.set_xlabel("log(1 + selling_price)" if log_scale else "selling_price")
        ax.set_title("Распределение цены")
        st.pyplot(fig)
        st.caption("Цена сильно скошена вправо, после логарифма распределение почти нормальное.")
    with col2:
        num = train.select_dtypes("number")
        fig, ax = plt.subplots(figsize=(6, 4.6))
        sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        ax.set_title("Корреляции Пирсона")
        st.pyplot(fig)

    st.subheader("Цена против числового признака")
    col1, col2 = st.columns([1, 3])
    with col1:
        x_feat = st.selectbox("Признак по оси X", ["max_power", "year", "engine", "km_driven", "mileage"])
        hue = st.selectbox("Цвет", ["transmission", "fuel", "seller_type", "owner"])
        log_y = st.checkbox("Лог-шкала по Y", value=True)
    with col2:
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.scatterplot(data=train, x=x_feat, y="selling_price", hue=hue, s=12, alpha=0.5, ax=ax)
        if log_y:
            ax.set_yscale("log")
        if x_feat == "km_driven":
            ax.set_xscale("log")
        st.pyplot(fig)

    st.subheader("Цена по категориям")
    cat = st.radio("Категориальный признак", ["transmission", "fuel", "seller_type", "owner", "seats"],
                   horizontal=True)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    order = train.groupby(cat)["selling_price"].median().sort_values().index
    sns.boxplot(data=train, x=cat, y="selling_price", order=order, showfliers=False, ax=ax)
    ax.set_yscale("log")
    st.pyplot(fig)

# ---------------------------------------------------------------- предсказание
with tab_pred:
    mode = st.radio("Как ввести данные?", ["Заполнить форму", "Загрузить CSV"], horizontal=True)

    if mode == "Заполнить форму":
        rng = art["num_ranges"]
        cats = art["categories"]
        with st.form("car_form"):
            c1, c2, c3 = st.columns(3)
            year = c1.number_input("Год выпуска", 1980, 2025, int(rng["year"]["50%"]))
            km = c1.number_input("Пробег, км", 0, 3_000_000, int(rng["km_driven"]["50%"]), step=1000)
            mileage = c1.number_input("Расход (км на литр/кг)", 0.0, 50.0, float(rng["mileage"]["50%"]))
            engine = c2.number_input("Объём двигателя, CC", 500, 7000, int(rng["engine"]["50%"]), step=50)
            power = c2.number_input("Мощность, bhp", 0.0, 600.0, float(rng["max_power"]["50%"]))
            seats = c2.selectbox("Мест", cats["seats"], index=cats["seats"].index(5))
            fuel = c3.selectbox("Топливо", cats["fuel"])
            seller = c3.selectbox("Продавец", cats["seller_type"], index=cats["seller_type"].index("Individual"))
            trans = c3.selectbox("Коробка", cats["transmission"], index=cats["transmission"].index("Manual"))
            owner = st.selectbox("Владелец", cats["owner"], index=cats["owner"].index("First Owner"))
            submitted = st.form_submit_button("Оценить", type="primary")

        if submitted:
            obj = pd.DataFrame([{
                "year": year, "km_driven": km, "mileage": mileage, "engine": engine, "max_power": power,
                "fuel": fuel, "seller_type": seller, "transmission": trans, "owner": owner, "seats": seats,
            }])
            price = float(pipeline.predict(obj[FEATURES])[0])
            if price <= 0:
                st.warning(f"Модель выдала {price:,.0f} ₹. Линейная модель плохо работает для старых "
                           "дешёвых машин и может давать отрицательную цену.".replace(",", " "))
                st.stop()
            st.success(f"Оценка стоимости: **{price:,.0f}** ₹".replace(",", " "))
            st.caption(f"Диапазон ±10%: {price * 0.9:,.0f} - {price * 1.1:,.0f} ₹".replace(",", " "))

    else:
        st.markdown(
            "CSV должен содержать колонки `year, km_driven, fuel, seller_type, transmission, owner, "
            "mileage, engine, max_power, seats` - как в исходном датасете. Единицы измерения "
            "(`23.4 kmpl`, `1248 CC`, `74 bhp`) можно оставить, лишние колонки (`name`, `torque`) игнорируются. "
            "Если есть `selling_price`, посчитаю метрики."
        )
        file = st.file_uploader("CSV-файл", type="csv")
        if file is not None:
            raw = pd.read_csv(file)
            missing = [c for c in FEATURES if c not in raw.columns]
            if missing:
                st.error(f"В файле не хватает колонок: {missing}")
            else:
                data = preprocess(raw, art)
                unknown = {c: sorted(set(data[c]) - set(art["categories"][c])) for c in art["cat_cols"]}
                unknown = {c: v for c, v in unknown.items() if v}
                if unknown:
                    st.warning(f"Категории, которых не было в обучении (будут закодированы как базовые): {unknown}")
                pred = pipeline.predict(data[FEATURES])
                out = raw.copy()
                out["predicted_price"] = pred.round(-3)
                st.dataframe(out, width="stretch")
                st.download_button("Скачать предсказания", out.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")

                if "selling_price" in raw:
                    y = raw["selling_price"].astype(float)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("R²", f"{1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}")
                    c2.metric("RMSE", f"{np.sqrt(((y - pred) ** 2).mean()):,.0f}".replace(",", " "))
                    c3.metric("Ошибка ≤ 10%", f"{business_metric(y, pred):.1%}")
                    fig, ax = plt.subplots(figsize=(6, 5))
                    ax.scatter(y, pred, s=10, alpha=0.5)
                    lim = [min(y.min(), pred.min()), max(y.max(), pred.max())]
                    ax.plot(lim, lim, "r--", lw=1)
                    ax.set_xscale("log"); ax.set_yscale("log")
                    ax.set_xlabel("Реальная цена"); ax.set_ylabel("Предсказание")
                    st.pyplot(fig)

# ---------------------------------------------------------------- веса
with tab_weights:
    coefs = pd.DataFrame({
        "feature": [f.split("__", 1)[1] for f in art["feature_names"]],
        "coef": art["coef"],
    })
    coefs = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index)

    st.markdown(
        "Вес показывает, на сколько рупий меняется предсказанная цена:\n"
        "- для числовых признаков (они стандартизованы) - при росте признака на 1 стандартное отклонение;\n"
        "- для категорий - по сравнению с базовой категорией (выкинута при OHE с `drop='first'`)."
    )
    top_n = st.slider("Сколько признаков показать", 5, len(coefs), len(coefs))
    show = coefs.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in show["coef"]]
    ax.barh(show["feature"], show["coef"], color=colors)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("вес в модели, рупий")
    st.pyplot(fig)
    st.dataframe(coefs.style.format({"coef": "{:,.0f}"}),
                 width="stretch", hide_index=True)

    st.subheader("Сравнение всех моделей из ноутбука")
    res = pd.DataFrame(art["all_results"]).T
    st.dataframe(res.style.format({"R2 train": "{:.3f}", "R2 test": "{:.3f}", "MSE train": "{:.2e}",
                                   "MSE test": "{:.2e}", "business_metric (test)": "{:.1%}"}),
                 width="stretch")
