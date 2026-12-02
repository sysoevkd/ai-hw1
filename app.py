from pathlib import Path
import pickle

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


st.set_page_config(page_title="цена автомобиля", layout="wide")


@st.cache_resource
def load_bundle():
    path = Path(__file__).parent / "car_model.pickle"

    with open(path, "rb") as file:
        return pickle.load(file)


bundle = load_bundle()

model = bundle["model"]
data = bundle["data"]
columns = bundle["columns"]
car_models = bundle["car_models"]

st.title("предсказание цены автомобиля")
st.write(
    "модель оценивает цену по характеристикам машины "
    "на основе учебного набора объявлений"
)

prediction_tab, graphs_tab, weights_tab = st.tabs([
    "предсказание",
    "данные",
    "коэффициенты"
])


with prediction_tab:
    st.write(
        "выбери автомобиль и укажи его характеристики "
        "цена будет показана в денежных единицах исходного набора"
    )

    with st.form("car_form"):
        full_name = st.selectbox(
            "название автомобиля",
            sorted(data["name"].unique())
        )

        left, right = st.columns(2)

        with left:
            year = st.number_input(
                "год выпуска",
                min_value=1980,
                max_value=2030,
                value=2015,
                step=1
            )

            km_driven = st.number_input(
                "пробег, км",
                min_value=0,
                value=60000,
                step=1000
            )

            mileage = st.number_input(
                "экономичность, км/л или км/кг для газового топлива",
                min_value=0.0,
                value=float(data["mileage"].median())
            )

            engine = st.number_input(
                "объём двигателя, см³",
                min_value=1,
                value=int(data["engine"].median()),
                step=100
            )

            max_power = st.number_input(
                "мощность, bhp",
                min_value=0.0,
                value=float(data["max_power"].median())
            )

            torque = st.number_input(
                "крутящий момент, Н·м",
                min_value=0.0,
                value=float(data["torque"].median())
            )

            max_torque_rpm = st.number_input(
                "обороты максимального момента, об/мин",
                min_value=0.0,
                value=float(data["max_torque_rpm"].median())
            )

        with right:
            fuel = st.selectbox(
                "топливо",
                sorted(data["fuel"].unique())
            )

            seller_type = st.selectbox(
                "тип продавца",
                sorted(data["seller_type"].unique())
            )

            transmission = st.selectbox(
                "коробка передач",
                sorted(data["transmission"].unique())
            )

            owner = st.selectbox(
                "владельцы",
                sorted(data["owner"].unique())
            )

            seats = st.selectbox(
                "количество мест",
                sorted(data["seats"].unique()),
                index=sorted(data["seats"].unique()).index(5)
            )

        submitted = st.form_submit_button("предсказать цену")

    if submitted:
        # марку обрабатываем так же, как в ноутбуке
        brand = full_name.lower().split()[0]

        if brand == "land":
            brand = "land rover"

        car = pd.DataFrame([{
            "name": brand,
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "torque": torque,
            "seats": int(seats),
            "max_torque_rpm": max_torque_rpm,
            "car_model": car_models[full_name]
        }])

        car = car[columns]
        prediction = model.predict(car)[0]

        if prediction > 0:
            st.metric("предсказанная цена", f"{prediction:,.0f}")
        else:
            st.warning(
                "для этих характеристик модель получила "
                "неположительную цену — такой прогноз непригоден"
            )



with graphs_tab:
    st.subheader("распределение цен")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=data, x="selling_price", bins=50, ax=ax)
    ax.set_xlabel("цена")
    ax.set_ylabel("количество автомобилей")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("цена и коробка передач")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(
        data=data,
        x="transmission",
        y="selling_price",
        ax=ax
    )
    ax.set_yscale("log")
    ax.set_xlabel("коробка передач")
    ax.set_ylabel("цена, логарифмическая шкала")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("мощность и цена")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(
        data=data,
        x="max_power",
        y="selling_price",
        alpha=0.4,
        ax=ax
    )
    ax.set_xlabel("мощность, bhp")
    ax.set_ylabel("цена")
    st.pyplot(fig)
    plt.close(fig)


with weights_tab:
    st.subheader("коэффициенты модели")

    feature_names = (
        model.named_steps["preprocessor"].get_feature_names_out()
    )

    weights = pd.Series(
        model.named_steps["model"].coef_,
        index=feature_names
    )

    largest = weights.abs().nlargest(15).index
    top_weights = weights.loc[largest].sort_values()

    fig, ax = plt.subplots(figsize=(10, 7))
    top_weights.plot.barh(ax=ax)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("коэффициент")
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "положительный коэффициент увеличивает прогноз цены, "
        "отрицательный уменьшает его при остальных равных признаках"
    )

    st.caption(
        "числовые признаки стандартизованы, категории закодированы OHE "
        "коэффициенты категорий показывают отличие от базовой категории "
        "это не доказательство причинного влияния"
    )