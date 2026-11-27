"""Streamlit UI for the Crop & Fertilizer Recommendation System."""
import pandas as pd
import streamlit as st

import ml
import storage

st.set_page_config(page_title="Crop & Fertilizer Recommendation", page_icon="🌾", layout="wide")

# column -> (label, widget minimum, widget maximum, default, step)
CROP_INPUTS = {
    "N": ("Nitrogen (N)", 0, 200, 50, 1),
    "P": ("Phosphorus (P)", 0, 200, 50, 1),
    "K": ("Potassium (K)", 0, 250, 50, 1),
    "temperature": ("Temperature (°C)", 0.0, 50.0, 25.0, 0.1),
    "humidity": ("Humidity (%)", 0.0, 100.0, 70.0, 0.1),
    "ph": ("Soil pH", 0.0, 14.0, 6.5, 0.1),
    "rainfall": ("Rainfall (mm)", 0.0, 500.0, 100.0, 0.1),
}
FERT_INPUTS = {
    "Temparature": ("Temperature (°C)", 0, 50, 30, 1),
    "Humidity": ("Humidity (%)", 0, 100, 60, 1),
    "Moisture": ("Soil moisture (%)", 0, 100, 40, 1),
    "Nitrogen": ("Nitrogen", 0, 100, 15, 1),
    "Potassium": ("Potassium", 0, 100, 5, 1),
    "Phosphorous": ("Phosphorus", 0, 100, 18, 1),
}
# name -> (full name, (N, P2O5, K2O) percent, description)
FERTILIZERS = {
    "Urea": ("Urea (Carbamide)", (46, 0, 0), "High-nitrogen fertilizer that promotes leaf and stem growth."),
    "DAP": ("Diammonium Phosphate", (18, 46, 0), "Rich in phosphorus; supports root development and early growth."),
    "14-35-14": ("NPK 14-35-14", (14, 35, 14), "Phosphorus-heavy blend that supports flowering and fruiting."),
    "28-28": ("NPK 28-28-0", (28, 28, 0), "Equal nitrogen and phosphorus for vegetative growth and roots."),
    "17-17-17": ("NPK 17-17-17", (17, 17, 17), "Fully balanced blend suited to all growth stages."),
    "20-20": ("NPK 20-20-0", (20, 20, 0), "Balanced nitrogen and phosphorus for early growth."),
    "10-26-26": ("NPK 10-26-26", (10, 26, 26), "Low nitrogen, high phosphorus and potassium for flowering and fruiting."),
}


@st.cache_data
def data(task):
    return ml.load_data(task)


@st.cache_resource(show_spinner="Preparing the model (the first run trains it, about a minute)…")
def model(task):
    return ml.load_model(task)


def csv_download(df, filename, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode(), filename, "text/csv")


def number_inputs(spec, prefix):
    columns = st.columns(3)
    return {
        name: columns[i % 3].number_input(label, low, high, default, step, key=f"{prefix}_{name}")
        for i, (name, (label, low, high, default, step)) in enumerate(spec.items())
    }


def run_prediction(task, row):
    """Predict, record in history and keep the result across reruns."""
    top = ml.top_predictions(model(task), row)
    storage.add_history(st.session_state.user, task, row, top[0][0], round(top[0][1], 3))
    st.session_state[f"{task}_result"] = {"row": row, "top": top}


def show_ranking(task, result, spec):
    for name, low, high in ml.out_of_range(data(task), result["row"], spec):
        st.warning(f"{spec[name][0]} is outside the training data ({low:g} to {high:g}), "
                   "so treat this recommendation with caution.")
    st.caption("Model scores for the top matches (not a guarantee of field results):")
    for label, prob in result["top"]:
        st.progress(prob, text=f"{label.title()}: {prob:.0%}")


def auth_page():
    st.title("🌾 Crop & Fertilizer Recommendation")
    st.write("Log in or create an account to get recommendations and keep your history.")
    login, signup = st.tabs(["Login", "Sign Up"])
    with login, st.form("login"):
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.form_submit_button("Login", type="primary"):
            user = storage.authenticate(username.strip(), password)
            if user:
                st.session_state.user = user
                st.rerun()
            st.error("Invalid username or password.")
    with signup, st.form("signup"):
        username = st.text_input("New username", key="new_user")
        password = st.text_input("New password", type="password", key="new_pass",
                                 help=f"At least {storage.MIN_PASSWORD} characters")
        confirm = st.text_input("Confirm password", type="password", key="confirm_pass")
        if st.form_submit_button("Create account"):
            error = ("Passwords do not match." if password != confirm
                     else storage.create_user(username.strip(), password))
            if error:
                st.error(error)
            else:
                st.success("Account created. You can log in now.")


def crop_page():
    st.header("🌱 Crop Recommendation")
    row = number_inputs(CROP_INPUTS, "crop")
    if st.button("Recommend Crop", type="primary"):
        run_prediction("crop", row)

    result = st.session_state.get("crop_result")
    if not result:
        return
    best = result["top"][0][0]
    st.success(f"Recommended crop: **{best.title()}**")
    show_ranking("crop", result, CROP_INPUTS)

    st.subheader("How your conditions compare")
    choice = st.selectbox("Compare with", [label for label, _ in result["top"]],
                          format_func=str.title)
    rows = data("crop").query("label == @choice")
    table = []
    for name, (label, *_) in CROP_INPUTS.items():
        low, high = rows[name].quantile([0.05, 0.95])
        value = result["row"][name]
        status = "Below range" if value < low else "Above range" if value > high else "Within range"
        table.append({"Factor": label, "Your value": round(float(value), 2),
                      "Typical low": round(low, 2), "Typical high": round(high, 2), "Status": status})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("Typical range = middle 90% of this crop's rows in the dataset.")


def fertilizer_page():
    st.header("🧪 Fertilizer Recommendation")
    reference = data("fertilizer")
    left, right = st.columns(2)
    soil = left.selectbox("Soil type", sorted(reference["Soil Type"].unique()))
    crop = right.selectbox("Crop type", sorted(reference["Crop Type"].unique()))
    row = number_inputs(FERT_INPUTS, "fert")
    row.update({"Soil Type": soil, "Crop Type": crop})
    if st.button("Recommend Fertilizer", type="primary"):
        run_prediction("fertilizer", row)

    result = st.session_state.get("fertilizer_result")
    if not result:
        return
    best = result["top"][0][0]
    full_name, grade, description = FERTILIZERS[best]
    st.success(f"Recommended fertilizer: **{best}**")
    st.info(f"**{full_name}**, N-P-K {'-'.join(map(str, grade))}. {description}")
    show_ranking("fertilizer", result, FERT_INPUTS)


def dosage_page():
    st.header("⚖️ Dosage Calculator")
    st.write("Enter the nutrient targets from your soil test or local agronomy advice.")
    name = st.selectbox("Fertilizer", list(FERTILIZERS))
    area = st.number_input("Field area (hectares)", 0.01, 10000.0, 1.0, 0.1)
    columns = st.columns(3)
    targets = [columns[i].number_input(f"{n} target (kg/ha)", 0.0, 500.0, d, 5.0)
               for i, (n, d) in enumerate([("N", 60.0), ("P₂O₅", 40.0), ("K₂O", 20.0)])]
    grade = FERTILIZERS[name][1]
    result = ml.dosage(grade, targets, area)
    if result is None:
        st.warning(f"{name} supplies none of the nutrients you set a target for.")
        return
    product, supplied, shortfall = result
    left, right = st.columns(2)
    left.metric(f"{name} to apply", f"{product:,.1f} kg")
    right.metric("50 kg bags", f"{product / 50:,.1f}")
    st.dataframe(pd.DataFrame({
        "Nutrient": ["N", "P₂O₅", "K₂O"],
        "Needed (kg)": [round(t * area, 1) for t in targets],
        "Supplied (kg)": [round(s, 1) for s in supplied],
        "Still short (kg)": [round(s, 1) for s in shortfall],
    }), hide_index=True, width="stretch")
    st.caption("The amount is capped so no targeted nutrient is over-applied. "
               "Cover any shortfall with another fertilizer.")


def batch_page():
    st.header("📂 Batch Prediction")
    task = st.radio("Type", list(ml.TASKS), format_func=str.title, horizontal=True)
    reference = data(task)
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in ml.features(task)))
    csv_download(reference[ml.features(task)].head(5), f"{task}_template.csv", "Download sample CSV")
    upload = st.file_uploader("CSV file", type="csv", key=f"upload_{task}")
    if not upload:
        return
    try:
        clean = ml.validate_batch(task, pd.read_csv(upload), reference)
    except (ValueError, UnicodeDecodeError) as error:  # pandas parse errors are ValueErrors
        st.error(str(error))
        return
    result = ml.predict_batch(model(task), clean)
    st.success(f"{len(result)} rows processed.")
    st.dataframe(result, hide_index=True, width="stretch")
    st.bar_chart(result["recommendation"].value_counts())
    csv_download(result, f"{task}_predictions.csv", "Download results")


def history_page():
    st.header("🕘 My History")
    records = storage.get_history(st.session_state.user)
    if not records:
        st.info("No predictions yet.")
        return
    df = pd.DataFrame(records)
    kind = st.selectbox("Show", ["All", *ml.TASKS], format_func=str.title)
    if kind != "All":
        df = df[df["Type"] == kind].dropna(axis=1, how="all")
    st.dataframe(df, hide_index=True, width="stretch")
    csv_download(df, "history.csv")
    if st.checkbox("I want to delete all my history") and st.button("Delete history"):
        storage.clear_history(st.session_state.user)
        st.rerun()


def insights_page():
    st.header("📊 Models & Data")
    task = st.radio("Dataset", list(ml.TASKS), format_func=str.title, horizontal=True)
    bundle, df = model(task), data(task)
    target = ml.TASKS[task]["target"]

    st.subheader("Model comparison (5-fold cross-validation)")
    scores = pd.DataFrame(bundle["scores"])
    st.bar_chart(scores.set_index("Model")["Accuracy"], horizontal=True)
    st.dataframe(scores, hide_index=True, width="stretch")
    st.caption(f"Deployed model: {bundle['best']}. These scores describe this dataset only, "
               "not accuracy on real farms.")

    st.subheader("Feature importance")
    st.bar_chart(pd.Series(bundle["importance"]), horizontal=True)
    st.caption("How much accuracy drops when each input is shuffled.")

    st.subheader("Dataset explorer")
    st.write(f"{len(df):,} rows, {df[target].nunique()} classes")
    column = st.selectbox("Average value per class", ml.TASKS[task]["numeric"])
    st.bar_chart(df.groupby(target)[column].mean())
    with st.expander("Raw data"):
        st.dataframe(df, hide_index=True, width="stretch")


PAGES = {
    "Crop Recommendation": crop_page,
    "Fertilizer Recommendation": fertilizer_page,
    "Dosage Calculator": dosage_page,
    "Batch Prediction": batch_page,
    "My History": history_page,
    "Models & Data": insights_page,
}


def logout():
    st.session_state.clear()


if "user" not in st.session_state:
    auth_page()
else:
    st.sidebar.title("🌾 Navigation")
    st.sidebar.write(f"Signed in as **{st.session_state.user}**")
    page = st.sidebar.radio("Go to", list(PAGES))
    st.sidebar.button("Logout", on_click=logout)
    PAGES[page]()
