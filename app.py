import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("🎓 Student Performance Prediction")
st.write(
    "Predict whether a student will **Pass** or **Fail** (final grade G3 ≥ 10) "
    "using a tuned Gradient Boosting pipeline."
)

yn = ["yes", "no"]

with st.form("student_form"):
    st.subheader("Student & Family")
    c1, c2, c3 = st.columns(3)
    school = c1.selectbox("School", ["GP", "MS"])
    sex = c2.selectbox("Sex", ["F", "M"])
    age = c3.number_input("Age", 15, 22, 17)
    address = c1.selectbox("Address", ["U", "R"], help="U = urban, R = rural")
    famsize = c2.selectbox("Family size", ["GT3", "LE3"], help="GT3 = >3 members, LE3 = ≤3")
    Pstatus = c3.selectbox("Parents' status", ["T", "A"], help="T = together, A = apart")
    Medu = c1.slider("Mother's education (0-4)", 0, 4, 2)
    Fedu = c2.slider("Father's education (0-4)", 0, 4, 2)
    guardian = c3.selectbox("Guardian", ["mother", "father", "other"])
    Mjob = c1.selectbox("Mother's job", ["at_home", "health", "other", "services", "teacher"])
    Fjob = c2.selectbox("Father's job", ["at_home", "health", "other", "services", "teacher"])
    reason = c3.selectbox("Reason for choosing school", ["course", "home", "other", "reputation"])

    st.subheader("School & Study")
    c1, c2, c3 = st.columns(3)
    traveltime = c1.slider("Travel time (1-4)", 1, 4, 1)
    studytime = c2.slider("Weekly study time (1-4)", 1, 4, 2)
    failures = c3.slider("Past class failures", 0, 3, 0)
    schoolsup = c1.selectbox("Extra school support", yn)
    famsup = c2.selectbox("Family support", yn)
    paid = c3.selectbox("Paid extra classes", yn)
    activities = c1.selectbox("Extra-curricular activities", yn)
    nursery = c2.selectbox("Attended nursery", yn)
    higher = c3.selectbox("Wants higher education", yn)
    internet = c1.selectbox("Internet at home", yn)
    romantic = c2.selectbox("In a relationship", yn)
    absences = c3.number_input("Absences", 0, 93, 2)

    st.subheader("Lifestyle")
    c1, c2, c3 = st.columns(3)
    famrel = c1.slider("Family relationship (1-5)", 1, 5, 4)
    freetime = c2.slider("Free time (1-5)", 1, 5, 3)
    goout = c3.slider("Going out (1-5)", 1, 5, 3)
    Dalc = c1.slider("Weekday alcohol (1-5)", 1, 5, 1)
    Walc = c2.slider("Weekend alcohol (1-5)", 1, 5, 1)
    health = c3.slider("Health (1-5)", 1, 5, 3)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address,
        "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
        "Mjob": Mjob, "Fjob": Fjob, "reason": reason, "guardian": guardian,
        "traveltime": traveltime, "studytime": studytime, "failures": failures,
        "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
        "activities": activities, "nursery": nursery, "higher": higher,
        "internet": internet, "romantic": romantic, "famrel": famrel,
        "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
        "health": health, "absences": absences,
    }])
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0]
    classes = list(model.classes_)
    st.divider()
    if pred == "Pass":
        st.success(f"Prediction: **PASS** ({proba[classes.index('Pass')]:.1%} confidence)")
    else:
        st.error(f"Prediction: **FAIL** ({proba[classes.index('Fail')]:.1%} confidence)")
    st.caption(
        "Note: the model's Fail recall is about 30%, so a 'Pass' prediction "
        "does not guarantee the student is safe."
    )
