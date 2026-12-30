import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Dự đoán xếp loại học sinh", page_icon="🎓", layout="centered")

FEATURES = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
]

@st.cache_data
def load_data():
    df = pd.read_csv("Student_performance_data _.csv")
    df = df.drop(["StudentID", "GPA"], axis=1, errors="ignore")
    return df

@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df[FEATURES]
    y = df["GradeClass"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GaussianNB()
    model.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_s))
    return model, scaler, acc

df = load_data()
model, scaler, acc = train_model(df)

st.title("🎓 Dự đoán xếp loại học sinh")
st.caption(f"Mô hình Naive Bayes, độ chính xác trên tập test: {acc * 100:.1f}%")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Tuổi", 15, 18, 17)
    gender = st.selectbox("Giới tính", ["Nam", "Nữ"])
    ethnicity_list = ["Da trắng", "Người Mỹ gốc Phi", "Châu Á", "Khác"]
    ethnicity = st.selectbox("Dân tộc", ethnicity_list, index=3)
    education_list = [
        "Không có",
        "THPT",
        "Cao đẳng / học dở đại học",
        "Cử nhân",
        "Sau đại học",
    ]
    education = st.selectbox("Học vấn phụ huynh", education_list, index=4)
    support_list = ["Không", "Thấp", "Vừa", "Cao", "Rất cao"]
    support = st.select_slider("Phụ huynh hỗ trợ", support_list, value="Rất cao")

with col2:
    study_time = st.slider("Giờ tự học mỗi tuần", 0.0, 20.0, 20.0, 0.5)
    absences = st.slider("Số buổi vắng", 0, 29, 0)
    tutoring = st.checkbox("Học thêm", value=True)
    extra = st.checkbox("Hoạt động ngoại khóa")
    sports = st.checkbox("Thể thao")
    music = st.checkbox("Âm nhạc")
    volunteer = st.checkbox("Tình nguyện")

if st.button("Dự đoán", type="primary"):
    student = pd.DataFrame(
        [
            {
                "Age": age,
                "Gender": ["Nam", "Nữ"].index(gender),
                "Ethnicity": ethnicity_list.index(ethnicity),
                "ParentalEducation": education_list.index(education),
                "StudyTimeWeekly": study_time,
                "Absences": absences,
                "Tutoring": int(tutoring),
                "ParentalSupport": support_list.index(support),
                "Extracurricular": int(extra),
                "Sports": int(sports),
                "Music": int(music),
                "Volunteering": int(volunteer),
            }
        ]
    )
    pred = int(model.predict(scaler.transform(student[FEATURES]))[0])
    labels = {0: "A", 1: "B", 2: "C", 3: "D", 4: "F"}
    st.success(f"Xếp loại dự đoán: **{labels.get(pred, pred)}**")
