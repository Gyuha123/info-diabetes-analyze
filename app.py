import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. 페이지 설정 및 제목 ---
st.set_page_config(page_title="당뇨병 예측 시스템", page_icon="🏥")

st.title("🏥 당뇨병 발병 여부 예측 시스템")
st.write("환자의 건강 수치를 입력하면 인공지능이 당뇨 여부를 예측합니다.")

# --- 2. 모델 및 스케일러 불러오기 ---
# 주의: 파일 경로가 코랩과 다를 수 있으니 app.py와 같은 폴더에 파일을 두세요.
@st.cache_resource # 모델을 한 번만 불러오도록 캐싱
def load_assets():
    try:
        model = joblib.load("diabetes_rf_model.pkl")
        scaler = joblib.load("diabetes_scaler(init).pkl")
        return model, scaler
    except:
        st.error("모델 파일(.pkl)을 찾을 수 없습니다. 경로를 확인해주세요.")
        return None, None

model, scaler = load_assets()

# --- 3. 사용자 입력 화면 (사이드바 또는 메인) ---
st.sidebar.header("환자 수치 입력")

def get_user_input():
    preg = st.sidebar.number_input("임신 횟수", min_value=0, max_value=20, value=0)
    glucose = st.sidebar.number_input("혈당 (Glucose)", min_value=0, max_value=300, value=120)
    bp = st.sidebar.number_input("혈압 (Blood Pressure)", min_value=0, max_value=200, value=70)
    skin = st.sidebar.number_input("피부 두께 (Skin Thickness)", min_value=0, max_value=100, value=20)
    insulin = st.sidebar.number_input("인슐린 (Insulin)", min_value=0, max_value=900, value=80)
    bmi = st.sidebar.number_input("체질량지수 (BMI)", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.sidebar.number_input("당뇨 내력 비중 (DPF)", min_value=0.0, max_value=3.0, value=0.5)
    age = st.sidebar.number_input("나이", min_value=1, max_value=120, value=30)
    
    # 입력 데이터를 데이터프레임으로 변환
    features = pd.DataFrame([[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
                            columns=['임신횟수', '혈당', '혈압', '피부두께', '인슐린', '체질량지수', '당뇨내력비중', '나이'])
    return features

input_df = get_user_input()

# --- 4. 예측 수행 ---
if model is not None:
    st.subheader("입력된 환자 정보")
    st.table(input_df) # 사용자가 입력한 값 표로 보여주기

    if st.button("진단 시작"):
        # 예측 (랜덤포레스트는 원본 데이터를 사용하도록 학습되었으므로 input_df 그대로 전달)
        # 만약 다른 모델이라면 scaler.transform(input_df) 과정을 거쳐야 합니다.
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)

        # 결과 출력
        st.subheader("진단 결과")
        
        if prediction[0] == 1:
            st.error(f"⚠️ 진단 결과: **당뇨 위험**군입니다.")
        else:
            st.success(f"✅ 진단 결과: **정상**입니다.")
            
        # 확률 시각화
        st.write(f"인공지능 분석 확률: **{prediction_proba[0][1]*100:.1f}%** (당뇨 가능성)")
        st.progress(float(prediction_proba[0][1]))

else:
    st.warning("예측을 시작하려면 모델 파일이 필요합니다.")