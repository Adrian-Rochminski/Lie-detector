import streamlit as st
from utils import get_video_thumbnail
import io
import base64
import random

st.set_page_config(page_title="Lie Detector", layout="centered")

st.markdown(
    "<h1 style='text-align: center;'>Lie Detector</h1>",
    unsafe_allow_html=True
)


hide_uploader = """
    <style>
    div[data-testid="stFileUploader"] > label {
        display: none;
    }
    div[data-testid="stFileUploader"] > div {
        display: flex;
        justify-content: center;
    }
    </style>
"""
st.markdown(hide_uploader, unsafe_allow_html=True)


if "show_video" not in st.session_state:
    st.session_state["show_video"] = False
if st.session_state.get("show_video", False) and st.session_state.get("video_uploader") is None:
    st.session_state["show_video"] = False


uploaded_file = st.file_uploader(
    "Wybierz plik wideo",
    type=["mp4", "avi", "mov"],
    key="video_uploader",
    label_visibility="collapsed",
    accept_multiple_files=False,
    disabled=st.session_state.get("show_video", False)
)


st.markdown(
    "<div style='display: flex; justify-content: center; align-items: center;'>",
    unsafe_allow_html=True
)

if uploaded_file is not None:
    video_bytes = uploaded_file.read()
    st.session_state["show_video"] = True
    st.video(video_bytes)
else:
    st.markdown(
        """
        <div style='display: flex; justify-content: center; align-items: center; height: 300px;'>
            <label for="file-upload" style="
                width: 200px;
                height: 200px;
                display: flex;
                justify-content: center;
                align-items: center;
                font-size: 24px;
                border-radius: 16px;
                border: 2px dashed #888;
                background-color: #f0f0f0;
                transition: background 0.2s;
            ">
                Video
            </label>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)


if uploaded_file is not None:
    st.markdown("""
        <style>
        div.stButton {
            display: flex;
            justify-content: center;
        }
        div.stButton > button:first-child {
            width: 260px;
            height: 56px;
            font-size: 22px;
            border-radius: 12px;
            border: none;
            background-color: #3b82f6;
            color: white;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        }
        div.stButton > button:first-child:hover {
            background-color: #2563eb;
        }
        </style>
    """, unsafe_allow_html=True)

    if st.button("sprawdź, czy kłamie", key="check_btn"):
        result = random.choice(["PRAWDA", "KŁAMSTWO"])
        color = "#22c55e" if result == "PRAWDA" else "#ef4444"
        st.markdown(
            f"""
            <div style='display:flex; justify-content:center; margin-top:32px;'>
                <div style="
                    width:260px; height:56px; display:flex; justify-content:center; align-items:center;
                    font-size:28px; font-weight:bold; border-radius:12px;
                    background-color:#f4f4f5; color:{color}; border:2px solid {color};">
                    {result}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
