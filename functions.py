# functions.py
# マイク録音：streamlit-mic-recorder を利用（アップロード分岐なし・必須）
# 再生：st.audio でブラウザ再生（速度変更は現状未対応）
# 音声ファイルは再描画後も再生できるよう削除しない（辞書にパス保持）

import os
import time
from pathlib import Path
from typing import Optional

import streamlit as st

# マイク録音（未インストール時は明確に停止）
try:
    from streamlit_mic_recorder import mic_recorder
except ModuleNotFoundError:
    st.error(
        "マイク録音モジュールが見つかりません。\n\n"
        "PowerShell で以下を実行してください：\n"
        "  .\\.venv\\Scripts\\Activate.ps1\n"
        "  python -m pip install streamlit-mic-recorder==0.0.8"
    )
    st.stop()

from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain.schema import SystemMessage
from langchain.chains import ConversationChain

import constants as ct


def _ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _detect_audio_format(data: bytes) -> str:
    """超簡易判定: WAV(先頭'RIFF'), MP3(ID3 or frame sync)"""
    if len(data) >= 4 and data[:4] == b"RIFF":
        return "wav"
    if len(data) >= 3 and data[:3] == b"ID3":
        return "mp3"
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return "mp3"
    return "unknown"


# =========================
#  マイク録音（必須）
# =========================
def record_audio(audio_input_file_path: str) -> None:
    """
    ブラウザで録音 → WAV バイトをそのまま保存。
    アップロード代替は行わない（課題要件に準拠）。
    """
    _ensure_parent_dir(audio_input_file_path)

    audio = mic_recorder(
        start_prompt="発話開始",
        stop_prompt="発話終了",
        just_once=True,
        use_container_width=True,
        key="mic_recorder_main",
    )

    if audio is None:
        st.stop()

    data = audio.get("bytes") if isinstance(audio, dict) else None
    if not data:
        st.warning("録音データが取得できませんでした。もう一度お試しください。")
        st.stop()

    with open(audio_input_file_path, "wb") as f:
        f.write(data)


# =========================
#  音声→テキスト（Whisper）
# =========================
def transcribe_audio(audio_input_file_path: str):
    with open(audio_input_file_path, "rb") as audio_input_file:
        transcript = st.session_state.openai_obj.audio.transcriptions.create(
            model="whisper-1",
            file=audio_input_file,
            language="en",
        )
    # 入力ファイルは不要になったら削除
    try:
        os.remove(audio_input_file_path)
    except Exception:
        pass
    return transcript


# =========================
#  TTS 保存（WAV/MP3 自動判定）
# =========================
def save_to_wav(llm_response_audio: bytes, audio_output_file_path: str) -> None:
    fmt = _detect_audio_format(llm_response_audio)
    if fmt == "wav":
        real_path = audio_output_file_path
        mime = "audio/wav"
    else:
        base = Path(audio_output_file_path).with_suffix("")
        real_path = str(base) + ".mp3"
        mime = "audio/mpeg"

    _ensure_parent_dir(real_path)
    with open(real_path, "wb") as f:
        f.write(llm_response_audio)

    # 再生情報をセッションに保持（再描画後も参照する）
    st.session_state["_tts_audio_path"] = real_path
    st.session_state["_tts_mime"] = mime


# =========================
#  再生（st.audio）※削除しない
# =========================
def play_wav(audio_output_file_path: str, speed: float = 1.0) -> None:
    real_path = st.session_state.get("_tts_audio_path", audio_output_file_path)
    mime = st.session_state.get("_tts_mime", "audio/wav")
    try:
        with open(real_path, "rb") as f:
            st.audio(f.read(), format=mime)
    except FileNotFoundError:
        st.warning("音声ファイルが見つかりませんでした。")


# =========================
#  LLM チェーン
# =========================
def create_chain(system_template: str) -> ConversationChain:
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=system_template),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template("{input}"),
        ]
    )
    return ConversationChain(
        llm=st.session_state.llm,
        prompt=prompt,
        memory=st.session_state.memory,
    )


# =========================
#  問題生成 + 音声再生
# =========================
def create_problem_and_play_audio():
    problem = st.session_state.chain_create_problem.predict(input="")
    tts = st.session_state.openai_obj.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input=problem,
        # format="wav",  # WAV を強制したい場合は有効化
    )
    audio_output_file_path = f"{ct.AUDIO_OUTPUT_DIR}/audio_output_{int(time.time())}.wav"
    save_to_wav(tts.content, audio_output_file_path)
    play_wav(audio_output_file_path, st.session_state.get("speed", 1.0))
    return problem, tts


# =========================
#  評価生成
# =========================
def create_evaluation() -> str:
    return st.session_state.chain_evaluation.predict(input="")
