# -*- coding: utf-8 -*-
"""
English Conversation Practice App (Streamlit)
- Modes: Daily Conversation / Shadowing / Dictation
- Windows 11 + Python 3.11.9 + VS Code
"""

import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from langchain_openai import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory

import functions as ft
import constants as ct


# --------------------------
# ユーティリティ（モード切替時のリセット）
# --------------------------
def _clear_tts_files_in_session() -> None:
    """セッションに記録している直近のTTS音声を削除してクリーンアップ"""
    old = st.session_state.pop("_tts_audio_path", None)
    st.session_state.pop("_tts_mime", None)
    if old and os.path.exists(old):
        try:
            os.remove(old)
        except Exception:
            pass


def _reset_state_for_mode_switch() -> None:
    """
    モードを切り替えたら、画面上の履歴や内部状態をいったんリセット。
    - チャット履歴（messages）
    - 各モードのフラグ・カウンタ
    - 問題文・入力待ち状態
    - メモリ（ConversationSummaryBufferMemory）と会話チェーン
    - 直近のTTS音声ファイル
    """
    # 表示系
    st.session_state.messages = []
    st.session_state.problem = ""
    st.session_state.chat_open_flg = False
    st.session_state.start_flg = False

    # シャドーイング系
    st.session_state.shadowing_flg = False
    st.session_state.shadowing_button_flg = False
    st.session_state.shadowing_count = 0
    st.session_state.shadowing_first_flg = True
    st.session_state.shadowing_audio_input_flg = False
    st.session_state.shadowing_evaluation_first_flg = True

    # ディクテーション系
    st.session_state.dictation_flg = False
    st.session_state.dictation_button_flg = False
    st.session_state.dictation_count = 0
    st.session_state.dictation_first_flg = True
    st.session_state.dictation_chat_message = ""
    st.session_state.dictation_evaluation_first_flg = True

    # 直近の音声を掃除
    _clear_tts_files_in_session()

    # LLMメモリをリセット（会話履歴を忘れる）
    st.session_state.memory = ConversationSummaryBufferMemory(
        llm=st.session_state.llm,
        max_token_limit=1000,
        return_messages=True,
    )

    # 依存するチェーンを再生成
    st.session_state.chain_basic_conversation = ft.create_chain(
        ct.SYSTEM_TEMPLATE_BASIC_CONVERSATION
    )
    st.session_state.pop("chain_create_problem", None)
    st.session_state.pop("chain_evaluation", None)


# --------------------------
# 初期設定
# --------------------------
load_dotenv()
st.set_page_config(page_title=ct.APP_NAME)
st.markdown(f"## {ct.APP_NAME}")

# セッション初期化
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.start_flg = False
    st.session_state.pre_mode = ""  # ← 直前モード
    st.session_state.shadowing_flg = False
    st.session_state.shadowing_button_flg = False
    st.session_state.shadowing_count = 0
    st.session_state.shadowing_first_flg = True
    st.session_state.shadowing_audio_input_flg = False
    st.session_state.shadowing_evaluation_first_flg = True
    st.session_state.dictation_flg = False
    st.session_state.dictation_button_flg = False
    st.session_state.dictation_count = 0
    st.session_state.dictation_first_flg = True
    st.session_state.dictation_chat_message = ""
    st.session_state.dictation_evaluation_first_flg = True
    st.session_state.chat_open_flg = False  # ディクテーションの入力待ち状態
    st.session_state.problem = ""

    # OpenAI / LLM / Memory
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        st.warning("OPENAI_API_KEY が未設定です。.env に設定してください。")
    st.session_state.openai_obj = OpenAI(api_key=api_key)
    st.session_state.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
    st.session_state.memory = ConversationSummaryBufferMemory(
        llm=st.session_state.llm,
        max_token_limit=1000,
        return_messages=True,
    )

    # チェーン（会話用）
    st.session_state.chain_basic_conversation = ft.create_chain(
        ct.SYSTEM_TEMPLATE_BASIC_CONVERSATION
    )

# --------------------------
# 上部 UI
# --------------------------
col1, col2, col3, col4 = st.columns([2, 2, 3, 3])

with col1:
    if st.session_state.start_flg:
        st.button("開始", use_container_width=True, type="primary")
    else:
        st.session_state.start_flg = st.button("開始", use_container_width=True, type="primary")

with col2:
    st.session_state.speed = st.selectbox(
        label="再生速度",
        options=ct.PLAY_SPEED_OPTION,
        index=3,
        label_visibility="collapsed",
    )

with col3:
    # 現在モードを選択
    st.session_state.mode = st.selectbox(
        label="モード",
        options=[ct.MODE_1, ct.MODE_2, ct.MODE_3],
        label_visibility="collapsed",
    )

    # ★ モード変更検知 → 状態リセット ★
    if st.session_state.mode != st.session_state.pre_mode:
        _reset_state_for_mode_switch()

    # 直前モードを更新
    st.session_state.pre_mode = st.session_state.mode

with col4:
    st.session_state.englv = st.selectbox(
        label="英語レベル",
        options=ct.ENGLISH_LEVEL_OPTION,
        label_visibility="collapsed",
    )

with st.chat_message("assistant", avatar=ct.AI_ICON_PATH):
    st.markdown("こちらは生成AIによる音声英会話の練習アプリです。何度も繰り返し練習し、英語力をアップさせましょう。")
    st.markdown("**【操作説明】**")
    st.success(
        """
- モードと再生速度を選択し、「開始」ボタンでスタート。
- モードは「日常英会話」「シャドーイング」「ディクテーション」から選択。
- マイクはブラウザの許可をONにしてください。
        """
    )
st.divider()

# --------------------------
# 既存メッセージ表示（リセット後は空になる）
# --------------------------
for message in st.session_state.messages:
    if message["role"] == "assistant":
        with st.chat_message(message["role"], avatar=ct.AI_ICON_PATH):
            st.markdown(message["content"])
    elif message["role"] == "user":
        with st.chat_message(message["role"], avatar=ct.USER_ICON_PATH):
            st.markdown(message["content"])
    else:
        st.divider()

# モード実行ボタン（必要時）
if st.session_state.shadowing_flg:
    st.session_state.shadowing_button_flg = st.button("シャドーイング開始")
if st.session_state.dictation_flg:
    st.session_state.dictation_button_flg = st.button("ディクテーション開始")

# --------------------------
# ディクテーション：入力待ち時は音声を必ず再表示
# --------------------------
if st.session_state.chat_open_flg:
    st.info("AIが読み上げた音声を、画面下部のチャット欄からそのまま入力・送信してください。")

    audio_path = st.session_state.get("_tts_audio_path")
    mime = st.session_state.get("_tts_mime", "audio/mpeg")
    if audio_path and os.path.exists(audio_path):
        with open(audio_path, "rb") as f:
            st.audio(f.read(), format=mime)
    else:
        st.warning("音声データが見つかりませんでした。もう一度「開始」を押してください。")

# ディクテーション用のチャット入力欄
st.session_state.dictation_chat_message = st.chat_input("※「ディクテーション」選択時以外は送信不可")

if st.session_state.dictation_chat_message and not st.session_state.chat_open_flg:
    st.stop()

# --------------------------
# メイン処理（開始ボタン押下時）
# --------------------------
if st.session_state.start_flg:

    # ===== ディクテーション =====
    if st.session_state.mode == ct.MODE_3 and (
        st.session_state.dictation_button_flg
        or st.session_state.dictation_count == 0
        or st.session_state.dictation_chat_message
    ):
        if st.session_state.dictation_first_flg:
            st.session_state.chain_create_problem = ft.create_chain(ct.SYSTEM_TEMPLATE_CREATE_PROBLEM)
            st.session_state.dictation_first_flg = False

        # 問題文の読み上げ（初回/ボタン押下時）
        if not st.session_state.chat_open_flg:
            # 古い音声を掃除（任意）
            _clear_tts_files_in_session()

            with st.spinner("問題文生成中..."):
                st.session_state.problem, _tts = ft.create_problem_and_play_audio()

            st.session_state.chat_open_flg = True
            st.session_state.dictation_flg = False
            st.rerun()

        # ユーザーがテキストを送った時の評価フェーズ
        else:
            if not st.session_state.dictation_chat_message:
                st.stop()

            with st.chat_message("assistant", avatar=ct.AI_ICON_PATH):
                st.markdown(st.session_state.problem)
            with st.chat_message("user", avatar=ct.USER_ICON_PATH):
                st.markdown(st.session_state.dictation_chat_message)

            st.session_state.messages.append({"role": "assistant", "content": st.session_state.problem})
            st.session_state.messages.append({"role": "user", "content": st.session_state.dictation_chat_message})

            with st.spinner("評価結果の生成中..."):
                system_template = ct.SYSTEM_TEMPLATE_EVALUATION.format(
                    llm_text=st.session_state.problem,
                    user_text=st.session_state.dictation_chat_message,
                )
                st.session_state.chain_evaluation = ft.create_chain(system_template)
                llm_response_evaluation = ft.create_evaluation()

            with st.chat_message("assistant", avatar=ct.AI_ICON_PATH):
                st.markdown(llm_response_evaluation)
            st.session_state.messages.append({"role": "assistant", "content": llm_response_evaluation})
            st.session_state.messages.append({"role": "other"})

            st.session_state.dictation_flg = True
            st.session_state.dictation_chat_message = ""
            st.session_state.dictation_count += 1
            st.session_state.chat_open_flg = False

            st.rerun()

    # ===== 日常英会話 =====
    if st.session_state.mode == ct.MODE_1:
        # 録音
        audio_input_file_path = f"{ct.AUDIO_INPUT_DIR}/audio_input_{int(time.time())}.wav"
        ft.record_audio(audio_input_file_path)

        # 文字起こし
        with st.spinner("音声入力をテキストに変換中..."):
            transcript = ft.transcribe_audio(audio_input_file_path)
            audio_input_text = transcript.text

        with st.chat_message("user", avatar=ct.USER_ICON_PATH):
            st.markdown(audio_input_text)

        with st.spinner("回答の音声読み上げ準備中..."):
            # LLM応答
            llm_response = st.session_state.chain_basic_conversation.predict(input=audio_input_text)

            # TTS
            tts = st.session_state.openai_obj.audio.speech.create(
                model="tts-1",
                voice="alloy",
                input=llm_response,
            )

            # 再生
            audio_output_file_path = f"{ct.AUDIO_OUTPUT_DIR}/audio_output_{int(time.time())}.wav"
            ft.save_to_wav(tts.content, audio_output_file_path)
            ft.play_wav(audio_output_file_path, st.session_state.speed)

        with st.chat_message("assistant", avatar=ct.AI_ICON_PATH):
            st.markdown(llm_response)

        st.session_state.messages.append({"role": "user", "content": audio_input_text})
        st.session_state.messages.append({"role": "assistant", "content": llm_response})

    # ===== シャドーイング =====
    if st.session_state.mode == ct.MODE_2 and (
        st.session_state.shadowing_button_flg
        or st.session_state.shadowing_count == 0
        or st.session_state.shadowing_audio_input_flg
    ):
        if st.session_state.shadowing_first_flg:
            st.session_state.chain_create_problem = ft.create_chain(ct.SYSTEM_TEMPLATE_CREATE_PROBLEM)
            st.session_state.shadowing_first_flg = False

        if not st.session_state.shadowing_audio_input_flg:
            with st.spinner("問題文生成中..."):
                st.session_state.problem, _tts = ft.create_problem_and_play_audio()

        # 録音
        st.session_state.shadowing_audio_input_flg = True
        audio_input_file_path = f"{ct.AUDIO_INPUT_DIR}/audio_input_{int(time.time())}.wav"
        ft.record_audio(audio_input_file_path)
        st.session_state.shadowing_audio_input_flg = False

        # 文字起こし
        with st.spinner("音声入力をテキストに変換中..."):
            transcript = ft.transcribe_audio(audio_input_file_path)
            audio_input_text = transcript.text

        with st.chat_message("assistant", avatar=ct.AI_ICON_PATH):
            st.markdown(st.session_state.problem)
        with st.chat_message("user", avatar=ct.USER_ICON_PATH):
            st.markdown(audio_input_text)

        st.session_state.messages.append({"role": "assistant", "content": st.session_state.problem})
        st.session_state.messages.append({"role": "user", "content": audio_input_text})

        with st.spinner("評価結果の生成中..."):
            if st.session_state.shadowing_evaluation_first_flg:
                system_template = ct.SYSTEM_TEMPLATE_EVALUATION.format(
                    llm_text=st.session_state.problem,
                    user_text=audio_input_text,
                )
                st.session_state.chain_evaluation = ft.create_chain(system_template)
                st.session_state.shadowing_evaluation_first_flg = False

            llm_response_evaluation = ft.create_evaluation()

        with st.chat_message("assistant", avatar=ct.AI_ICON_PATH):
            st.markdown(llm_response_evaluation)
        st.session_state.messages.append({"role": "assistant", "content": llm_response_evaluation})
        st.session_state.messages.append({"role": "other"})

        st.session_state.shadowing_flg = True
        st.session_state.shadowing_count += 1
        st.rerun()
