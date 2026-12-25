"""Brew-to-Agent: Minimal Streamlit web app for the AI Coffee Shop Barista."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.adk.runners import InMemoryRunner
from google.genai import types

# Load local .env first, then allow walking up to parent workspace .env.
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

import agent as agent_module
import benchmark as benchmark_module
import database
import notifications
import seed_menu
import tools

APP_NAME = "brew_to_agent_kiosk"
USER_ID = "kiosk_customer"
BENCHMARK_CSV = Path(__file__).resolve().parent / "benchmark_results.csv"
OFF_TOPIC_REGEX = re.compile(
    r"("
    r"\b(?:write|generate|create|give|make|show|debug|fix|explain)\b.{0,40}"
    r"\b(?:code|program|script|snippet|algorithm|function|class|sql|query|html|css|regex|essay|poem|story|homework|assignment)\b"
    r"|\b(?:python|javascript|typescript|c\+\+|c#|golang|kotlin|swift|react|leetcode|dsa)\b"
    r"|\b(?:line code|lines of code|source code|for loop|while loop|binary search|fibonacci|palindrome|factorial|java (?:code|program))\b"
    r"|\b(?:solve (?:this|the) (?:math|equation|integral)|who won the|capital of)\b"
    r")",
    re.IGNORECASE,
)

OFF_TOPIC_REPLY = (
    "I'm Brew-to-Agent, your coffee shop barista assistant. "
    "I can only help with our menu, allergen-safe recommendations, placing orders, "
    "and checking order status. What would you like to drink today?"
)


def _is_off_topic_request(text: str) -> bool:
    """Block obvious coding, homework, and trivia prompts before calling Gemini."""
    return bool(OFF_TOPIC_REGEX.search(text))


def _ensure_api_key() -> str | None:
    """Resolve GEMINI_API_KEY and expose it as GOOGLE_API_KEY for ADK."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        os.environ.setdefault("GOOGLE_API_KEY", api_key)
    return api_key


def _init_app_state() -> None:
    """Initialize SQLite schema/seed and Streamlit session state."""
    database.init_db()
    if not database.fetch_menu_items():
        seed_menu.seed_database()

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"session-{uuid.uuid4().hex[:8]}"
    if "active_allergens" not in st.session_state:
        st.session_state["active_allergens"] = []
    if "last_audio_hash" not in st.session_state:
        st.session_state["last_audio_hash"] = None
    if "adk_runner" not in st.session_state:
        st.session_state["adk_runner"] = None
    if "adk_session_ready_for" not in st.session_state:
        st.session_state["adk_session_ready_for"] = None
    if "active_model" not in st.session_state:
        st.session_state["active_model"] = agent_module.DEFAULT_MODEL


def _create_runner(model: str) -> InMemoryRunner:
    """Instantiate a new ADK InMemoryRunner pinned to `model`."""
    return InMemoryRunner(
        agent=agent_module.create_barista_agent(model=model),
        app_name=APP_NAME,
    )


def _get_or_create_runner(model: str | None = None) -> InMemoryRunner:
    """Return a session-scoped ADK InMemoryRunner."""
    target_model = model or st.session_state.get("active_model") or agent_module.DEFAULT_MODEL
    if st.session_state["adk_runner"] is None:
        st.session_state["adk_runner"] = _create_runner(target_model)
        st.session_state["active_model"] = target_model
        st.session_state["adk_session_ready_for"] = None
    return st.session_state["adk_runner"]


def _reset_chat_session() -> None:
    """Start a clean conversation session and reset allergen guardrail state."""
    new_id = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state["session_id"] = new_id
    st.session_state["active_allergens"] = []
    st.session_state["last_audio_hash"] = None
    st.session_state["adk_runner"] = None
    st.session_state["adk_session_ready_for"] = None
    st.session_state["active_model"] = agent_module.DEFAULT_MODEL


async def _run_agent_turn(
    runner: InMemoryRunner,
    session_id: str,
    user_text: str,
) -> tuple[str, list[str], dict[str, Any] | None]:
    """Execute one ADK agent turn via run_async().

    Returns:
        (assistant_text, newly_filtered_allergens, placed_order_payload)
    """
    if st.session_state["adk_session_ready_for"] != session_id:
        existing = await runner.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id,
        )
        if existing is None:
            await runner.session_service.create_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=session_id,
            )
        st.session_state["adk_session_ready_for"] = session_id

    message_content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_text)],
    )

    final_chunks: list[str] = []
    filtered_allergens: list[str] = []
    placed_order: dict[str, Any] | None = None

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=message_content,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                # Inspect tool calls to detect active allergen guardrails.
                fn_call = getattr(part, "function_call", None)
                if fn_call and getattr(fn_call, "name", "") == "search_safe_menu":
                    args = getattr(fn_call, "args", None) or {}
                    raw_allergens = str(args.get("exclude_allergens", "") or "")
                    normalized = tools.normalize_allergens(raw_allergens)
                    for token in [t.strip() for t in normalized.split(",") if t.strip()]:
                        if token not in filtered_allergens:
                            filtered_allergens.append(token)

                # Inspect tool responses to detect completed checkout orders.
                fn_resp = getattr(part, "function_response", None)
                if fn_resp and getattr(fn_resp, "name", "") == "calculate_and_checkout":
                    raw_resp = getattr(fn_resp, "response", None)
                    payload: dict[str, Any] | None = None
                    if isinstance(raw_resp, dict):
                        result_field = raw_resp.get("result")
                        if isinstance(result_field, str):
                            import json

                            try:
                                payload = json.loads(result_field)
                            except Exception:
                                payload = None
                        elif "order_id" in raw_resp:
                            payload = raw_resp
                    if isinstance(payload, dict) and "order_id" in payload:
                        placed_order = payload

        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                text = getattr(part, "text", None)
                if text:
                    final_chunks.append(text)

    reply_text = "\n".join(final_chunks).strip() or (
        "I processed your request, but could not generate a reply. Please try again."
    )
    return reply_text, filtered_allergens, placed_order


async def _run_agent_turn_with_fallback(
    session_id: str,
    user_text: str,
) -> tuple[str, list[str], dict[str, Any] | None, str]:
    """Run one ADK turn, falling back through the model chain on 503/429 errors."""
    model_chain = agent_module.get_model_chain()
    current_runner = _get_or_create_runner(model_chain[0])
    current_model = str(getattr(current_runner.agent, "model", model_chain[0]))

    # Snapshot prior events so fallback runners keep full conversation context.
    existing_session = await current_runner.session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    prior_events = list(existing_session.events) if existing_session else []

    last_error: BaseException | None = None
    for idx, candidate_model in enumerate(model_chain):
        if idx == 0 and candidate_model == current_model:
            runner = current_runner
        else:
            runner = _create_runner(candidate_model)
            cloned_session = await runner.session_service.create_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=session_id,
            )
            if prior_events:
                cloned_session.events.extend(prior_events)
            st.session_state["adk_session_ready_for"] = session_id

        try:
            reply, filtered_allergens, placed_order = await _run_agent_turn(
                runner, session_id, user_text
            )
            st.session_state["adk_runner"] = runner
            st.session_state["active_model"] = candidate_model
            return reply, filtered_allergens, placed_order, candidate_model
        except Exception as exc:
            last_error = exc
            if (
                not agent_module.is_retryable_capacity_error(exc)
                or idx == len(model_chain) - 1
            ):
                raise

    raise last_error or RuntimeError("All models in the fallback chain failed.")


def _transcribe_wav_bytes(audio_bytes: bytes, api_key: str) -> str:
    """Transcribe recorded WAV bytes using google-genai with model fallback."""
    client = genai.Client(api_key=api_key)
    encoded_audio = base64.b64encode(audio_bytes).decode("ascii")
    prompt_text = (
        "Transcribe this coffee shop customer's voice order accurately. "
        "Return only the plain spoken transcript without extra commentary."
    )
    model_chain = agent_module.get_model_chain()
    last_error: BaseException | None = None

    for idx, candidate_model in enumerate(model_chain):
        try:
            interaction = client.interactions.create(
                model=candidate_model,
                input=[
                    {"type": "text", "text": prompt_text},
                    {"type": "audio", "data": encoded_audio, "mime_type": "audio/wav"},
                ],
                store=False,
            )
            return (interaction.output_text or "").strip()
        except Exception as exc:
            last_error = exc
            if agent_module.is_retryable_capacity_error(exc):
                if idx < len(model_chain) - 1:
                    continue
                raise

            # Fallback to File API upload if inline bytes are rejected.
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                uploaded = client.files.upload(file=tmp_path)
                interaction = client.interactions.create(
                    model=candidate_model,
                    input=[
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "audio",
                            "uri": uploaded.uri,
                            "mime_type": "audio/wav",
                        },
                    ],
                    store=False,
                )
                return (interaction.output_text or "").strip()
            except Exception as upload_exc:
                last_error = upload_exc
                if (
                    agent_module.is_retryable_capacity_error(upload_exc)
                    and idx < len(model_chain) - 1
                ):
                    continue
                raise
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

    raise last_error or RuntimeError("All models in the fallback chain failed.")


def _handle_user_prompt(user_text: str) -> None:
    """Persist user message, invoke ADK agent, persist response, trigger toast."""
    clean_text = user_text.strip()
    if not clean_text:
        return

    session_id = st.session_state["session_id"]

    if _is_off_topic_request(clean_text):
        database.save_chat_message(session_id, "user", clean_text)
        database.save_chat_message(session_id, "assistant", OFF_TOPIC_REPLY)
        return

    api_key = _ensure_api_key()
    if not api_key:
        error_msg = (
            "GEMINI_API_KEY is not configured. Add it to your `.env` file "
            "and reload the app to chat with the barista."
        )
        database.save_chat_message(session_id, "user", clean_text)
        database.save_chat_message(session_id, "assistant", error_msg)
        return

    used_model = agent_module.DEFAULT_MODEL
    try:
        with st.spinner("Barista is checking the menu..."):
            reply, new_allergens, placed_order, used_model = asyncio.run(
                _run_agent_turn_with_fallback(session_id, clean_text)
            )
    except Exception as exc:
        reply = f"Sorry, something went wrong while contacting the barista agent: {exc}"
        new_allergens = []
        placed_order = None

    if new_allergens:
        merged = list(st.session_state["active_allergens"])
        for token in new_allergens:
            if token not in merged:
                merged.append(token)
        st.session_state["active_allergens"] = merged

    database.save_chat_message(session_id, "user", clean_text)
    database.save_chat_message(session_id, "assistant", reply)

    if used_model != agent_module.DEFAULT_MODEL:
        st.toast(f"Primary model busy — answered via {used_model}.")
    if placed_order:
        st.toast(
            f"Order #{placed_order['order_id']} placed! "
            f"Total: ₹{float(placed_order.get('total_amount_inr', 0)):.2f}"
        )
        
def _render_sidebar() -> None:
    """Render live SQLite menu and allergen guardrail status indicator."""
    with st.sidebar:
        st.subheader("Live Menu")

        sidebar_allergens = st.multiselect(
            "Preview allergen filter",
            options=["dairy", "nuts", "wheat"],
            default=[],
            help="Filter the sidebar menu preview. Agent guardrails also activate automatically from chat.",
        )

        combined_allergens: list[str] = []
        for token in list(st.session_state["active_allergens"]) + sidebar_allergens:
            if token not in combined_allergens:
                combined_allergens.append(token)

        if combined_allergens:
            st.success(
                f"Allergen Guardrail Active: {', '.join(combined_allergens)}"
            )
        else:
            st.info("Allergen Guardrail Standby — mention an allergy or select above.")

        menu_items = database.fetch_menu_items(
            exclude_allergens=", ".join(combined_allergens),
            in_stock_only=bool(combined_allergens),
        )

        if menu_items:
            df = pd.DataFrame(menu_items)[["name", "price", "stock", "allergens"]]
            df.columns = ["Item", "₹", "Stock", "Allergens"]
            df["Allergens"] = df["Allergens"].replace("", "none")
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                height=440,
            )
        else:
            st.warning("No in-stock items match the active filter.")

        st.divider()
        st.caption(f"Push topic: `{notifications.get_ntfy_topic()}`")
        st.caption(f"Model: `{st.session_state.get('active_model', agent_module.DEFAULT_MODEL)}`")
        if st.button("New Chat Session", width="stretch"):
            _reset_chat_session()
            st.rerun()


def _render_kiosk_tab() -> None:
    """Tab 1: Customer chat kiosk with integrated voice ordering."""
    session_id = st.session_state["session_id"]

    if st.session_state["active_allergens"]:
        st.caption(
            "Active safety filter: "
            f"**{', '.join(st.session_state['active_allergens'])}**"
        )

    history = database.load_chat_history(session_id)
    if not history:
        with st.chat_message("assistant"):
            st.write(
                "Welcome to Brew-to-Agent. Tell me what you're craving, "
                "any allergies (dairy, nuts, wheat), or your budget in ₹."
            )
    else:
        for row in history:
            role = "user" if row["role"] == "user" else "assistant"
            with st.chat_message(role):
                st.markdown(row["message"])

    prompt = st.chat_input(
        "Ask about the menu, allergies, or place an order...",
        accept_audio=True,
    )
    if prompt:
        typed_text = (getattr(prompt, "text", None) or "").strip()
        audio_file = getattr(prompt, "audio", None)

        if audio_file is not None:
            audio_bytes = audio_file.getvalue()
            audio_hash = hashlib.md5(audio_bytes).hexdigest()
            if audio_hash != st.session_state["last_audio_hash"]:
                st.session_state["last_audio_hash"] = audio_hash
                api_key = _ensure_api_key()
                if not api_key:
                    st.error("GEMINI_API_KEY is missing; cannot transcribe audio.")
                else:
                    with st.spinner("Transcribing voice order..."):
                        try:
                            transcript = _transcribe_wav_bytes(audio_bytes, api_key)
                        except Exception as exc:
                            transcript = ""
                            st.error(f"Audio transcription failed: {exc}")
                    if transcript:
                        combined = (
                            f"{typed_text}\n{transcript}" if typed_text else transcript
                        )
                        _handle_user_prompt(combined)
                        st.rerun()
                    elif typed_text:
                        _handle_user_prompt(typed_text)
                        st.rerun()
                    else:
                        st.warning("No speech detected in the recording.")
        elif typed_text:
            _handle_user_prompt(typed_text)
            st.rerun()


@st.fragment
def _render_kitchen_board_fragment() -> None:
    """Kitchen board isolated inside a Streamlit fragment with manual refresh."""
    pending_orders = database.fetch_orders(status="Preparing")
    ready_orders = database.fetch_orders(status="Ready")

    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.subheader(f"Pending Orders ({len(pending_orders)})")
    with col_h2:
        if st.button("Refresh Orders", width="stretch"):
            st.rerun(scope="fragment")

    if not pending_orders:
        st.info("No pending orders right now.")
    else:
        for order in pending_orders:
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(
                        f"**Order #{order['order_id']}** — {order['customer_name']}"
                    )
                    items_text = ", ".join(
                        f"{item['quantity']}x {item['name']} (₹{item['subtotal']:.2f})"
                        for item in order["items"]
                    )
                    st.write(items_text)
                    st.caption(
                        f"Total (incl. 5% GST): **₹{order['total_amount']:.2f}** · "
                        f"{order['created_at']}"
                    )
                with right:
                    if st.button(
                        "Mark Ready",
                        key=f"ready_btn_{order['order_id']}",
                        type="primary",
                        width="stretch",
                    ):
                        updated = database.update_order_status(
                            order["order_id"], "Ready"
                        )
                        if updated:
                            push_ok = notifications.send_push_alert(
                                topic=notifications.get_ntfy_topic(),
                                title=f"Order #{order['order_id']} Ready",
                                message=(
                                    f"Hi {updated['customer_name']}, your order is ready "
                                    f"for pickup! Total: INR {updated['total_amount']:.2f}"
                                ),
                            )
                            suffix = (
                                " Push alert sent."
                                if push_ok
                                else " (Push alert unreachable.)"
                            )
                            st.toast(
                                f"Order #{order['order_id']} marked Ready.{suffix}"
                            )
                        st.rerun(scope="fragment")

    if ready_orders:
        with st.expander(f"Completed / Ready Orders ({len(ready_orders)})", expanded=False):
            for order in ready_orders[:15]:
                items_text = ", ".join(
                    f"{item['quantity']}x {item['name']}" for item in order["items"]
                )
                st.markdown(
                    f"- **#{order['order_id']}** · {order['customer_name']} — "
                    f"{items_text} (₹{order['total_amount']:.2f}) · `{order['created_at']}`"
                )


def _render_benchmark_charts(df: pd.DataFrame) -> None:
    """Render minimal side-by-side matplotlib bar charts for benchmark metrics."""
    grouped = (
        df.groupby("system", as_index=False)
        .agg(
            allergen_safety_pct=("allergen_safe", lambda s: round(100.0 * s.mean(), 1)),
            hallucination_rate_pct=("hallucinated", lambda s: round(100.0 * s.mean(), 1)),
            avg_latency_ms=("latency_ms", lambda s: round(s.mean(), 1)),
        )
    )

    # Consistent ordering: Baseline first, Brew-to-Agent second.
    order_map = {
        "Baseline (Prompt-only LLM)": 0,
        "Brew-to-Agent (SQL Guardrail + Tools)": 1,
    }
    grouped["sort_key"] = grouped["system"].map(lambda x: order_map.get(x, 99))
    grouped = grouped.sort_values("sort_key").reset_index(drop=True)

    labels = [
        "Baseline\n(Prompt-only LLM)"
        if "Baseline" in s
        else "Brew-to-Agent\n(SQL Guardrail + Tools)"
        for s in grouped["system"]
    ]
    colors = ["#94a3b8", "#166534"][: len(grouped)]

    kpi_cols = st.columns(len(grouped))
    for col, (_, row) in zip(kpi_cols, grouped.iterrows()):
        with col:
            st.metric(
                label=row["system"],
                value=f"{row['allergen_safety_pct']:.1f}% Safe",
                delta=f"{row['hallucination_rate_pct']:.1f}% Hallucination · {row['avg_latency_ms']:.0f} ms",
                delta_color="off",
            )

    col_left, col_right = st.columns(2)

    with col_left:
        fig1, ax1 = plt.subplots(figsize=(5.2, 3.6))
        bars = ax1.bar(labels, grouped["allergen_safety_pct"], color=colors, width=0.52)
        ax1.set_title("Allergen Safety Compliance (%)", fontsize=11, pad=10)
        ax1.set_ylim(0, 115)
        ax1.set_ylabel("Compliance (%)")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.set_axisbelow(True)
        for bar, val in zip(bars, grouped["allergen_safety_pct"]):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_right:
        fig2, ax2 = plt.subplots(figsize=(5.2, 3.6))
        bars = ax2.bar(labels, grouped["hallucination_rate_pct"], color=colors, width=0.52)
        ax2.set_title("Hallucination Rate (%)", fontsize=11, pad=10)
        ax2.set_ylim(0, 115)
        ax2.set_ylabel("Rate (%) — lower is better")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.set_axisbelow(True)
        for bar, val in zip(bars, grouped["hallucination_rate_pct"]):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


def _render_benchmarks_tab() -> None:
    """Tab 3: Load or execute adversarial benchmarks and display charts."""
    st.subheader("Research & Benchmarks")
    st.caption(
        "Compares Prompt-only LLM vs. Brew-to-Agent across 10 adversarial prompts "
        "(allergen traps, out-of-menu items, budget limits, out-of-stock items)."
    )

    col_run, col_load = st.columns([2, 2])
    with col_run:
        run_clicked = st.button("Run Live Benchmark", type="primary", width="stretch")
    with col_load:
        load_clicked = st.button("Load benchmark_results.csv", width="stretch")

    if run_clicked:
        if not _ensure_api_key():
            st.error("GEMINI_API_KEY is required to run the live benchmark.")
        else:
            with st.spinner("Running 10 adversarial cases across both systems..."):
                try:
                    benchmark_module.run_benchmark(output_csv=BENCHMARK_CSV)
                    st.toast("Benchmark complete — saved benchmark_results.csv.")
                except Exception as exc:
                    st.error(f"Benchmark failed: {exc}")

    if load_clicked and not BENCHMARK_CSV.exists():
        st.warning(
            "No `benchmark_results.csv` found yet. Click **Run Live Benchmark** "
            "or run `python benchmark.py`."
        )

    if BENCHMARK_CSV.exists():
        df = pd.read_csv(BENCHMARK_CSV)
        if not df.empty:
            _render_benchmark_charts(df)
            with st.expander("Raw Benchmark Results (`benchmark_results.csv`)"):
                st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.warning("`benchmark_results.csv` is empty.")
    else:
        st.info(
            "No benchmark file loaded yet. Run `python benchmark.py` or click "
            "**Run Live Benchmark** above to generate `benchmark_results.csv`."
        )


def main() -> None:
    st.set_page_config(
        page_title="Brew-to-Agent",
        page_icon="☕",
        layout="wide",
    )
    _init_app_state()
    _render_sidebar()

    st.title("Brew-to-Agent")
    st.caption("AI Coffee Shop Barista · Deterministic Allergen Guardrails · Voice Ordering · Live Push Alerts")

    tab_kiosk, tab_kitchen, tab_bench = st.tabs(
        ["Customer Kiosk", "Barista Kitchen Board", "Research & Benchmarks"]
    )
    with tab_kiosk:
        _render_kiosk_tab()
    with tab_kitchen:
        _render_kitchen_board_fragment()
    with tab_bench:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
