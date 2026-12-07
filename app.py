"""NEXUS Knowledge Retrieval Platform."""

from pathlib import Path

import streamlit as st

from src.document_loader import extract_text
from src.orchestrator import OrchestrationResponse, orchestrate_query
from src.retrieval_agent import RetrievalResponse
from src.text_chunker import split_text
from src.vector_store import (
    MODEL_NAME,
    add_chunks,
    clear_knowledge_base,
    get_knowledge_base_overview,
)


st.set_page_config(
    page_title="NEXUS | Knowledge Retrieval Platform",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVIGATION = (
    ("Knowledge Library", ":material/library_books:"),
    ("Intelligence", ":material/query_stats:"),
    ("Settings", ":material/settings:"),
)


def _render_styles() -> None:
    collapsed = st.session_state.get("sidebar_collapsed", False)
    sidebar_width = "4.8rem" if collapsed else "17rem"
    collapsed_search = ".st-key-history_search {display: none !important;}" if collapsed else ""
    mobile_main_offset = (
        f"""
        main.stMain {{
            left: {sidebar_width} !important;
            right: auto !important;
            width: calc(100% - {sidebar_width}) !important;
        }}
        """
        if collapsed
        else ""
    )
    st.markdown(
        f"""
        <style>
        :root {{
            --nexus-bg: #f7f8fa;
            --nexus-sidebar: #101114;
            --nexus-surface: #ffffff;
            --nexus-raised: #fbfcfe;
            --nexus-border: #e4e9ef;
            --nexus-text: #202b38;
            --nexus-muted: #667085;
            --nexus-sidebar-text: #f4f6f8;
            --nexus-sidebar-muted: #9299a3;
            --nexus-blue: #3985d6;
            --nexus-blue-soft: #eaf3fe;
            --nexus-coral: #d98670;
            --nexus-green: #24835b;
            --nexus-amber: #b97512;
            --nexus-red: #c74742;
            --nexus-lavender: #786bb0;
            --nexus-font: Inter, "Segoe UI", Arial, sans-serif;
        }}
        body,
        [data-testid="stAppViewContainer"] {{
            font-family: var(--nexus-font);
            background: var(--nexus-bg);
            color: var(--nexus-text);
        }}
        section[data-testid="stSidebar"] {{
            width: {sidebar_width} !important;
            min-width: {sidebar_width} !important;
            border-right: 1px solid var(--nexus-border);
            background: var(--nexus-sidebar);
        }}
        section[data-testid="stSidebar"] > div {{
            width: {sidebar_width} !important;
            background: var(--nexus-sidebar);
        }}
        section[data-testid="stSidebar"] {{
            font-family: var(--nexus-font);
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
            font-family: var(--nexus-font);
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding: 1rem 0.7rem 1rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
            color: var(--nexus-sidebar-text);
        }}
        section[data-testid="stSidebar"] [data-testid="stButton"] button {{
            font-family: var(--nexus-font);
            font-size: 0.97rem;
            line-height: 1.35;
        }}
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
            color: var(--nexus-sidebar-muted);
            font-size: 0.82rem;
        }}
        section[data-testid="stSidebar"] input {{
            color: var(--nexus-sidebar-text);
            background: #11151b;
            border-color: #242a33;
            border-radius: 0.65rem;
            font-family: var(--nexus-font);
            font-size: 0.95rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="input"] {{
            border-color: #2a2d33;
            background: #111318;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: #282b31;
            opacity: 0.9;
        }}
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"],
        button[data-testid="stSidebarCollapseButton"],
        button[data-testid="stSidebarExpandButton"] {{
            display: none !important;
        }}
        {collapsed_search}
        main.stMain > div[data-testid="stMainBlockContainer"] {{
            max-width: 62rem;
            padding-top: 1rem;
            padding-bottom: 5rem;
        }}
        main.stMain [data-testid="stMarkdownContainer"],
        main.stMain [data-testid="stCaptionContainer"],
        main.stMain [data-testid="stChatMessage"],
        main.stMain [data-testid="stButton"] button {{
            font-family: var(--nexus-font);
        }}
        main.stMain h1,
        main.stMain h2,
        main.stMain h3,
        main.stMain h4,
        main.stMain h5,
        main.stMain h6 {{
            color: var(--nexus-text);
            font-family: var(--nexus-font);
            letter-spacing: -0.025em;
            line-height: 1.25;
        }}
        h1 {{ font-weight: 650; }}
        main.stMain [data-testid="stMarkdownContainer"] p {{
            font-size: 1rem;
            line-height: 1.6;
            margin-bottom: 0.65rem;
        }}
        main.stMain [data-testid="stMarkdownContainer"] p,
        main.stMain [data-testid="stCaptionContainer"] {{
            color: var(--nexus-muted);
        }}
        main.stMain [data-testid="stCaptionContainer"] {{
            font-size: 0.86rem;
            line-height: 1.5;
        }}
        main.stMain [data-testid="stMarkdownContainer"] strong {{
            color: var(--nexus-text);
        }}
        main.stMain [data-testid="stMarkdownContainer"] p.nexus-page-eyebrow {{
            margin: 0 0 0.2rem;
            color: var(--eyebrow-accent, var(--nexus-aqua));
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
        }}
        [data-testid="stCaptionContainer"], small {{
            color: var(--nexus-muted);
        }}
        main.stMain [data-testid="stMarkdownContainer"] ul,
        main.stMain [data-testid="stMarkdownContainer"] ol {{
            margin-top: 0.45rem;
            margin-bottom: 0.85rem;
            padding-left: 1.5rem;
        }}
        main.stMain [data-testid="stMarkdownContainer"] li {{
            padding-left: 0.15rem;
            margin-bottom: 0.35rem;
            line-height: 1.65;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] > div {{
            border-color: var(--nexus-border) !important;
            border-radius: 0.82rem;
            background: var(--nexus-surface);
            box-shadow: 0 2px 10px rgba(27, 49, 74, 0.035);
        }}
        div[data-testid="stButton"] > button {{
            border-radius: 0.68rem;
            transition: background-color 140ms ease, border-color 140ms ease;
        }}
        div[data-testid="stButton"] > button:hover {{
            border-color: #a9c8ea;
        }}
        main.stMain div[data-testid="stButton"] > button {{
            color: var(--nexus-text);
            background: #ffffff;
            border-color: var(--nexus-border);
        }}
        main.stMain div[data-testid="stButton"] > button[kind="primary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {{
            color: #ffffff;
            background: var(--nexus-blue);
            border-color: var(--nexus-blue);
            font-weight: 650;
        }}
        div[class*="st-key-open_chat_"] button[kind="secondary"],
        div[class*="st-key-navigate_"] button[kind="secondary"] {{
            color: #eaf3fe;
            background: rgba(57, 133, 214, 0.2);
            border-color: rgba(91, 157, 224, 0.32);
            border-left: 3px solid var(--nexus-blue);
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="tertiary"] {{
            color: var(--nexus-sidebar-text);
            background: transparent;
            border-color: transparent;
            justify-content: flex-start;
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="tertiary"]:hover {{
            background: #171b22;
            border-color: #242a33;
        }}
        .st-key-new_chat button {{
            min-height: 2.45rem;
            box-shadow: none;
        }}
        .st-key-chat_suggestion_card_0 button {{
            border-left: 3px solid var(--nexus-coral);
        }}
        .st-key-chat_suggestion_card_1 button {{
            border-left: 3px solid var(--nexus-blue);
        }}
        .st-key-chat_suggestion_card_2 button {{
            border-left: 3px solid var(--nexus-lavender);
        }}
        .st-key-chat_welcome {{
            box-sizing: border-box;
            width: 100%;
            max-width: 48rem;
            min-height: min(62vh, 34rem);
            margin: clamp(1rem, 3vh, 2rem) auto 1rem;
            padding: clamp(1.25rem, 3vh, 2rem);
            border: 1px solid #e8edf3;
            border-radius: 1.1rem;
            background: #ffffff;
            box-shadow: 0 6px 24px rgba(25, 46, 74, 0.045);
            text-align: center;
            justify-content: center;
        }}
        .st-key-welcome_mark {{
            display: flex;
            width: 2.8rem;
            height: 2.8rem;
            margin: 0 auto 0.4rem;
            align-items: center;
            justify-content: center;
            border-radius: 0.9rem;
            background: #eaf3fe;
            color: var(--nexus-blue);
        }}
        .st-key-welcome_mark [data-testid="stMarkdownContainer"] p {{
            margin: 0;
            color: var(--nexus-blue);
            font-size: 1.45rem;
            line-height: 1;
        }}
        .st-key-chat_welcome h2 {{
            line-height: 1.25;
        }}
        .st-key-chat_welcome [data-testid="stCaptionContainer"] {{
            color: var(--nexus-muted);
            font-size: 0.9rem;
        }}
        [data-testid="stChatInput"] {{
            border: 1px solid #dce3eb;
            border-radius: 0.9rem;
            background: #ffffff;
            box-shadow: 0 4px 16px rgba(31, 51, 72, 0.065);
        }}
        [data-testid="stChatInput"] textarea {{
            color: var(--nexus-text);
            font-family: var(--nexus-font);
            font-size: 1.03rem;
            line-height: 1.5;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            font-size: 1rem;
        }}
        [data-testid="stChatInput"]:focus-within {{
            border-color: var(--nexus-blue);
            box-shadow: 0 0 0 2px rgba(57, 133, 214, 0.13);
        }}
        [data-testid="stChatMessage"] {{
            padding: 0.85rem 0;
            font-family: var(--nexus-font);
            line-height: 1.7;
            color: var(--nexus-text);
        }}
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {{
            margin: 0 0 0.9rem;
            font-size: 1.09rem;
            line-height: 1.7;
            color: var(--nexus-text);
        }}
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {{
            margin: 1.15rem 0 0.55rem;
            line-height: 1.3;
        }}
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {{
            margin: 0.35rem 0 1rem;
            padding-left: 1.5rem;
        }}
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {{
            margin-bottom: 0.35rem;
            font-size: 1.06rem;
            line-height: 1.7;
        }}
        main.stMain [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {{
            color: var(--nexus-text);
            margin: 0 0 0.9rem;
            font-size: 1.09rem;
            line-height: 1.7;
        }}
        [class*="st-key-user_message_"] {{
            align-items: flex-end;
        }}
        [class*="st-key-user_message_"] [data-testid="stChatMessage"] {{
            max-width: min(82%, 42rem);
            margin-left: auto;
            padding: 0.72rem 1rem;
            border: 1px solid #d9e9fa;
            border-radius: 1rem 1rem 0.25rem 1rem;
            background: var(--nexus-blue-soft);
        }}
        main.stMain [class*="st-key-user_message_"] [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {{
            margin-bottom: 0;
            font-size: 1.03rem;
            line-height: 1.6;
        }}
        [data-testid="stExpander"] {{
            border-color: var(--nexus-border);
            border-radius: 0.72rem;
            background: #ffffff;
        }}
        main.stMain [data-testid="stExpander"] summary {{
            font-size: 0.93rem;
            line-height: 1.45;
        }}
        main.stMain [data-testid="stExpander"] [data-testid="stCaptionContainer"] {{
            font-size: 0.82rem;
            line-height: 1.5;
        }}
        main.stMain [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {{
            font-size: 0.96rem;
            line-height: 1.65;
        }}
        [data-testid="stFileUploader"] section {{
            border-color: #b8d2ed;
            border-radius: 0.78rem;
            background: #f7fbff;
        }}
        [data-testid="stMetric"] {{
            border-color: var(--nexus-border);
            border-radius: 0.78rem;
            background: #ffffff;
        }}
        [data-testid="stChatInput"] button {{
            border-radius: 0.65rem;
        }}
        [data-testid="stChatInput"] button:disabled {{
            color: #9aa5b1;
            background: #edf1f5;
        }}
        @media (max-width: 700px) {{
            section[data-testid="stSidebar"] {{
                transform: translateX(0) !important;
            }}
            button[data-testid="stExpandSidebarButton"] {{
                display: none !important;
            }}
            {mobile_main_offset}
            main.stMain > div[data-testid="stMainBlockContainer"] {{
                padding: 0.9rem 0.85rem 5rem;
            }}
            .st-key-chat_welcome {{
                min-height: auto;
                margin: 0.75rem auto;
                padding: 1.15rem 0.9rem;
            }}
            main.stMain [data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap;
            }}
            main.stMain [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}
            [class*="st-key-user_message_"] [data-testid="stChatMessage"] {{
                max-width: 94%;
            }}
        }}
        @media (min-width: 701px) and (max-height: 760px) {{
            .st-key-chat_welcome {{
                min-height: min(50vh, 26rem);
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_brand() -> None:
    if st.session_state["sidebar_collapsed"]:
        st.markdown("### :material/hub:")
    else:
        st.markdown("**:material/hub: NEXUS**")
        st.caption("AI KNOWLEDGE WORKSPACE")


def _run_retrieval(query: str) -> bool:
    if not query.strip():
        st.warning("Enter a question to search your knowledge base.")
        return False

    with st.spinner("Searching indexed knowledge..."):
        try:
            response = orchestrate_query(
                query.strip(),
                top_k=st.session_state["top_k"],
                min_relevance_score=st.session_state["min_relevance_score"],
            )
        except Exception:
            st.error("The knowledge workflow could not be completed.")
            return False

    st.session_state["last_orchestration_response"] = response
    st.session_state["last_retrieval_response"] = response.retrieval_response
    st.session_state["last_query"] = query.strip()
    st.session_state["last_activity"] = response.message
    return True


def _start_new_chat() -> dict:
    conversation_id = st.session_state["next_conversation_id"]
    st.session_state["next_conversation_id"] = conversation_id + 1
    conversation = {
        "id": conversation_id,
        "title": "New chat",
        "turns": [],
    }
    conversations = list(st.session_state["conversations"])
    conversations.append(conversation)
    st.session_state["conversations"] = conversations
    st.session_state["active_conversation_id"] = conversation_id
    st.session_state["active_view"] = "Chat"
    return conversation


def _active_conversation() -> dict | None:
    active_id = st.session_state.get("active_conversation_id")
    return next(
        (
            conversation
            for conversation in st.session_state["conversations"]
            if conversation["id"] == active_id
        ),
        None,
    )


def _activate_conversation(conversation_id: int) -> None:
    conversation = next(
        conversation
        for conversation in st.session_state["conversations"]
        if conversation["id"] == conversation_id
    )
    st.session_state["active_conversation_id"] = conversation_id
    st.session_state["active_view"] = "Chat"
    if conversation["turns"]:
        latest = conversation["turns"][-1]
        response = latest["response"]
        st.session_state["last_query"] = latest["query"]
        st.session_state["last_orchestration_response"] = response
        st.session_state["last_retrieval_response"] = (
            response.retrieval_response if response is not None else None
        )
    else:
        st.session_state["last_query"] = None
        st.session_state["last_orchestration_response"] = None
        st.session_state["last_retrieval_response"] = None


def _submit_chat_query(query: str) -> None:
    query = query.strip()
    if not query:
        return

    conversation = _active_conversation() or _start_new_chat()
    turn = {"query": query, "response": None, "error": None}
    conversation["turns"].append(turn)
    if conversation["title"] == "New chat":
        conversation["title"] = query[:48] + ("..." if len(query) > 48 else "")

    if _run_retrieval(query):
        turn["response"] = st.session_state["last_orchestration_response"]
    else:
        turn["error"] = "The knowledge workflow could not be completed."

    st.session_state["conversations"] = list(st.session_state["conversations"])


def _save_setting(key: str) -> None:
    st.session_state[f"saved_{key}"] = st.session_state[key]


def _render_sidebar(overview: list[dict]) -> str:
    total_chunks = sum(document["chunk_count"] for document in overview)
    with st.sidebar:
        collapsed = st.session_state["sidebar_collapsed"]
        if collapsed:
            _render_brand()
            if st.button(
                " ",
                icon=":material/left_panel_open:",
                help="Expand navigation",
                type="tertiary",
                key="sidebar_toggle",
                width="content",
            ):
                st.session_state["sidebar_collapsed"] = False
                st.rerun()
        else:
            with st.container(horizontal=True, vertical_alignment="center"):
                with st.container():
                    _render_brand()
                if st.button(
                    " ",
                    icon=":material/left_panel_close:",
                    help="Collapse to icon rail",
                    type="tertiary",
                    key="sidebar_toggle",
                    width="content",
                ):
                    st.session_state["sidebar_collapsed"] = True
                    st.rerun()

        if st.button(
            " " if collapsed else "New chat",
            icon=":material/add_comment:",
            help="Start a new chat",
            type="primary",
            width="stretch",
            key="new_chat",
        ):
            _start_new_chat()
            st.rerun()

        collapsed = st.session_state["sidebar_collapsed"]
        if not collapsed:
            st.caption("RECENT CONVERSATIONS")
        history_query = st.text_input(
            "Search conversations",
            placeholder="Search history...",
            key="history_search",
            label_visibility="collapsed",
        ).strip().casefold()
        conversations = st.session_state["conversations"]
        visible_conversations = [
            conversation
            for conversation in reversed(conversations)
            if not history_query
            or history_query in conversation["title"].casefold()
            or any(
                history_query in turn["query"].casefold()
                for turn in conversation["turns"]
            )
        ]
        if visible_conversations:
            for conversation in visible_conversations:
                if st.button(
                    conversation["title"] if not collapsed else " ",
                    icon=":material/chat_bubble_outline:",
                    help=conversation["title"],
                    type=(
                        "secondary"
                        if conversation["id"]
                        == st.session_state.get("active_conversation_id")
                        else "tertiary"
                    ),
                    width="stretch",
                    key=f"open_chat_{conversation['id']}",
                ):
                    _activate_conversation(conversation["id"])
                    st.rerun()
        elif conversations and not collapsed:
            st.caption("No matching conversations.")
        elif not conversations and not collapsed:
            st.caption("Your conversations will appear here.")

        if not collapsed:
            st.caption("WORKSPACE")
        for label, icon in NAVIGATION:
            if st.button(
                label if not collapsed else " ",
                icon=icon,
                help=label,
                type=(
                    "secondary"
                    if st.session_state["active_view"] == label
                    else "tertiary"
                ),
                width="stretch",
                key=f"navigate_{label.lower().replace(' ', '_')}",
            ):
                st.session_state["active_view"] = label
                st.rerun()

        st.divider()
        if collapsed:
            st.button(
                " ",
                icon=":material/database:",
                help=f"Local knowledge base · {len(overview)} documents · {total_chunks} chunks",
                type="tertiary",
                key="knowledge_base_status",
                width="stretch",
            )
        else:
            st.caption("LOCAL KNOWLEDGE BASE")
            st.markdown(
                f"**{len(overview)}** documents · **{total_chunks}** chunks"
            )
            st.badge(
                "Local storage",
                icon=":material/database:",
                color="green",
            )
    return st.session_state["active_view"]


def _render_page_heading(title: str, description: str) -> None:
    page_accent = {
        "Knowledge Library": "var(--nexus-coral)",
        "Intelligence": "var(--nexus-blue)",
        "Settings": "var(--nexus-lavender)",
    }.get(title, "var(--nexus-aqua)")
    st.markdown(
        f'<p class="nexus-page-eyebrow" style="--eyebrow-accent: {page_accent}">'
        f"WORKSPACE / {title.upper()}</p>",
        unsafe_allow_html=True,
    )
    st.header(title)
    st.caption(description)


def _render_chat_response(response: OrchestrationResponse | None, error: str | None) -> None:
    if error is not None:
        st.error(error)
        return
    if response is None:
        st.error("No response was returned by the knowledge workflow.")
        return

    generation = response.response_generation
    if response.processing_status == "clarification_required":
        st.info(response.message, title="Clarification needed")
        return
    if response.error_info is not None and generation is None:
        st.error(response.message)
        st.caption(response.error_info.message)
        return
    if generation is None:
        st.warning(response.message, title="Answer unavailable")
        return

    if response.processing_status == "no_evidence":
        st.warning(
            "No relevant passages were found in the indexed documents.",
            title="Insufficient evidence",
        )
    elif response.processing_status == "low_confidence":
        st.warning(
            "Review the cited passages; the available evidence may be incomplete.",
            title="Low evidence confidence",
        )

    st.markdown(generation.answer)
    if generation.sources:
        level_color = {
        "low": "red",
        "moderate": "orange",
            "high": "green",
        }.get(generation.confidence_level, "gray")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(
                f"Evidence {generation.confidence_score:.0%} · "
                f"{generation.confidence_level}",
                icon=":material/verified:",
                color=level_color,
            )
            mode_label = {
                "llm": "LLM-generated",
                "extractive_fallback": "Extractive fallback",
                "none": "No answer generated",
            }.get(generation.generation_mode, "Unavailable")
            st.caption(mode_label)
        st.caption("Evidence strength, not a guarantee of factual correctness.")
    elif response.processing_status == "no_evidence":
        st.caption("No evidence confidence is available without retrieved passages.")

    if response.error_info is not None:
        st.caption(response.error_info.message)
    elif generation.fallback_reason:
        st.caption(generation.fallback_reason)

    if generation.sources:
        with st.expander(
            f"Sources · {len(generation.sources)}",
            icon=":material/library_books:",
        ):
            for source in generation.sources:
                source_name = source.source_document or "Source metadata unavailable"
                with st.expander(
                    f"{source_name} · relevance {source.relevance_score:.0%}",
                    icon=":material/article:",
                ):
                    st.caption(f"Chunk ID: {source.chunk_id or 'Unavailable'}")
                    details = []
                    if source.chunk_index is not None:
                        details.append(f"Chunk index {source.chunk_index}")
                    if source.page is not None:
                        details.append(f"Page {source.page}")
                    if source.section is not None:
                        details.append(source.section)
                    if details:
                        st.caption(" · ".join(details))
                    st.write(source.retrieved_text)


def _render_chat() -> None:
    conversation = _active_conversation()
    turns = conversation["turns"] if conversation is not None else []
    title = conversation["title"] if conversation is not None else "New chat"

    with st.container(
        horizontal=True,
        vertical_alignment="center",
        key="chat_topbar",
    ):
        st.markdown("**:material/hub: NEXUS**")
        st.caption(title)

    if turns:
        for turn_index, turn in enumerate(turns):
            with st.container(key=f"user_message_{turn_index}"):
                with st.chat_message(
                    "user",
                    avatar=":material/person:",
                    width="content",
                ):
                    st.markdown(turn["query"])
            with st.chat_message("assistant", avatar=":material/hub:"):
                st.caption("NEXUS")
                _render_chat_response(turn["response"], turn["error"])
    else:
        with st.container(key="chat_welcome"):
            with st.container(key="welcome_mark"):
                st.markdown(":material/hub:")
            st.caption("YOUR KNOWLEDGE WORKSPACE")
            st.header("Ask anything about your knowledge base.")
            st.caption(
                "Ask in natural language. NEXUS grounds answers in indexed documents and shows its sources."
            )
            st.caption("Try a question")
            suggestions = (
                "Explain the CIA triad",
                "How does document indexing work?",
                "Compare supervised and unsupervised learning",
            )
            suggestion_columns = st.columns(3, gap="small")
            for index, (suggestion, suggestion_column) in enumerate(
                zip(suggestions, suggestion_columns)
            ):
                with suggestion_column:
                    with st.container(key=f"chat_suggestion_card_{index}"):
                        if st.button(
                            suggestion,
                            icon=":material/north_east:",
                            key=f"chat_suggestion_{index}",
                            width="stretch",
                            wrap=True,
                        ):
                            st.session_state["pending_chat_prompt"] = suggestion
                            st.rerun()

    prompt = st.chat_input(
        "Ask anything about your knowledge base...",
        key="chat_composer",
        submit_mode="disable",
    )
    pending_prompt = st.session_state.get("pending_chat_prompt")
    if prompt:
        _submit_chat_query(prompt)
        st.rerun()
    elif pending_prompt:
        st.session_state["pending_chat_prompt"] = None
        _submit_chat_query(pending_prompt)
        st.rerun()


def _index_documents(uploaded_files: list, chunk_size: int, chunk_overlap: int) -> None:
    total_new_chunks = 0
    progress = st.progress(0, text="Preparing document index...")
    for index, uploaded in enumerate(uploaded_files):
        try:
            text = extract_text(uploaded.name, uploaded.getvalue())
            chunks = split_text(text, chunk_size, chunk_overlap)
            if chunks:
                add_chunks(chunks, uploaded.name)
                total_new_chunks += len(chunks)
            else:
                st.warning(f"No readable text found in {uploaded.name}.")
        except Exception as exc:
            st.error(f"Could not process {uploaded.name}: {exc}")
        progress.progress(
            (index + 1) / len(uploaded_files),
            text=f"Indexing {uploaded.name}...",
        )
    progress.empty()
    st.session_state["last_activity"] = f"Indexed {total_new_chunks} chunk(s)"
    st.session_state["last_retrieval_response"] = None
    st.session_state["last_orchestration_response"] = None
    st.session_state["last_query"] = None
    st.rerun()


def _render_library(overview: list[dict]) -> None:
    _render_page_heading(
        "Knowledge Library",
        "Upload and manage the documents indexed for retrieval.",
    )

    upload_col, documents_col = st.columns([1, 1.25], gap="large")
    with upload_col:
        with st.container(border=True):
            st.subheader("Add documents")
            uploaded_files = st.file_uploader(
                "Upload PDF, DOCX, TXT, or CSV files",
                type=["pdf", "docx", "txt", "csv"],
                accept_multiple_files=True,
                key="document_uploader",
            )
            st.caption("Files are processed locally and indexed in your SQLite knowledge base.")
            if st.button(
                "Index documents",
                icon=":material/upload_file:",
                type="primary",
                width="stretch",
                disabled=(
                    not uploaded_files
                    or st.session_state["chunk_overlap"] >= st.session_state["chunk_size"]
                ),
                key="index_documents",
            ):
                _index_documents(
                    uploaded_files,
                    st.session_state["chunk_size"],
                    st.session_state["chunk_overlap"],
                )

    with documents_col:
        st.subheader(f"Indexed documents · {len(overview)}")
        if overview:
            for document in overview:
                file_type = Path(document["source"]).suffix.upper().lstrip(".")
                with st.container(border=True, gap="small"):
                    name_col, type_col, chunk_col, status_col = st.columns(
                        [4.5, 1, 1.2, 1.1],
                        vertical_alignment="center",
                    )
                    name_col.markdown(f"**{document['source']}**")
                    type_col.badge(file_type or "Unknown", color="blue")
                    chunk_col.caption(f"{document['chunk_count']} chunks")
                    status_col.badge(
                        "Indexed",
                        icon=":material/check_circle:",
                        color="green",
                    )
        else:
            st.caption(
                "No documents indexed yet. Upload files to build your knowledge library."
            )

    st.subheader("Ingestion settings")
    with st.container(border=True):
        chunk_size_col, chunk_overlap_col = st.columns(2)
        with chunk_size_col:
            st.number_input(
                "Chunk size",
                min_value=300,
                max_value=2000,
                step=100,
                key="chunk_size",
                on_change=_save_setting,
                args=("chunk_size",),
                help="Maximum number of characters in each indexed passage.",
            )
        with chunk_overlap_col:
            st.number_input(
                "Chunk overlap",
                min_value=0,
                max_value=500,
                step=20,
                key="chunk_overlap",
                on_change=_save_setting,
                args=("chunk_overlap",),
                help="Characters shared between adjacent passages.",
            )
        if st.session_state["chunk_overlap"] >= st.session_state["chunk_size"]:
            st.error("Chunk overlap must be smaller than chunk size.")


def _render_intelligence() -> None:
    _render_page_heading(
        "Intelligence",
        "Understand how each question is classified, routed, and matched to evidence.",
    )
    orchestration: OrchestrationResponse | None = st.session_state.get(
        "last_orchestration_response"
    )
    response: RetrievalResponse | None = st.session_state.get("last_retrieval_response")
    if response is None:
        if orchestration is not None and orchestration.error_info is not None:
            st.error(orchestration.error_info.message)
            return
        st.info("Ask a question in Chat to inspect its classification and retrieved evidence.")
        return
    if orchestration is not None and orchestration.error_info is not None:
        st.warning(orchestration.error_info.message)
    if orchestration is not None and orchestration.processing_status == "low_confidence":
        st.warning(
            "The retrieved evidence is low confidence. Review the answer and source "
            "passages in Chat before relying on it."
        )

    understanding = response.query_understanding
    with st.container(horizontal=True):
        st.metric("Query type", understanding.query_type.title(), border=True)
        st.metric(
            "Classification confidence",
            f"{understanding.classification_confidence:.0%}",
            border=True,
        )
        st.metric(
            "Routing decision",
            understanding.routing_decision.replace("_", " ").title(),
            border=True,
        )
        st.metric(
            "Retrieval status",
            response.status.replace("_", " ").title(),
            border=True,
        )
    with st.container(border=True):
        st.markdown("**Query**")
        st.write(response.original_query)
        with st.expander("Classification details"):
            for explanation in understanding.explanation:
                st.write(explanation)

    if understanding.requires_clarification:
        st.warning("Please refine the question with a specific topic before retrieving evidence.")
        return
    if response.status == "empty_knowledge_base":
        st.info("There are no indexed passages yet. Add documents in Knowledge Library.")
        return
    if response.status == "no_relevant_results":
        st.warning("No passages met the current relevance threshold. Refine the query or adjust Settings.")
        return
    if response.status != "retrieved":
        st.error("Retrieval did not complete successfully.")
        return

    st.subheader("Retrieved evidence")
    for rank, result in enumerate(response.results, start=1):
        with st.container(border=True):
            source_col, relevance_col = st.columns([5, 1.2], vertical_alignment="center")
            with source_col:
                st.markdown(f"**{rank}. {result.source_document}**")
                st.caption(f"Chunk ID: {result.chunk_id}")
            relevance_col.badge(
                f"Relevance {result.relevance_score:.0%}",
                icon=":material/target:",
                color="blue",
            )
            details = []
            if result.chunk_index is not None:
                details.append(f"Chunk index {result.chunk_index}")
            if result.page is not None:
                details.append(f"Page {result.page}")
            if result.section is not None:
                details.append(result.section)
            if result.duplicate_count > 1:
                details.append(f"{result.duplicate_count} duplicate passages collapsed")
            if details:
                st.caption(" · ".join(details))
            with st.expander("View retrieved passage", expanded=(rank == 1)):
                st.write(result.retrieved_text)


def _render_settings(overview: list[dict]) -> None:
    _render_page_heading(
        "Settings",
        "Adjust indexing and retrieval behavior for this local workspace.",
    )
    retrieval_col, indexing_col = st.columns(2, gap="large")
    with retrieval_col:
        with st.container(border=True):
            st.subheader("Retrieval")
            st.slider(
                "Top-K passages",
                min_value=1,
                max_value=5,
                key="top_k",
                on_change=_save_setting,
                args=("top_k",),
                help="Maximum number of relevant passages returned for a search.",
            )
            st.slider(
                "Minimum relevance threshold",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="min_relevance_score",
                on_change=_save_setting,
                args=("min_relevance_score",),
                help="Relevance is one minus cosine distance; higher values require a stronger match.",
            )
    with indexing_col:
        with st.container(border=True):
            st.subheader("Indexing")
            st.number_input(
                "Chunk size",
                min_value=300,
                max_value=2000,
                step=100,
                key="chunk_size",
                on_change=_save_setting,
                args=("chunk_size",),
                help="Maximum number of characters in each indexed passage.",
            )
            st.number_input(
                "Chunk overlap",
                min_value=0,
                max_value=500,
                step=20,
                key="chunk_overlap",
                on_change=_save_setting,
                args=("chunk_overlap",),
                help="Characters shared between adjacent passages.",
            )
            if st.session_state["chunk_overlap"] >= st.session_state["chunk_size"]:
                st.error("Chunk overlap must be smaller than chunk size.")

    with st.container(border=True):
        st.subheader("Embedding model")
        st.caption("The model used by the existing local vector store.")
        st.code(MODEL_NAME, language=None)

    total_chunks = sum(document["chunk_count"] for document in overview)
    with st.container(border=True):
        st.subheader("Knowledge base")
        st.caption(
            f"{len(overview)} indexed documents · {total_chunks} chunks stored locally"
        )
        st.caption(
            "Clearing removes indexed passages only. Uploaded source files are not changed."
        )
        confirmed = st.checkbox(
            "I understand this action cannot be undone",
            key="confirm_clear_knowledge_base",
        )
        if st.button(
            "Clear knowledge base",
            icon=":material/delete:",
            disabled=not confirmed or not overview,
            key="clear_knowledge_base",
        ):
            clear_knowledge_base()
            st.session_state["last_retrieval_response"] = None
            st.session_state["last_orchestration_response"] = None
            st.session_state["last_query"] = None
            st.session_state["last_activity"] = "Knowledge base cleared"
            st.session_state["confirm_clear_knowledge_base"] = False
            st.rerun()


def main() -> None:
    st.session_state.setdefault("sidebar_collapsed", False)
    st.session_state.setdefault("active_view", "Chat")
    valid_views = {"Chat", *(label for label, _ in NAVIGATION)}
    if st.session_state["active_view"] not in valid_views:
        st.session_state["active_view"] = "Chat"
    st.session_state.setdefault("conversations", [])
    st.session_state.setdefault(
        "next_conversation_id",
        max(
            (conversation["id"] for conversation in st.session_state["conversations"]),
            default=0,
        )
        + 1,
    )
    st.session_state.setdefault("active_conversation_id", None)
    st.session_state.setdefault("history_search", "")
    st.session_state.setdefault("pending_chat_prompt", None)
    setting_defaults = {
        "top_k": 3,
        "min_relevance_score": 0.30,
        "chunk_size": 800,
        "chunk_overlap": 120,
    }
    for key, default in setting_defaults.items():
        if f"saved_{key}" not in st.session_state:
            st.session_state[f"saved_{key}"] = st.session_state.get(key, default)
        st.session_state[key] = st.session_state[f"saved_{key}"]
    st.session_state.setdefault("global_search", "")
    st.session_state.setdefault("command_query", "")
    st.session_state.setdefault("last_retrieval_response", None)
    st.session_state.setdefault("last_orchestration_response", None)
    st.session_state.setdefault("last_query", None)
    st.session_state.setdefault("last_activity", "No searches in this session")
    _render_styles()
    overview = get_knowledge_base_overview()
    selected = _render_sidebar(overview)

    if selected == "Chat":
        _render_chat()
    elif selected == "Knowledge Library":
        _render_library(overview)
    elif selected == "Intelligence":
        _render_intelligence()
    else:
        _render_settings(overview)


if __name__ == "__main__":
    main()
