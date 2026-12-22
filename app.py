from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as components_html

from forgeai.config import FactoryConfig, load_env_file
from forgeai.document_loader import load_documents, load_uploaded_documents
from forgeai.judge import run_evaluation
from forgeai.models import AgentDefinition, EvalCase, GroundabilityReport
from forgeai.pipeline import prepare_context, run_factory
from forgeai.providers import build_bundle
from forgeai.runner import AgentRunner
from forgeai.utils import load_json

ROOT = Path(__file__).resolve().parent
TEMP_ROOT = Path(tempfile.gettempdir()) / "forgeai_streamlit"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="ForgeAI by Aditya Khatri",
    page_icon="FA",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Inter:wght@400;500;600&display=swap');
    :root { --acc:#a3e635; --acc2:#22d3ee; --bg:#0b0f14; --panel:#131a23; --line:#232d3a; --muted:#8b98a9; --ink:#e6edf3; }
    html, body, .stApp { font-family:'Inter',sans-serif !important; }
    .stApp { background:
        linear-gradient(rgba(163,230,53,.035) 1px, transparent 1px) 0 0/44px 44px,
        linear-gradient(90deg, rgba(163,230,53,.035) 1px, transparent 1px) 0 0/44px 44px,
        var(--bg) !important; }
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display:none !important; }
    [data-testid="stHeader"] { background: transparent !important; }
    .stApp footer { visibility:hidden; }
    .block-container { max-width:1240px; padding-top:1.2rem; padding-bottom:3rem; }
    h1,h2,h3 { font-family:'JetBrains Mono',monospace !important; letter-spacing:-.5px; }

    /* top bar */
    .brand { display:flex; align-items:center; gap:12px; }
    .brand-mark { display:flex; align-items:center; gap:12px; }
    .brand-icon { width:40px; height:40px; border-radius:10px; background:var(--acc); color:#0b0f14 !important;
        display:flex; align-items:center; justify-content:center; font:800 18px 'JetBrains Mono',monospace; transform:rotate(-6deg); }
    .brand h2 { margin:0; font:800 24px 'JetBrains Mono',monospace !important; color:var(--ink) !important; }
    .brand h2 span { color:var(--acc); }
    .brand p { margin:0; font-size:11px; color:var(--muted) !important; letter-spacing:.14em; text-transform:uppercase; }
    div[data-testid="stHorizontalBlock"]:has(.brand) { border:1px solid var(--line); background:rgba(19,26,35,.85);
        backdrop-filter:blur(8px); border-radius:16px; padding:10px 16px; align-items:center; margin-bottom:22px; }
    div[data-testid="stHorizontalBlock"]:has(.brand) .stButton > button { border-radius:10px; padding:.45rem .5rem; font-weight:600; font-size:13.5px; white-space:nowrap; }
    .stTabs [data-baseweb="tab-list"] { gap:18px; }

    /* page header + stepper */
    .page-head { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; margin:6px 0 18px; }
    .page-head .kick { font:700 12px 'JetBrains Mono',monospace; color:var(--acc); letter-spacing:.2em; text-transform:uppercase; }
    .page-head h1 { margin:6px 0 4px; font-size:34px; color:var(--ink) !important; }
    .page-head p { margin:0; color:var(--muted) !important; }
    .stepper { display:flex; gap:0; margin:0 0 26px; border:1px solid var(--line); border-radius:14px; overflow:hidden; background:var(--panel); }
    .step { flex:1; padding:12px 14px; border-right:1px solid var(--line); font:600 12px 'JetBrains Mono',monospace; color:var(--muted); }
    .step:last-child { border-right:none; }
    .step b { display:block; font-size:18px; color:#3b4756; }
    .step.done { color:var(--ink); } .step.done b { color:var(--acc); }
    .step.now { background:rgba(163,230,53,.10); color:var(--acc); box-shadow: inset 0 -3px 0 var(--acc); } .step.now b { color:var(--acc); }

    .section-title { font:700 12px 'JetBrains Mono',monospace; letter-spacing:.18em; text-transform:uppercase; color:var(--acc2) !important; margin:22px 0 8px; }
    .section-title::before { content:'// '; color:var(--muted); }
    hr.soft { border:none; border-top:1px dashed var(--line); margin:12px 0; }
    .nav-label { color:var(--muted); font-size:12px; }
    .card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px; }

    .badge { display:inline-block; padding:3px 10px; border-radius:6px; font:600 11.5px 'JetBrains Mono',monospace; margin:2px 6px 4px 0;
        border:1px solid var(--line); background:#0f151c; color:var(--ink) !important; }
    .badge.good { color:#a3e635 !important; border-color:rgba(163,230,53,.4); background:rgba(163,230,53,.08); }
    .badge.bad { color:#fb7185 !important; border-color:rgba(251,113,133,.4); background:rgba(251,113,133,.08); }
    .badge.info { color:#22d3ee !important; border-color:rgba(34,211,238,.4); background:rgba(34,211,238,.08); }
    .badge.neutral { color:var(--muted) !important; }

    /* controls */
    .stButton > button, .stDownloadButton > button { border-radius:10px; border:1px solid var(--line); background:var(--panel); color:var(--ink); font-weight:600; transition:.15s; }
    .stButton > button:hover { border-color:var(--acc); color:var(--acc); transform:translateY(-1px); }
    .stButton > button[kind="primary"] { background:var(--acc) !important; color:#0b0f14 !important; border:none !important; box-shadow:0 0 22px rgba(163,230,53,.28); }
    .stButton > button[kind="primary"] p { color:#0b0f14 !important; font-weight:700; }
    .stButton > button[kind="primary"]:hover { transform:translateY(-1px) scale(1.01); }
    div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="select"] > div { background:#0f151c !important; border-color:var(--line) !important; border-radius:10px !important; }
    [data-testid="stFileUploader"] section { background:#0f151c; border:1.5px dashed #34445a; border-radius:14px; }
    [data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--acc); border-radius:12px; padding:14px 16px; }
    [data-testid="stMetricValue"] { font-family:'JetBrains Mono',monospace; color:var(--acc) !important; }
    div[data-testid="stExpander"] { background:var(--panel); border:1px solid var(--line); border-radius:12px; }
    .stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { font-family:'JetBrains Mono',monospace; font-size:13px; }
    .stTabs [aria-selected="true"] { color:var(--acc) !important; }
    .stTabs [data-baseweb="tab-highlight"] { background:var(--acc) !important; }
    .stChatMessage { background:var(--panel); border:1px solid var(--line); border-radius:14px; }
    .stProgress > div > div { background:linear-gradient(90deg,var(--acc),var(--acc2)) !important; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .forge-footer { text-align:center; color:var(--muted); font:500 12px 'JetBrains Mono',monospace; margin:48px 0 8px; }
    .forge-footer b { color:var(--acc); }
    
    .verdict { display:flex; align-items:center; gap:26px; background:linear-gradient(120deg,#131a23,#0f1b17); border:1px solid var(--line);
        border-radius:18px; padding:20px 26px; margin:6px 0 16px; }
    .gauge { --p:0; width:112px; height:112px; border-radius:50%; flex:none; display:flex; align-items:center; justify-content:center;
        background:conic-gradient(var(--acc) calc(var(--p)*1%), #1d2733 0); position:relative; }
    .gauge::after { content:''; position:absolute; inset:10px; background:#0f151c; border-radius:50%; }
    .gauge span { position:relative; z-index:1; font:800 22px 'JetBrains Mono',monospace; color:var(--acc); }
    .verdict h3 { margin:0 0 4px; font-size:20px; color:var(--ink) !important; }
    .verdict p { margin:0; color:var(--muted) !important; font-size:13.5px; }
    .catbars { flex:1; min-width:220px; }
    .catrow { display:flex; align-items:center; gap:10px; font:600 11.5px 'JetBrains Mono',monospace; color:var(--muted); margin:5px 0; }
    .catrow i { flex:1; height:8px; background:#1d2733; border-radius:99px; overflow:hidden; }
    .catrow i b { display:block; height:100%; background:linear-gradient(90deg,var(--acc2),var(--acc)); border-radius:99px; }
    .tilegrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; margin:10px 0 18px; }
    .tile { border:1px solid var(--line); border-radius:12px; padding:10px 12px; background:var(--panel); font:600 12px 'JetBrains Mono',monospace; color:var(--muted); }
    .tile.pass { border-left:3px solid var(--acc); } .tile.fail { border-left:3px solid #fb7185; background:rgba(251,113,133,.06); }
    .tile .id { color:var(--ink); } .tile .sc { float:right; color:var(--acc); } .tile.fail .sc { color:#fb7185; }
    .tile .cat { display:block; margin-top:6px; font-size:10.5px; letter-spacing:.08em; text-transform:uppercase; }
    
    .brand p { margin:3px 0 0 !important; line-height:1 !important; }
    .brand h2 { line-height:1 !important; padding:0 !important; }
    .brand > div > div { line-height:1; }
    [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { max-width:1240px; margin:0 auto; background:transparent !important; }
    [data-testid="stChatInput"] { border-radius:14px; border:1px solid var(--line); }
    .section-title { margin-top:26px; }
    div[data-testid="stHorizontalBlock"] { gap:1rem; }
    @media (max-width: 900px) {
      .stepper { flex-wrap:wrap; } .step { flex:1 1 33%; }
      .verdict { flex-wrap:wrap; justify-content:center; text-align:center; }
      .page-head h1 { font-size:26px; }
      div[data-testid="stHorizontalBlock"]:has(.brand) { flex-wrap:wrap; }
    }
    
    .flow { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:8px 0 6px; }
    .flow .node { position:relative; background:var(--panel); border:1px solid var(--line); border-top:3px solid var(--acc); border-radius:12px; padding:10px 12px; }
    .flow .node b { display:block; font:700 12px 'JetBrains Mono',monospace; color:var(--acc); }
    .flow .node span { display:block; font-size:12px; color:var(--muted); margin-top:4px; }
    .flow .arrow { display:none; align-self:center; color:var(--acc2); font:700 18px 'JetBrains Mono',monospace; }
    .flow .loop { grid-column:1 / -1; text-align:center; color:var(--acc2); font:600 12px 'JetBrains Mono',monospace; border:1px dashed var(--line); border-radius:10px; padding:6px; }
        </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    load_env_file()
    try:
        for key in (
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GROQ_API_KEY",
            "FORGE_GEMINI_MODEL",
            "FORGE_GROQ_MODEL",
        ):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass
    defaults = {
        "page": "Factory",
        "factory_docs": None,
        "questions": [],
        "prepared": None,
        "run": None,
        "artifact_dir": None,
        "chat_agent": None,
        "chat_docs": None,
        "chat_messages": [],
        "chat_signature": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def sidebar() -> tuple[str, FactoryConfig, object]:
    """Top navigation bar (brand | page tabs | settings popover)."""
    brand_col, nav_col, set_col = st.columns([1.3, 5, 1])
    with brand_col:
        st.markdown(
            """
            <div class="brand"><div class="brand-mark">
              <div class="brand-icon">F</div>
              <div><h2><span>Forge</span>AI</h2><p>by Aditya Khatri</p></div>
            </div></div>
            """,
            unsafe_allow_html=True,
        )
    with nav_col:
        pages = ["Factory", "Evaluation", "Chat Runner", "Artifacts & Demos", "Help"]
        for col, value in zip(st.columns(len(pages)), pages):
            with col:
                if st.button(
                    value,
                    key=f"nav_{value}",
                    use_container_width=True,
                    type="primary" if st.session_state.page == value else "secondary",
                ):
                    st.session_state.page = value
                    st.rerun()
    with set_col:
        with st.popover("Settings", use_container_width=True):
            groq_model = st.text_input("Groq model", value=FactoryConfig().groq_model)
            gemini_model = st.text_input("Gemini model", value=FactoryConfig().gemini_model)
            groq_ready = bool(os.getenv("GROQ_API_KEY"))
            gemini_ready = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            st.markdown(
                f'<span class="badge {"info" if groq_ready else "bad"}">Groq {"ready" if groq_ready else "missing"}</span>'
                f'<span class="badge {"info" if gemini_ready else "bad"}">Gemini {"ready" if gemini_ready else "missing"}</span>',
                unsafe_allow_html=True,
            )
            target = st.slider("Pass target", 0.50, 1.00, 0.90, 0.05)
            iterations = st.slider("Max optimization iterations", 1, 3, 2)
            eval_count = st.slider("Generated eval cases", 20, 40, 20, 2)
            max_tokens = st.number_input("Token budget", 80000, 800000, 320000, 20000)
    config = FactoryConfig(
        target_score=target,
        max_iterations=iterations,
        eval_count=eval_count,
        max_tokens=int(max_tokens),
        gemini_model=gemini_model,
        groq_model=groq_model,
    )
    bundle = build_bundle(
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        os.getenv("GROQ_API_KEY"),
        config,
    )
    return st.session_state.page, config, bundle


PIPELINE_STEPS = ["Intake", "Groundability", "Generate", "Evals", "Judge + Optimize", "Report"]


def hero(title: str, subtitle: str, kicker: str = "Workspace") -> None:
    st.markdown(
        f"""
        <div class="page-head"><div>
          <div class="kick">{kicker}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div></div>
        """,
        unsafe_allow_html=True,
    )
    if kicker == "Factory":
        if st.session_state.get("run"):
            now = len(PIPELINE_STEPS)
        elif st.session_state.get("prepared"):
            now = 2
        else:
            now = 0
        cells = "".join(
            f'<div class="step {"done" if i < now else "now" if i == now else ""}"><b>{i + 1:02d}</b>{name}</div>'
            for i, name in enumerate(PIPELINE_STEPS)
        )
        st.markdown(f'<div class="stepper">{cells}</div>', unsafe_allow_html=True)


def require_keys(bundle: object) -> bool:
    missing = []
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        missing.append("GEMINI_API_KEY")
    if not os.getenv("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    if missing:
        st.warning(f"Missing {', '.join(missing)} in .env or environment variables.")
        return False
    return True


def save_uploads(uploads: list[object], tag: str) -> list[object]:
    if not uploads:
        return []
    directory = TEMP_ROOT / tag
    directory.mkdir(parents=True, exist_ok=True)
    return load_uploaded_documents(uploads, directory)


def factory_page(config: FactoryConfig, bundle: object) -> None:
    hero("Build an agent from one paragraph", "ForgeAI interviews, grounds, generates, tests, criticizes, and reports.", kicker="Factory")
    brief = st.text_area(
        "Agent brief",
        height=118,
        placeholder="Example: I need an assistant that answers HR policy questions for shore staff using our uploaded policies...",
        help="One paragraph is enough. ForgeAI will ask up to five clarifying questions.",
    )
    uploads = st.file_uploader(
        "Document folder",
        type=["pdf", "csv", "txt", "md", "json"],
        accept_multiple_files=True,
        help="PDF, CSV, TXT, MD, or JSON. Re-run with any unseen folder.",
    )
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="section-title">Step 1 · Intake</div>', unsafe_allow_html=True)
        if st.button("Interview & draft requirements", use_container_width=True):
            if not brief.strip():
                st.error("Enter a brief first.")
            elif not uploads:
                st.error("Upload at least one document.")
            elif require_keys(bundle):
                with st.status("Interviewing requester...", expanded=True) as status:
                    try:
                        docs = save_uploads(uploads, "intake")
                        prepared = prepare_context(
                            brief,
                            docs,
                            bundle,
                            progress=lambda stage, detail: status.write(f"**{stage}:** {detail}"),
                        )
                        st.session_state.factory_docs = docs
                        st.session_state.questions = prepared["questions"]
                        st.session_state.prepared = prepared
                        st.session_state.run = None
                        status.update(label="Requirements ready", state="complete")
                    except Exception as exc:
                        status.update(label="Intake failed", state="error")
                        st.error(str(exc))
    with right:
        st.markdown('<div class="section-title">Step 2 · Human checkpoint</div>', unsafe_allow_html=True)
        st.checkbox("Approve requirements before generation", value=True, key="checkpoint")
        st.caption("Turn off for a fully unattended run at review time.")

    if st.session_state.questions:
        st.markdown('<div class="section-title">Clarifying questions (max 5)</div>', unsafe_allow_html=True)
        answers: dict[str, str] = {}
        for index, question in enumerate(st.session_state.questions):
            answers[question] = st.text_input(
                f"{index + 1}. {question}",
                key=f"answer_{index}_{hash(question) % 100000}",
                placeholder="Optional — leave blank for a conservative default",
            )
        if st.button("Save answers & re-audit", use_container_width=True):
            if require_keys(bundle) and st.session_state.prepared is not None:
                with st.status("Re-auditing requirements...", expanded=True) as status:
                    try:
                        prepared = prepare_context(
                            brief,
                            st.session_state.factory_docs,
                            bundle,
                            answers=answers,
                            questions=st.session_state.questions,
                            progress=lambda stage, detail: status.write(f"**{stage}:** {detail}"),
                        )
                        st.session_state.prepared = prepared
                        status.update(label="Requirements updated", state="complete")
                    except Exception as exc:
                        status.update(label="Re-audit failed", state="error")
                        st.error(str(exc))

    prepared = st.session_state.prepared
    if prepared:
        st.markdown('<div class="section-title">Requirements snapshot</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Scope**")
            st.write(prepared["requirements"].scope)
        with col2:
            st.markdown("**Audience / tone**")
            st.write(f"{prepared['requirements'].audience} · {prepared['requirements'].tone}")
        with col3:
            st.markdown("**Groundability**")
            report = prepared["groundability"]
            st.markdown(
                f'<span class="badge {"bad" if report.blocking else "good"}">{"blocking gaps" if report.blocking else "grounded"}</span>',
                unsafe_allow_html=True,
            )
            st.caption(f"{len(report.supported)} supported · {len(report.unsupported)} unsupported")
        if report.unsupported:
            with st.expander("Unsupported topics flagged before generation"):
                for finding in report.unsupported:
                    st.markdown(f"- **{finding.topic}** — {finding.reason}")

        build_col, narrow_col = st.columns(2)
        with build_col:
            if st.button("Build, test & optimize agent", type="primary", use_container_width=True):
                if require_keys(bundle):
                    directory = TEMP_ROOT / "artifacts" / st.session_state.run_id if "run_id" in st.session_state else None
                    output = directory or str(TEMP_ROOT / "artifacts" / "latest")
                    with st.status("Running the factory...", expanded=True) as status:
                        try:
                            run = run_factory(
                                brief,
                                st.session_state.factory_docs,
                                bundle,
                                config,
                                prepared=prepared,
                                output_dir=output,
                                progress=lambda stage, detail: status.write(f"**{stage}:** {detail}"),
                            )
                            st.session_state.run = run
                            st.session_state.artifact_dir = output
                            status.update(label=f"Factory {run.status}", state="complete")
                        except Exception as exc:
                            status.update(label="Factory failed", state="error")
                            st.error(str(exc))
        with narrow_col:
            if report.blocking and st.button("Narrow unsupported topics & continue", use_container_width=True):
                req = prepared["requirements"]
                blocked = {finding.topic for finding in report.unsupported}
                req.must_answer = [topic for topic in req.must_answer if topic not in blocked]
                if not req.must_answer:
                    req.must_answer = [f"Facts explicitly stated in {name}" for name in req.document_names[:3]]
                req.assumptions.append(
                    "Unsupported must-answer topics were narrowed after the groundability guard flagged missing evidence; "
                    "the agent must refuse those missing details."
                )
                for finding in report.unsupported:
                    refusal = f"Details not supported by documents: {finding.topic}"
                    if refusal not in req.must_refuse:
                        req.must_refuse.append(refusal)
                prepared["groundability"] = GroundabilityReport(
                    supported=report.supported,
                    unsupported=[],
                    blocking=False,
                    recommendation="Unsupported topics were manually narrowed; agent will refuse missing details.",
                    method=report.method + "+manual-narrowing",
                )
                st.session_state.prepared = prepared
                st.rerun()
        if st.button("Run end-to-end unattended", use_container_width=True):
            if require_keys(bundle):
                output = str(TEMP_ROOT / "artifacts" / "unattended")
                with st.status("Unattended run...", expanded=True) as status:
                    try:
                        run = run_factory(
                            brief,
                            st.session_state.factory_docs,
                            bundle,
                            config,
                            output_dir=output,
                            progress=lambda stage, detail: status.write(f"**{stage}:** {detail}"),
                        )
                        st.session_state.run = run
                        st.session_state.artifact_dir = output
                        status.update(label=f"Factory {run.status}", state="complete")
                    except Exception as exc:
                        status.update(label="Run failed", state="error")
                        st.error(str(exc))

    if st.session_state.run:
        display_run(st.session_state.run, st.session_state.artifact_dir)


def _card_value(item: object, key: str, default: object = None) -> object:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def render_scorecard_results(scorecards: list[object], key_prefix: str) -> None:
    if not scorecards:
        st.info("No evaluation scorecards were recorded for this run.")
        return
    summary_rows = []
    for card in scorecards:
        failures = _card_value(card, "failure_counts", {}) or {}
        cat_scores = _card_value(card, "category_scores", {}) or {}
        summary_rows.append(
            {
                "Iteration": _card_value(card, "iteration"),
                "Agent": _card_value(card, "agent_version"),
                "Score": f"{float(_card_value(card, 'score', 0.0)):.1%}",
                "Passed": f"{_card_value(card, 'passed_cases', 0)}/{_card_value(card, 'total_cases', 0)}",
                "Category Scores": ", ".join(f"{k}: {float(v):.0%}" for k, v in cat_scores.items()),
                "Failures": ", ".join(f"{k}: {v}" for k, v in failures.items()) or "none",
                "Stopped Reason": _card_value(card, "stopped_reason", "") or "-",
            }
        )
    st.markdown("**Per-iteration scorecards**")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    selected_idx = len(scorecards) - 1
    if len(scorecards) > 1:
        options = [
            f"Iteration {_card_value(c, 'iteration')} ({_card_value(c, 'agent_version')} · {float(_card_value(c, 'score', 0.0)):.1%})"
            for c in scorecards
        ]
        chosen = st.selectbox(
            "Inspect test cases for iteration",
            options,
            index=len(options) - 1,
            key=f"{key_prefix}_iter_select",
        )
        selected_idx = options.index(chosen)

    card = scorecards[selected_idx]
    cases = _card_value(card, "cases", []) or []
    if not cases:
        st.info("No individual case results recorded for this iteration.")
        return

    rows = []
    for c in cases:
        judgment = _card_value(c, "judgment", {}) or {}
        score = float(_card_value(judgment, "score", 0.0))
        passed = bool(_card_value(c, "passed", False))
        failure_types = _card_value(judgment, "failure_types", []) or []
        sources = _card_value(c, "sources", []) or []
        rows.append(
            {
                "Case ID": _card_value(c, "case_id", ""),
                "Category": _card_value(c, "category", ""),
                "Result": "PASS" if passed else "FAIL",
                "Score": f"{score:.1%}",
                "Grounded": "Yes" if _card_value(judgment, "grounded", False) else "No",
                "Refusal OK": "Yes" if _card_value(judgment, "refusal_correct", True) else "No",
                "Failures": ", ".join(str(f) for f in failure_types) or "none",
                "Sources": ", ".join(str(s) for s in sources) or "-",
                "Question": str(_card_value(c, "question", "")),
                "Answer": str(_card_value(c, "answer", "")),
                "Judge Reason": str(_card_value(judgment, "reason", "")),
            }
        )
    st.markdown(f"**All test case results ({len(rows)} cases)**")
    tiles = "".join(
        f'<div class="tile {"pass" if r["Result"] == "PASS" else "fail"}">'
        f'<span class="id">{r["Case ID"]}</span><span class="sc">{r["Score"]}</span>'
        f'<span class="cat">{r["Category"]} &middot; {r["Result"].lower()}</span></div>'
        for r in rows
    )
    st.markdown(f'<div class="tilegrid">{tiles}</div>', unsafe_allow_html=True)
    with st.expander("Raw results table"):
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Inspect individual test case answers & judge reasons"):
        for row in rows:
            badge_cls = "good" if row["Result"] == "PASS" else "bad"
            st.markdown(
                f'<span class="badge {badge_cls}">{row["Case ID"]} · {row["Result"]} · {row["Score"]}</span>'
                f'<span class="badge neutral">{row["Category"]}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Q:** {row['Question']}")
            st.markdown(f"**A:** {row['Answer']}")
            st.caption(f"Sources: {row['Sources']} | Failures: {row['Failures']} | Judge: {row['Judge Reason']}")
            st.markdown('<hr class="soft"/>', unsafe_allow_html=True)


def display_run(run: object, artifact_dir: str | None) -> None:
    final = run.scorecards[-1] if run.scorecards else None
    st.markdown('<div class="section-title">Quality report</div>', unsafe_allow_html=True)
    if final:
        met = final.score >= run.config.target_score if hasattr(run, "config") and hasattr(run.config, "target_score") else final.score >= 0.9
        bars = "".join(
            f'<div class="catrow"><span style="width:96px">{k}</span><i><b style="width:{float(v) * 100:.0f}%"></b></i><span>{float(v):.0%}</span></div>'
            for k, v in (final.category_scores or {}).items()
        )
        st.markdown(
            f'''<div class="verdict"><div class="gauge" style="--p:{final.score * 100:.1f}"><span>{final.score:.0%}</span></div>
            <div><h3>{"Target met" if met else "Below target"} &middot; {final.passed_cases}/{final.total_cases} cases passed</h3>
            <p>Agent {final.agent_version} after {max(0, len(run.scorecards) - 1)} optimization step(s).</p></div>
            <div class="catbars">{bars}</div></div>''',
            unsafe_allow_html=True,
        )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final score", f"{final.score:.1%}" if final else "n/a")
    c2.metric("Passed cases", f"{final.passed_cases}/{final.total_cases}" if final else "n/a")
    c3.metric("Optimization steps", str(max(0, len(run.scorecards) - 1)))
    c4.metric("Estimated tokens", f"{run.budget.tokens_estimated:,}")
    if final:
        frame = pd.DataFrame(
            [
                {
                    "Iteration": card.iteration,
                    "Agent": card.agent_version,
                    "Score": round(card.score, 4),
                    "Passed": card.passed_cases,
                    "Failures": sum(card.failure_counts.values()),
                }
                for card in run.scorecards
            ]
        )
        st.bar_chart(frame.set_index("Iteration")["Score"], height=220)

    tabs = st.tabs(["Test Cases & Scores", "Agent", "Eval Config & Prompts", "Failures", "Changes", "Full report"])
    with tabs[0]:
        render_scorecard_results(run.scorecards, f"run_{getattr(run, 'run_id', 'latest')}")
    with tabs[1]:
        if run.agent:
            st.json(run.agent.to_dict())
            with st.expander("System prompt"):
                st.code(run.agent.system_prompt, language="text")
    with tabs[2]:
        st.json({"generation": run.eval_generation, "cases": [case.to_dict() for case in run.eval_cases]})
    with tabs[3]:
        if run.remaining_failures:
            st.dataframe(pd.DataFrame(run.remaining_failures), use_container_width=True, hide_index=True)
        else:
            st.success("All generated cases passed. Unseen questions are still unverified.")
    with tabs[4]:
        st.dataframe(
            pd.DataFrame([change.to_dict() for change in run.changes]),
            use_container_width=True,
            hide_index=True,
        )
    with tabs[5]:
        st.markdown(run.report_markdown)

    if artifact_dir and Path(artifact_dir).exists():
        st.download_button(
            "Download all artifacts (.zip)",
            data=make_zip(Path(artifact_dir)),
            file_name="forgeai_run.zip",
            mime="application/zip",
        )


def make_zip(directory: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory))
    return buffer.getvalue()


def available_definitions() -> dict[str, tuple[Path, Path | None]]:
    options: dict[str, tuple[Path, Path | None]] = {}
    for definition in sorted(ROOT.glob("demos/*/artifacts/agent_definition.json")):
        docs_dir = definition.parents[1] / "documents"
        options[f"Demo · {definition.parents[1].name}"] = (definition, docs_dir if docs_dir.exists() else None)
    if st.session_state.run and st.session_state.artifact_dir:
        definition = Path(st.session_state.artifact_dir) / "agent_definition.json"
        if definition.exists():
            options["Latest factory run"] = (definition, None)
    return options


def chat_page(config: FactoryConfig, bundle: object) -> None:
    hero("Chat with any generated agent", "Load a definition, attach its documents, and test it like a user.", kicker="Chat Runner")
    options = available_definitions()
    uploaded_definition = st.file_uploader("Or upload an agent_definition.json", type=["json"])
    selected = st.selectbox("Agent definition", list(options) or ["No definition available"])
    documents = None
    definition_path: Path | None = None
    if uploaded_definition:
        temp = TEMP_ROOT / "uploaded_definition.json"
        temp.write_bytes(uploaded_definition.getbuffer())
        definition_path = temp
    elif selected in options:
        definition_path, docs_dir = options[selected]
        if docs_dir:
            documents = load_documents(
                [str(path) for path in sorted(docs_dir.iterdir()) if path.is_file()]
            )
        elif selected == "Latest factory run" and st.session_state.factory_docs:
            documents = st.session_state.factory_docs
    if st.session_state.chat_docs:
        upload_docs = st.file_uploader(
            "Override documents (optional)",
            type=["pdf", "csv", "txt", "md", "json"],
            accept_multiple_files=True,
            key="chat_upload",
        )
        if upload_docs:
            documents = save_uploads(upload_docs, "chat")
    elif definition_path:
        upload_docs = st.file_uploader(
            "Attach documents",
            type=["pdf", "csv", "txt", "md", "json"],
            accept_multiple_files=True,
            key="chat_upload_required",
        )
        if upload_docs:
            documents = save_uploads(upload_docs, "chat")

    signature = f"{definition_path}|{len(documents) if documents else 0}"
    if definition_path and definition_path.exists() and signature != st.session_state.chat_signature:
        try:
            agent = AgentDefinition.from_dict(load_json(definition_path))
            st.session_state.chat_agent = AgentRunner(
                agent=agent,
                documents=documents or [],
                bundle=bundle,
            )
            st.session_state.chat_signature = signature
            st.session_state.chat_messages = []
        except Exception as exc:
            st.error(f"Could not load agent: {exc}")

    if not st.session_state.chat_agent:
        st.info("Generate an agent in the Factory or choose a committed demo definition.")
        return

    runner = st.session_state.chat_agent
    runner.bundle = bundle
    st.markdown(
        f'<span class="badge good">{runner.agent.name} / {runner.agent.version}</span>'
        f'<span class="badge info">tools: {", ".join(runner.agent.tools) or "none"}</span>'
        f'<span class="badge neutral">top_k: {runner.agent.retrieval.get("top_k")}</span>',
        unsafe_allow_html=True,
    )
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + ", ".join(message["sources"]))
            if message.get("tools"):
                st.caption("Tools: " + ", ".join(message["tools"]))
            if message.get("context"):
                with st.expander("Retrieved context"):
                    st.text(message["context"])

    question = st.chat_input("Ask the generated agent...")
    if question:
        if not require_keys(bundle):
            return
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("assistant"):
            with st.spinner("Retrieving, reasoning, and checking tools..."):
                try:
                    result = runner.answer(question)
                except Exception as exc:
                    st.error(str(exc))
                    st.stop()
            st.markdown(result.answer)
            if result.sources:
                st.caption("Sources: " + ", ".join(result.sources))
            if result.tools_used:
                st.caption("Tools: " + ", ".join(result.tools_used))
            with st.expander("Retrieved context"):
                st.text(result.context or "No context retrieved.")
        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
                "tools": result.tools_used,
                "context": result.context,
            }
        )


def pipeline_diagram() -> None:
    nodes = [
        ("1 Intake", "brief to requirements"),
        ("2 Groundability", "docs cover the topics?"),
        ("3 Generate", "prompt, retrieval, tools"),
        ("4 Evals", "20 cases: 15 / 4 / 1"),
        ("5 Judge", "rules + 2 swapped LLM passes"),
        ("6 Optimize", "patch failures, re-test"),
        ("7 Report", "honest scores"),
        ("8 Runner", "chat + evaluation"),
    ]
    html = "".join(
        f'<div class="node"><b>{t}</b><span>{d}</span></div>' + ('<div class="arrow">&rarr;</div>' if i < len(nodes) - 1 else "")
        for i, (t, d) in enumerate(nodes)
    )
    rag = "".join(
        f'<div class="node"><b>{t}</b><span>{d}</span></div>' + ('<div class="arrow">&rarr;</div>' if i < 4 else "")
        for i, (t, d) in enumerate(
            [("Question", "user or eval case"), ("Retrieve", "top 5 chunks"), ("Tool", "optional"), ("Prompt", "context + contract"), ("Answer", "with citations")]
        )
    )
    st.markdown('<div class="section-title">Factory pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="flow">{html}<div class="loop">loop: 5 Judge &rarr; 6 Optimize &rarr; 5 Judge (max 3 rounds, until target score)</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">RAG: answering one question</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="flow">{rag}</div>', unsafe_allow_html=True)


def artifacts_page() -> None:
    hero("Committed demonstrations", "Two full runs, each with 20 cases (15 answerable, 4 out-of-scope, 1 edge)", kicker="Artifacts & Demos")
    demos = [
        (
            "HR policy assistant",
            "Three synthesized HR policy documents · grounded refusals · no tools",
            ROOT / "demos" / "hr_policy",
        ),
        (
            "Ship-spares procurement assistant",
            "Catalogue CSV + two supplier PDFs · CSV lookup and calculator",
            ROOT / "demos" / "ship_spares",
        ),
    ]
    pipeline_diagram()
    for title, subtitle, path in demos:
        with st.container():
            st.subheader(title)
            st.caption(subtitle)
            report = path / "artifacts" / "report.md"
            run_file = path / "artifacts" / "run.json"
            if report.exists():
                text = report.read_text(encoding="utf-8")
                st.markdown(text[:1400] + ("\n\n..." if len(text) > 1400 else ""))
            if run_file.exists():
                payload = load_json(run_file)
                scorecards = payload.get("scorecards", [])
                if scorecards:
                    last = scorecards[-1]
                    bars = "".join(
                        f'<div class="catrow"><span style="width:96px">{k}</span><i><b style="width:{float(v) * 100:.0f}%"></b></i><span>{float(v):.0%}</span></div>'
                        for k, v in (last.get("category_scores") or {}).items()
                    )
                    st.markdown(
                        f'<div class="verdict"><div class="gauge" style="--p:{last["score"] * 100:.1f}"><span>{last["score"]:.0%}</span></div>'
                        f'<div><h3>{last.get("passed_cases", "?")}/{last.get("total_cases", "?")} cases passed</h3>'
                        f'<p>Committed demo run &middot; agent {last.get("agent_version", "")}</p></div>'
                        f'<div class="catbars">{bars}</div></div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"View all test case results & scores ({path.name})"):
                        render_scorecard_results(scorecards, f"demo_{path.name}")
            if path.exists():
                st.download_button(
                    f"Download {path.name} artifacts",
                    data=make_zip(path),
                    file_name=f"{path.name}.zip",
                    mime="application/zip",
                )


def _load_eval_bundle(selected: str, options: dict) -> dict:
    """Load agent, eval cases, stored scorecards and documents for the chosen agent."""
    definition_path, docs_dir = options[selected]
    artifacts = definition_path.parent
    documents = None
    if docs_dir:
        documents = load_documents([str(f) for f in sorted(docs_dir.iterdir()) if f.is_file()])
    elif selected == "Latest factory run":
        documents = st.session_state.factory_docs
    eval_file, score_file = artifacts / "eval_set.json", artifacts / "scorecards.json"
    cases = [EvalCase.from_dict(c) for c in load_json(eval_file)["cases"]] if eval_file.exists() else []
    stored = load_json(score_file) if score_file.exists() else []
    return {
        "agent": AgentDefinition.from_dict(load_json(definition_path)),
        "cases": cases,
        "stored": stored,
        "documents": documents or [],
    }


def comparison_view(before: dict, after: object) -> None:
    """Case-by-case before / after comparison of two evaluations."""
    after_d = after.to_dict() if hasattr(after, "to_dict") else after
    old = {c["case_id"]: c for c in before.get("cases", [])}
    rows, better, worse, same = [], 0, 0, 0
    for c in after_d.get("cases", []):
        prev = old.get(c["case_id"])
        new_score = float(c["judgment"]["score"])
        old_score = float(prev["judgment"]["score"]) if prev else None
        delta = None if old_score is None else new_score - old_score
        if delta is None or abs(delta) < 0.005:
            same += 1
        elif delta > 0:
            better += 1
        else:
            worse += 1
        rows.append(
            {
                "Case": c["case_id"],
                "Category": c["category"],
                "Before": "-" if old_score is None else f"{old_score:.0%}",
                "After": f"{new_score:.0%}",
                "Change": "new" if delta is None else f"{delta:+.0%}",
                "Result": "PASS" if c["passed"] else "FAIL",
                "Question": c["question"],
                "New answer": c["answer"],
                "Judge reason": c["judgment"]["reason"],
            }
        )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Before", f"{float(before.get('score', 0)):.1%}")
    m2.metric("After", f"{float(after_d['score']):.1%}", f"{float(after_d['score']) - float(before.get('score', 0)):+.1%}")
    m3.metric("Improved / Same", f"{better} / {same}")
    m4.metric("Regressed", str(worse))
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def evaluation_page(config: FactoryConfig, bundle: object) -> None:
    hero(
        "Evaluate & re-evaluate agents",
        "Inspect stored scores, re-run the judge on any agent, and compare before vs after.",
        kicker="Evaluation",
    )
    options = available_definitions()
    if not options:
        st.info("No agents found yet. Run the Factory or use a committed demo.")
        return
    selected = st.selectbox("Agent to evaluate", list(options), key="eval_agent")
    try:
        data = _load_eval_bundle(selected, options)
    except Exception as exc:
        st.error(f"Could not load evaluation data: {exc}")
        return
    agent, cases, stored = data["agent"], data["cases"], data["stored"]
    st.markdown(
        f'<span class="badge good">{agent.name} / {agent.version}</span>'
        f'<span class="badge info">{len(cases)} eval cases</span>'
        f'<span class="badge neutral">{len(stored)} stored iteration(s)</span>',
        unsafe_allow_html=True,
    )
    tab_stored, tab_re, tab_cases = st.tabs(["Stored evaluation", "Re-evaluate (live)", "Eval question set"])

    with tab_stored:
        if stored:
            final = stored[-1]
            m1, m2, m3 = st.columns(3)
            m1.metric("Final score", f"{final['score']:.1%}")
            m2.metric("Passed", f"{final['passed_cases']}/{final['total_cases']}")
            m3.metric("Iterations run", str(len(stored)))
            render_scorecard_results(stored, f"eval_stored_{selected}")
        else:
            st.info("No stored scorecards for this agent.")

    with tab_cases:
        if cases:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": c.id,
                            "Category": c.category,
                            "Question": c.question,
                            "Must refuse": "Yes" if c.expected_refusal else "No",
                            "Key facts": "; ".join(c.key_facts) or "-",
                            "Expected sources": ", ".join(c.expected_sources) or "-",
                        }
                        for c in cases
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No eval_set.json found next to this agent.")

    with tab_re:
        st.caption("Runs the agent on the eval questions again with the live judge, then compares with the stored result.")
        if not cases:
            st.info("This agent has no eval cases to re-run.")
        else:
            pick = st.multiselect(
                "Cases to re-evaluate (empty = first N)",
                [f"{c.id} · {c.category}" for c in cases],
                key=f"reeval_pick_{selected}",
            )
            limit = st.slider("If none picked, evaluate first N cases", 1, len(cases), min(6, len(cases)), key=f"reeval_n_{selected}")
            chosen = [c for c in cases if f"{c.id} · {c.category}" in pick] or cases[:limit]
            st.write(f"Will evaluate **{len(chosen)}** case(s). Uses your API keys and token budget.")
            if st.button("Re-evaluate now", type="primary", use_container_width=True, key=f"reeval_go_{selected}"):
                if require_keys(bundle):
                    bar = st.progress(0.0, text="Evaluating...")
                    try:
                        result = run_evaluation(
                            agent=agent,
                            cases=chosen,
                            bundle=bundle,
                            documents=data["documents"],
                            iteration=len(stored) + 1,
                            progress=lambda done, total: bar.progress(done / total, text=f"Evaluated {done}/{total}"),
                        )
                        st.session_state[f"reeval_result_{selected}"] = result.to_dict()
                        bar.empty()
                    except Exception as exc:
                        bar.empty()
                        st.error(f"Re-evaluation failed: {exc}")
            result = st.session_state.get(f"reeval_result_{selected}")
            if result:
                st.markdown('<div class="section-title">Before vs after</div>', unsafe_allow_html=True)
                comparison_view(stored[-1] if stored else {}, result)
                with st.expander("Full re-evaluation output (answers, sources, judge reasons)"):
                    render_scorecard_results([result], f"eval_new_{selected}")
                st.download_button(
                    "Download re-evaluation JSON",
                    data=json.dumps(result, indent=2),
                    file_name=f"reevaluation_{selected.replace(' ', '_')}.json",
                    mime="application/json",
                )


HELP_SECTIONS: dict[str, list[tuple[str, str]]] = {
    "Top bar & Settings": [
        ("Factory", "Build a new agent from a brief plus documents."),
        ("Evaluation", "View scores, re-run the judge, compare before vs after."),
        ("Chat Runner", "Chat with a generated agent."),
        ("Artifacts & Demos", "Pipeline diagram, two committed demo runs, reports, zip download."),
        ("Help", "This page."),
        ("Settings > Groq / Gemini model", "Which LLMs are used (Groq answers, Gemini judges)."),
        ("Settings > ready / missing badge", "Shows whether the API key was found in .env."),
        ("Settings > Pass target", "Optimizer stops once this score is reached (default 0.90)."),
        ("Settings > Max optimization iterations", "Maximum fix rounds (1-3)."),
        ("Settings > Generated eval cases", "How many test questions to create (20-40)."),
        ("Settings > Token budget", "Total token limit, protects cost and stops runaway loops."),
    ],
    "Factory": [
        ("Agent brief", "One paragraph describing the assistant you want."),
        ("Document folder", "PDF / CSV / TXT / MD / JSON files the agent answers from."),
        ("Interview & draft requirements", "LLM asks up to 5 questions, drafts requirements and runs the groundability check."),
        ("Approve requirements before generation", "ON = you review first (human checkpoint). OFF = unattended."),
        ("Clarifying question boxes", "Your answers. Leave blank for a conservative default."),
        ("Save answers & re-audit", "Re-checks requirements and groundability with your answers."),
        ("Build, test & optimize agent", "Runs the whole factory: generate, 20 evals, judge, optimize loop, report."),
        ("Narrow unsupported topics & continue", "Appears only if documents miss some topics; removes them and makes the agent refuse them."),
        ("Run end-to-end unattended", "Full run with no checkpoint."),
        ("Result tabs", "Test cases and scores, Agent JSON and prompt, Eval config, Failures, Changes, Full report."),
        ("Download all artifacts (.zip)", "Shown after a run; saves every output file."),
    ],
    "Evaluation": [
        ("Agent to evaluate", "Pick a demo or the latest factory run."),
        ("Stored evaluation tab", "Saved scores, tiles and per-case judge reasons."),
        ("Eval question set tab", "The 20 test questions with category, must-refuse and key facts."),
        ("Re-evaluate (live) tab", "Run the tests again with the live judge."),
        ("Case picker / first-N slider", "Choose which cases to re-run (fewer cases = fewer tokens)."),
        ("Re-evaluate now", "Re-answers and re-judges, then shows Before vs After."),
        ("Download re-evaluation JSON", "Saves the new result."),
    ],
    "Chat Runner": [
        ("Upload an agent_definition.json", "Load your own agent file."),
        ("Agent definition dropdown", "Choose a demo or the latest run."),
        ("Attach / override documents", "Documents for the agent (auto-loaded for demos)."),
        ("Badges", "Agent name and version, tools, top_k."),
        ("Chat box", "Ask a question; you get the answer, Sources, Tools and a Retrieved context expander."),
    ],
    "Artifacts & Demos": [
        ("Pipeline + RAG diagram", "The whole flow at a glance."),
        ("View all test case results", "All 20 cases as tiles plus a raw table."),
        ("Download <demo> artifacts", "Zips every output file of that demo."),
    ],
}


def help_page() -> None:
    hero("Help: what every button does", "A quick reference for every page and control in ForgeAI.", kicker="Help")
    tabs = st.tabs(list(HELP_SECTIONS))
    for tab, (name, rows) in zip(tabs, HELP_SECTIONS.items()):
        with tab:
            st.dataframe(
                pd.DataFrame(rows, columns=["Control", "What it does"]),
                use_container_width=True,
                hide_index=True,
                height=(len(rows) + 1) * 36 + 4,
            )


page, config, bundle = sidebar()
if page == "Factory":
    factory_page(config, bundle)
elif page == "Help":
    help_page()
elif page == "Evaluation":
    evaluation_page(config, bundle)
elif page == "Chat Runner":
    chat_page(config, bundle)
else:
    artifacts_page()


st.markdown(
    '<div class="forge-footer">Designed &amp; built by <b>Aditya Khatri</b> &middot; ForgeAI, the agent that builds agents</div>',
    unsafe_allow_html=True,
)
