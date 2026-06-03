"""
app.py  —  Northwind Logistics AI Expense Pre-Review System
Streamlit UI with 6 views:
  1. New Submission    — pick employee, upload receipts, trigger review
  2. Submission Detail — verdict cards, override, audit trail
  3. History           — browse all submissions
  4. Policy Q&A        — ad-hoc questions against policy library
  5. Admin / Ingest    — re-index policies (admin only)
  6. Sidebar nav
"""

import json
import os
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── bootstrap ─────────────────────────────────────────────────────────────────
from db.persistence import (
    init_db, seed_employees_from_dir,
    get_all_employees, get_employee, upsert_employee,
    create_submission, get_submissions, get_submission,
    update_submission_status, save_line_item, get_line_items,
    save_override, get_overrides, get_all_overrides_for_submission,
)
from review.receipt_parser import parse_receipt
from review.verdict_engine import get_verdict, answer_policy_question

st.set_page_config(
    page_title="Northwind Expense Review",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DATA_DIR   = Path(__file__).parent / "data"

# Init DB and seed employees once per session
@st.cache_resource
def bootstrap():
    init_db()
    seeded = seed_employees_from_dir(DATA_DIR / "submissions")
    return seeded

bootstrap()


# ── colour helpers ────────────────────────────────────────────────────────────
VERDICT_COLORS = {
    "compliant":  ("#d1fae5", "#065f46", "✅"),
    "flagged":    ("#fef9c3", "#854d0e", "⚠️"),
    "rejected":   ("#fee2e2", "#991b1b", "❌"),
    "ambiguous":  ("#e0e7ff", "#3730a3", "❓"),
}

def verdict_badge(verdict: str) -> str:
    bg, fg, icon = VERDICT_COLORS.get(verdict, ("#f3f4f6", "#374151", "❔"))
    return (
        f'<span style="background:{bg};color:{fg};padding:3px 10px;'
        f'border-radius:12px;font-weight:600;font-size:0.82rem">{icon} {verdict.upper()}</span>'
    )

def conf_bar(confidence: float) -> str:
    pct = int(confidence * 100)
    color = "#10b981" if confidence >= 0.7 else "#f59e0b" if confidence >= 0.4 else "#ef4444"
    return (
        f'<div style="background:#e5e7eb;border-radius:6px;height:8px;width:120px;display:inline-block;vertical-align:middle">'
        f'<div style="background:{color};width:{pct}%;height:8px;border-radius:6px"></div></div>'
        f' <small style="color:#6b7280">{pct}%</small>'
    )


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧾 Northwind\nExpense Review")
    st.divider()
    page = st.radio(
        "Navigation",
        ["📋 New Submission", "📂 History", "🔍 Policy Q&A", "⚙️ Admin"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("AI-assisted pre-review. Human reviewer makes the final call.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: NEW SUBMISSION
# ══════════════════════════════════════════════════════════════════════════════
if page == "📋 New Submission":
    st.title("📋 New Expense Submission")

    employees = get_all_employees()

    # ── employee selection / creation ─────────────────────────────────────────
    col1, col2 = st.columns([2, 1])
    with col1:
        mode = st.radio("Employee", ["Select existing", "Create new"], horizontal=True)

    if mode == "Select existing":
        if not employees:
            st.warning("No employees seeded yet. Run the ingestion or add employees.")
            st.stop()
        emp_options = {f"{e['name']} ({e.get('department','')})": e["id"] for e in employees}
        selected_label = st.selectbox("Select employee", list(emp_options.keys()))
        emp_id = emp_options[selected_label]
        employee = get_employee(emp_id)
    else:
        with st.form("new_emp_form"):
            c1, c2 = st.columns(2)
            new_name   = c1.text_input("Full Name*")
            new_email  = c2.text_input("Email")
            new_grade  = c1.selectbox("Grade", [str(i) for i in range(1, 11)])
            new_dept   = c2.text_input("Department")
            new_mgr    = c1.text_input("Manager")
            new_purp   = st.text_input("Trip Purpose*")
            d1, d2     = st.columns(2)
            new_start  = d1.text_input("Trip Start (YYYY-MM-DD)")
            new_end    = d2.text_input("Trip End   (YYYY-MM-DD)")
            if st.form_submit_button("Create Employee"):
                if not new_name or not new_purp:
                    st.error("Name and Trip Purpose are required.")
                else:
                    emp_id = upsert_employee({
                        "name": new_name, "email": new_email,
                        "grade": new_grade, "department": new_dept,
                        "manager": new_mgr, "trip_purpose": new_purp,
                        "trip_start": new_start, "trip_end": new_end,
                    })
                    st.success(f"Employee created: {new_name}")
                    employee = get_employee(emp_id)
        if "employee" not in dir():
            st.stop()

    # ── show employee summary ─────────────────────────────────────────────────
    if employee:
        with st.expander("Employee details", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.metric("Name",       employee.get("name"))
            c2.metric("Grade",      employee.get("grade"))
            c3.metric("Department", employee.get("department"))
            c1.metric("Manager",    employee.get("manager") or "—")
            c2.metric("Trip Start", employee.get("trip_start") or "—")
            c3.metric("Trip End",   employee.get("trip_end") or "—")
            st.info(f"**Trip purpose:** {employee.get('trip_purpose') or '—'}")

    # ── receipt upload ────────────────────────────────────────────────────────
    st.subheader("Upload Receipts")
    uploaded = st.file_uploader(
        "Drop receipts here (PDF, JPG, PNG, TXT)",
        type=["pdf", "jpg", "jpeg", "png", "txt"],
        accept_multiple_files=True,
    )

    if uploaded and employee:
        if st.button("🚀 Start AI Pre-Review", type="primary"):
            sub_id = create_submission(employee["id"])
            st.session_state["active_submission"] = sub_id

            progress = st.progress(0, text="Processing receipts…")
            for i, f in enumerate(uploaded):
                progress.progress((i) / len(uploaded), text=f"Parsing {f.name}…")
                file_bytes = f.read()

                # Parse receipt
                with st.spinner(f"Extracting data from {f.name}…"):
                    receipt = parse_receipt(file_bytes, f.name)

                # Get verdict
                with st.spinner(f"Reviewing {f.name} against policies…"):
                    verdict = get_verdict(receipt, employee, persist_dir=CHROMA_DIR)

                # Persist
                save_line_item(sub_id, f.name, receipt, verdict)
                progress.progress((i + 1) / len(uploaded), text=f"Done: {f.name}")

            update_submission_status(sub_id, "reviewed")
            progress.empty()
            st.success("✅ Pre-review complete!")
            st.session_state["view_submission"] = sub_id

    # ── auto-navigate to results ───────────────────────────────────────────────
    if "view_submission" in st.session_state:
        sub_id = st.session_state.pop("view_submission")
        st.info("Scroll down to see results, or go to **📂 History** to find this submission.")
        # Show inline results
        st.divider()
        st.subheader("Pre-Review Results")
        items = get_line_items(sub_id)
        for item in items:
            _render_line_item(item) if "render_line_item" in dir() else None

        # Inline render (defined below won't be available, so render here)
        for item in items:
            v = item["verdict"]
            bg, fg, icon = VERDICT_COLORS.get(v, ("#f3f4f6", "#374151", "❔"))
            with st.container():
                st.markdown(
                    f'<div style="border-left:4px solid {fg};padding:12px 16px;'
                    f'background:{bg};border-radius:0 8px 8px 0;margin-bottom:8px">',
                    unsafe_allow_html=True,
                )
                hcol1, hcol2, hcol3, hcol4 = st.columns([3, 2, 2, 2])
                hcol1.markdown(f"**{item['filename']}**")
                hcol2.markdown(verdict_badge(v), unsafe_allow_html=True)
                hcol3.markdown(
                    f"{'💲' if item['amount'] else ''}{item['amount'] or '—'} {item.get('currency','')}"
                )
                hcol4.markdown(conf_bar(item.get("confidence", 0)), unsafe_allow_html=True)

                with st.expander("Reasoning & Citations"):
                    st.markdown(f"**Category:** {item.get('category','—')}")
                    st.markdown(f"**Reasoning:** {item.get('reasoning','—')}")
                    for cl in item.get("cited_clauses", []):
                        st.markdown(
                            f'> **{cl["doc_id"]} {cl["section"]}** — _{cl["quote"]}_'
                        )
                    if item.get("low_retrieval"):
                        st.warning("⚠️ Low retrieval confidence — policy coverage may be incomplete.")

                    # Override form
                    with st.form(f"override_{item['id']}"):
                        oc1, oc2 = st.columns([1, 3])
                        new_v = oc1.selectbox(
                            "Override verdict",
                            ["compliant", "flagged", "rejected", "ambiguous"],
                            index=["compliant","flagged","rejected","ambiguous"].index(v),
                            key=f"ov_{item['id']}",
                        )
                        comment = oc2.text_input("Reviewer comment", key=f"cm_{item['id']}")
                        reviewer = st.text_input("Your name", key=f"rv_{item['id']}")
                        if st.form_submit_button("💾 Save Override"):
                            save_override(item["id"], reviewer, new_v, comment)
                            st.success("Override saved.")

                st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 History":
    st.title("📂 Submission History")

    employees = get_all_employees()

    # ── filters ───────────────────────────────────────────────────────────────
    fc1, fc2 = st.columns([2, 2])
    emp_filter = fc1.selectbox(
        "Filter by employee",
        ["All"] + [f"{e['name']} ({e['id']})" for e in employees],
    )
    emp_id_filter = None
    if emp_filter != "All":
        emp_id_filter = emp_filter.split("(")[-1].rstrip(")")

    subs = get_submissions(emp_id_filter)

    if not subs:
        st.info("No submissions yet.")
        st.stop()

    # ── submission table ──────────────────────────────────────────────────────
    for sub in subs:
        items  = get_line_items(sub["id"])
        n_flag = sum(1 for i in items if i["verdict"] in ("flagged", "rejected"))
        status_color = "#ef4444" if n_flag else "#10b981"

        with st.expander(
            f"🗂️  {sub.get('employee_name','?')}  ·  "
            f"{sub['created_at'][:10]}  ·  "
            f"{len(items)} receipts  ·  "
            f"{'⚠️ ' + str(n_flag) + ' issues' if n_flag else '✅ Clean'}",
            expanded=False,
        ):
            st.caption(f"Submission ID: `{sub['id']}`  |  Status: **{sub['status']}**")

            for item in items:
                v = item["verdict"]
                bg, fg, icon = VERDICT_COLORS.get(v, ("#f3f4f6", "#374151", "❔"))
                col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
                col1.markdown(f"**{item['filename']}**")
                col2.markdown(verdict_badge(v), unsafe_allow_html=True)
                col3.write(f"{item.get('amount','—')} {item.get('currency','')}")
                col4.markdown(conf_bar(item.get("confidence", 0)), unsafe_allow_html=True)

                with st.expander(f"Details — {item['filename']}", expanded=False):
                    st.markdown(f"**Vendor:** {item.get('vendor','—')}  |  **Date:** {item.get('date','—')}")
                    st.markdown(f"**Category:** {item.get('category','—')}")
                    st.markdown(f"**Reasoning:** {item.get('reasoning','—')}")

                    for cl in item.get("cited_clauses", []):
                        st.markdown(f'> **{cl["doc_id"]} {cl["section"]}** — _{cl["quote"]}_')

                    # Show overrides
                    overrides = get_overrides(item["id"])
                    if overrides:
                        st.divider()
                        st.markdown("**Override audit trail:**")
                        for ov in overrides:
                            st.markdown(
                                f"- `{ov['created_at'][:16]}` — **{ov['reviewer'] or 'Reviewer'}** "
                                f"changed to `{ov['new_verdict']}`: _{ov['comment']}_"
                            )

                    # Override form
                    with st.form(f"hist_override_{item['id']}"):
                        oc1, oc2 = st.columns([1, 3])
                        new_v   = oc1.selectbox("Override", ["compliant","flagged","rejected","ambiguous"],
                                               key=f"hov_{item['id']}")
                        comment = oc2.text_input("Comment", key=f"hcm_{item['id']}")
                        rev     = st.text_input("Reviewer name", key=f"hrv_{item['id']}")
                        if st.form_submit_button("💾 Save Override"):
                            save_override(item["id"], rev, new_v, comment)
                            st.success("Override saved.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: POLICY Q&A
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Policy Q&A":
    st.title("🔍 Policy Q&A")
    st.markdown(
        "Ask any question about Northwind's policy library. "
        "The system will decline questions outside the policy library."
    )

    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []

    # suggested questions
    suggestions = [
        "What is the meal per diem for domestic travel?",
        "Can I book business class on a 12-hour flight?",
        "What receipts are required for lodging claims?",
        "Is alcohol ever reimbursable?",
        "What is the approval threshold for a $3,500 expense?",
    ]
    with st.expander("💡 Suggested questions"):
        for s in suggestions:
            if st.button(s, key=f"sug_{s}"):
                st.session_state["qa_input"] = s

    question = st.text_input(
        "Your question",
        placeholder="e.g. What is the hotel rate cap for New York?",
        key="qa_input",
    )

    if st.button("🔎 Ask", type="primary") and question.strip():
        with st.spinner("Searching policy library…"):
            result = answer_policy_question(question, persist_dir=CHROMA_DIR)
        st.session_state["qa_history"].insert(0, {"q": question, "r": result})

    # render history
    for item in st.session_state["qa_history"]:
        r = item["r"]
        st.markdown(f"**Q: {item['q']}**")
        if r["refused"]:
            st.error("🚫 This question is outside the policy library. I cannot fabricate an answer.")
        else:
            st.markdown(r["answer"])
            with st.expander("📎 Source chunks"):
                for c in r.get("chunks", []):
                    st.markdown(
                        f"**{c['doc_id']} §{c['section_num']} — {c['section_title']}**  "
                        f"_(similarity: {c['similarity_score']:.2f})_"
                    )
                    st.caption(c["text"][:400])
        st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ADMIN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Admin":
    st.title("⚙️ Admin — Policy Ingestion")
    st.markdown(
        "Re-index policy documents into ChromaDB. "
        "Run this once after uploading new PDFs to `data/policies/`."
    )

    from ingest.embed_store import collection_stats
    try:
        stats = collection_stats(CHROMA_DIR)
        st.metric("Chunks in vector store", stats["count"])
    except Exception as e:
        st.warning(f"Could not connect to ChromaDB: {e}")
        stats = {"count": 0}

    st.divider()

    policies_dir = DATA_DIR / "policies"
    pdfs = list(policies_dir.glob("*.pdf")) if policies_dir.exists() else []
    st.markdown(f"**Policy PDFs found in `data/policies/`:** {len(pdfs)}")
    for p in pdfs:
        st.caption(f"• {p.name}")

    if st.button("🔄 Re-index policies", type="primary"):
        if not pdfs:
            st.error("No PDF files found in data/policies/")
        else:
            from ingest.chunk_policies import chunk_all_policies
            from ingest.embed_store import upsert_chunks

            with st.spinner("Chunking and embedding policies…"):
                chunks = chunk_all_policies(policies_dir)
                added  = upsert_chunks(chunks, persist_dir=CHROMA_DIR)

            st.success(f"✅ Indexed {added} new chunks. Total: {collection_stats(CHROMA_DIR)['count']}")

    st.divider()
    st.subheader("Seed Employees")
    if st.button("Re-seed employees from data/submissions/"):
        n = seed_employees_from_dir(DATA_DIR / "submissions")
        st.success(f"Seeded {n} employees.")
