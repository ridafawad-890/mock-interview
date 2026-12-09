
    st.rerun()


def handle_end_early() -> None:
    llm = GroqLLM(api_key, model)
    try:
        with st.status("📝 Report Agent: compiling final evaluation...", expanded=True) as status:
            generate_final_report(llm)
            status.update(label="Report ready", state="complete", expanded=False)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not generate the report: {exc}")
        return
    st.rerun()


# =========================================================================== rendering helpers
def render_scorecard(slot) -> None:
    ss = st.session_state
    with slot:
        st.subheader("📊 Live Rubric Scorecard")
        evals = ss.evaluations
        answered = len(evals)
        avg = averages(evals)
        prev = averages_excluding_last(evals) if answered >= 2 else None

        def delta(key):
            return round(avg[key] - prev[key], 1) if prev else None

        c1, c2, c3 = st.columns(3)
        c1.metric("Clarity", f"{avg['clarity_score']:.1f}", delta("clarity_score"))
        c2.metric("Depth", f"{avg['technical_depth_score']:.1f}", delta("technical_depth_score"))
        c3.metric("Relevance", f"{avg['relevance_score']:.1f}", delta("relevance_score"))

        if ss.started:
            shown = TOTAL_QUESTIONS if ss.finished else min(ss.question_count, TOTAL_QUESTIONS)
            st.progress(answered / TOTAL_QUESTIONS, text=f"Question {shown} of {TOTAL_QUESTIONS}")
        else:
            st.caption("Scores appear here once the interview starts.")

        if evals:
            latest = evals[-1]["evaluation"]
            with st.expander("💬 Latest Answer Feedback", expanded=True):
                st.markdown("**Strengths**")
                for s in latest["strengths"]:
                    st.markdown(f"- {s}")
                st.markdown("**Missing concepts**")
                if latest["missing_concepts"]:
                    st.markdown(" ".join(tag(c) for c in latest["missing_concepts"]))
                else:
                    st.markdown("_Nothing significant missed._")
                st.markdown("**Coaching hint**")
                st.info(latest["coaching_hint"])
                st.caption(f"Scores: {latest['clarity_score']} / {latest['technical_depth_score']} / "
                           f"{latest['relevance_score']}")


def render_report() -> None:
    ss = st.session_state
    rep = ss.report
    avg = averages(ss.evaluations)

    st.divider()
    st.header("🏁 Final Interview Report")
    banner = {"Ready": st.success, "Almost Ready": st.success,
              "Needs More Preparation": st.warning, "Not Ready Yet": st.error}[rep["verdict"]]
    banner(f"**Verdict: {rep['verdict']}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Readiness", f"{rep['readiness_score']}/100")
    m2.metric("Avg Clarity", f"{avg['clarity_score']:.1f}")
    m3.metric("Avg Depth", f"{avg['technical_depth_score']:.1f}")
    m4.metric("Avg Relevance", f"{avg['relevance_score']:.1f}")

    st.markdown(rep["executive_summary"])

    left, right = st.columns(2)
    with left:
        st.subheader("💪 Top Strengths")
        for s in rep["top_strengths"]:
            st.markdown(f"- {s}")
    with right:
        st.subheader("🎯 Action Plan")
        for i, s in enumerate(rep["action_plan"], 1):
            st.markdown(f"{i}. {s}")

    st.subheader("🧩 Skill Gap Breakdown")
    icons = {"Strong": "🟢", "Adequate": "🟡", "Needs Work": "🟠", "Critical Gap": "🔴"}
    for g in rep["skill_gaps"]:
        with st.expander(f"{icons.get(g['level'], '⚪')} {g['skill']} — {g['level']}"):
            st.markdown(f"**Evidence:** {g['evidence']}")
            st.markdown(f"**Recommendation:** {g['recommendation']}")

    freq = top_missing_concepts(ss.evaluations)
    if freq:
        st.subheader("🔎 Most Frequently Missed Concepts")
        st.markdown(" ".join(tag(f"{c} ×{n}") for c, n in freq))

    with st.expander("📋 Question-by-question breakdown"):
        for e in ss.evaluations:
            ev = e["evaluation"]
            st.markdown(f"**Q{e['question_number']}. {e['question']}**")
            st.markdown(f"> {e['answer']}")
            st.caption(f"Clarity {ev['clarity_score']} · Depth {ev['technical_depth_score']} · "
                       f"Relevance {ev['relevance_score']} — {ev['coaching_hint']}")

    st.download_button("⬇️ Download Report (Markdown)", data=ss.report_md,
                       file_name="mock_interview_report.md", mime="text/markdown",
                       type="primary")


# =========================================================================== main area
st.title("Interactive Mock Interviewer")
st.caption("Dual-agent interview: a Questioner adapts to a silent Evaluator's live rubric scores.")

ss = st.session_state
if not ss.started:
    st.info("👈 Configure the sidebar, upload your resume (PDF) and press **Start / Reset Interview**.")
else:
    for msg in ss.messages:
        with st.chat_message(msg["role"], avatar="🎤" if msg["role"] == "assistant" else None):
            st.markdown(msg["content"])

    if ss.finished:
        render_report()
    else:
        if ss.evaluations and st.button("🛑 End Interview & Generate Report"):
            if not api_key:
                st.error("An API key is needed to generate the report.")
            else:
                handle_end_early()

        answer = st.chat_input("Type your answer...", disabled=ss.finished)
        if answer:
            if not api_key:
                st.error("Please provide your GROQ_API_KEY in the sidebar.")
            else:
                handle_answer(answer)

render_scorecard(scorecard_slot)
