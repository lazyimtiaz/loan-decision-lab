"""Streamlit replay UI for the Loan Decision Lab.

This is a learning lab, not a tool for real lending.
"""

from __future__ import annotations

import streamlit as st

from decision_lab.replay import (
    Decision,
    case_view,
    decision_cost,
    empty_scoreboard,
    fact_table,
    load_models,
    load_test_cases,
    load_thresholds,
    model_calls,
    record_score,
    scoreboard_frame,
)

st.set_page_config(page_title="Loan Decision Lab", layout="wide")


@st.cache_resource
def cached_lab():
    test = load_test_cases()
    models = load_models()
    thresholds = load_thresholds()
    return test, models, thresholds


def init_state(n_cases: int) -> None:
    st.session_state.setdefault("case_index", 0)
    st.session_state.setdefault("decisions", {})
    st.session_state.setdefault("scoreboard", empty_scoreboard())
    st.session_state.setdefault("n_cases", n_cases)


def apply_decision(decision: Decision, view, calls) -> None:
    index = view.index
    if index in st.session_state.decisions:
        return
    outcome = view.outcome
    record_score(st.session_state.scoreboard, "you", decision, outcome)
    for call in calls:
        record_score(st.session_state.scoreboard, call.name, call.decision, outcome)
    record_score(st.session_state.scoreboard, "always_approve", "approve", outcome)
    st.session_state.decisions[index] = decision


def main() -> None:
    st.title("Loan Decision Lab")
    st.caption(
        "Learning lab only. These 1970s cases are not a tool for real lending decisions."
    )
    st.write(
        "A held-out case is shown without the repayment outcome. "
        "Choose approve or decline, then compare your cost with the models. "
        "Approving a bad loan costs 5. Declining a good loan costs 1."
    )

    try:
        test, models, thresholds = cached_lab()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    init_state(len(test))
    n_cases = len(test)

    left, right = st.columns([2, 1])
    with right:
        case_number = st.number_input(
            "Test case",
            min_value=1,
            max_value=n_cases,
            value=st.session_state.case_index + 1,
            step=1,
        )
        st.session_state.case_index = int(case_number) - 1
        if st.button("Next undecided case"):
            for offset in range(1, n_cases + 1):
                candidate = (st.session_state.case_index + offset) % n_cases
                if candidate not in st.session_state.decisions:
                    st.session_state.case_index = candidate
                    st.rerun()
        st.metric("Cases decided", len(st.session_state.decisions))
        st.metric("Test cases", n_cases)

    view = case_view(test, st.session_state.case_index)
    calls = model_calls(test, view.index, models=models, thresholds=thresholds)
    decided = view.index in st.session_state.decisions

    with left:
        st.subheader(f"Applicant facts · test case {view.index + 1}")
        facts = fact_table(view)
        left_facts, right_facts = st.columns(2)
        midpoint = (len(facts) + 1) // 2
        for column, chunk in (
            (left_facts, facts.iloc[:midpoint]),
            (right_facts, facts.iloc[midpoint:]),
        ):
            for row in chunk.itertuples(index=False):
                column.markdown(f"**{row.field}**")
                column.text(str(row.value))
                column.caption(row.meaning)
        st.caption(
            "The repayment outcome is hidden until you decide. "
            "`personal_status_sex` is omitted from this view and from the models."
        )

        if not decided:
            approve_col, decline_col = st.columns(2)
            if approve_col.button("Approve", type="primary", width="stretch"):
                apply_decision("approve", view, calls)
                st.rerun()
            if decline_col.button("Decline", width="stretch"):
                apply_decision("decline", view, calls)
                st.rerun()
        else:
            user_decision = st.session_state.decisions[view.index]
            st.success("Outcome revealed")
            st.write(f"Your decision: **{user_decision}**")
            st.write(f"Actual outcome: **{view.outcome}**")
            st.write(f"Your cost on this case: **{decision_cost(user_decision, view.outcome)}**")

            st.subheader("Model probabilities and decisions")
            for call in calls:
                st.write(
                    f"**{call.name.replace('_', ' ')}**: "
                    f"P(good) = {call.p_good:.3f}, "
                    f"threshold = {call.threshold:.2f}, "
                    f"decision = **{call.decision}**, "
                    f"cost = {decision_cost(call.decision, view.outcome)}"
                )

    st.subheader("Running scores")
    if st.session_state.decisions:
        st.dataframe(
            scoreboard_frame(st.session_state.scoreboard),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Default rate among approvals is the share of approved loans that later went bad. "
            "The table base rate is 30%."
        )
    else:
        st.info("Decide a case to start the scoreboard.")


if __name__ == "__main__":
    main()
