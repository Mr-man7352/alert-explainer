"""Streamlit dashboard (blueprint §3, §9; Day 13): ``make ui`` (with ``make api``) or
``docker compose up``, then http://localhost:8501.

Pages by role, all served by the API (the dashboard holds no data of its own):

- **Alerts** (everyone): filter, page through, open an alert. Viewers and admins see the
  manager view; analysts also get the analyst view and the pseudonymised alert, can
  (re)generate an explanation, and can reveal identities after confirming a reason. A reveal is
  fetched once, kept only in the server-side session, cleared on hide, on opening another
  alert and on sign-out, and audited by the API.
- **Audit log** and **System** (admins): the append-only log with the hash-chain check, and the
  API's metrics.

Everything the model wrote is shown as escaped text: Markdown links and images in an
explanation would render (an image is a tracking pixel), and the validator is a second line of
defence here, not the only one. HTML is never enabled.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from alert_explainer.ui import client as api

PAGE_SIZE = 20
SEVERITIES = ["Low", "Medium", "High", "Critical"]
FAMILIES = ["BruteForce", "Bot", "DDoS", "DoS", "Other-rare", "PortScan", "WebAttack"]
SEVERITY_COLOUR = {"Low": "blue", "Medium": "orange", "High": "red", "Critical": "violet"}
AUDIT_ACTIONS = [
    "auth.login", "auth.login_failed", "authz.denied", "alert.list", "alert.view",
    "alert.reveal", "alert.explain", "alerts.import", "detect.run", "audit.read",
    "user.create", "user.update", "retention.run",
]  # fmt: skip
ROLE_TEXT = {
    "viewer": "Viewer: alert list and the plain-English manager view (identities pseudonymised).",
    "analyst": "Analyst: manager and analyst views, (re)explain, reveal identities (audited).",
    "admin": "Admin: alert list, audit log and system metrics. No analyst view, no reveals.",
}
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def plain(text: Any) -> str:
    """Untrusted text → Markdown that renders exactly as written (no links, images, emphasis)."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def severity_badge(severity: str) -> str:
    colour = SEVERITY_COLOUR.get(severity, "gray")
    return f":{colour}[**{plain(severity)}**]"


# --------------------------------------------------------------------------- session


def client() -> api.ApiClient:
    return api.ApiClient(api.make_http(api.api_url()), st.session_state.get("token"))


def sign_out(message: str | None = None) -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if message:
        st.session_state["flash"] = message


def friendly(e: api.ApiError) -> str:
    if e.status == 403:
        return "Your role cannot do that."
    if e.status == 429:
        return "Too many requests. Wait a minute and try again."
    if e.status in (503, 504):
        return f"The service is unavailable: {e.detail}"
    if e.status == 404:
        return "Not found."
    return f"The API refused the request ({e.status}): {e.detail}"


def call(fn: Callable[..., Any], *args: Any, **kw: Any) -> Any:
    """Run an API call; an expired or revoked token signs the user out."""
    try:
        return fn(*args, **kw)
    except api.ApiError as e:
        if e.unauthorised:
            sign_out("Your session has expired or was revoked. Please sign in again.")
            st.rerun()
        st.error(friendly(e))
        return None


# --------------------------------------------------------------------------- login


def login_page() -> None:
    st.title("Alert Explainer")
    st.caption(
        "Network alerts explained in plain English. The ML model detects, the LLM only "
        "explains, and deterministic code sets the severity."
    )
    flash = st.session_state.pop("flash", None)
    if flash:
        st.info(flash)
    with st.form("login"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Sign in")
    if not submitted:
        return
    c = api.ApiClient(api.make_http(api.api_url()))
    name = username.strip().lower()
    try:
        data = c.login(name, password)
    except api.ApiError as e:
        st.error("Incorrect username or password" if e.status in (401, 422) else friendly(e))
        return
    st.session_state.update(
        token=data["access_token"],
        role=data["role"],
        username=name,
        expires_at=time.time() + int(data["expires_in"]),
    )
    st.rerun()


# --------------------------------------------------------------------------- alerts


def alerts_page(c: api.ApiClient) -> None:
    st.header("Alerts")
    left, middle, right = st.columns(3)
    severity = left.selectbox("Severity", ["All", *SEVERITIES], key="f_severity")
    family = middle.selectbox("Family", ["All", *FAMILIES], key="f_family")
    page = int(right.number_input("Page", min_value=1, value=1, step=1, key="f_page"))
    data = call(
        c.alerts,
        None if severity == "All" else severity,
        None if family == "All" else family,
        page,
        PAGE_SIZE,
    )
    if data is None:
        return
    items = data["items"]
    pages = max(1, math.ceil(data["total"] / PAGE_SIZE))
    st.caption(f"{data['total']} alerts · page {data['page']} of {pages}")
    if not items:
        st.info("No alerts match these filters.")
        return
    table = pd.DataFrame(
        [
            {
                "Alert": i["alert_id"],
                "Time": i["timestamp"],
                "Family": i["family"],
                "Severity": i["severity"],
                "Confidence": round(i["confidence"], 3),
                "Affected": i["affected"],
                "Port": f"{i['dst_port']}/{i['protocol']}",
                "Explained": "yes" if i["explained"] else "no",
            }
            for i in items
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")
    labels = {i["alert_id"]: f"{i['alert_id']} · {i['family']} · {i['severity']}" for i in items}
    chosen = st.selectbox(
        "Open an alert", list(labels), format_func=lambda k: labels[k], key="chosen_alert"
    )
    if chosen:
        st.divider()
        alert_detail(c, chosen)


def _revealed_for(alert_id: str) -> dict[str, Any] | None:
    held = st.session_state.get("revealed")
    if held and held["alert_id"] != alert_id:  # another alert was opened: drop the identities
        st.session_state.pop("revealed", None)
        return None
    return held["detail"] if held else None


def alert_detail(c: api.ApiClient, alert_id: str) -> None:
    role = st.session_state["role"]
    detail = _revealed_for(alert_id) if role == "analyst" else None
    if detail is None:
        detail = call(c.alert, alert_id)
        if detail is None:
            return
    a = detail["alert"]
    st.subheader(f"{a['alert_id']} · {a['family']}")
    cols = st.columns(4)
    cols[0].markdown(f"**Severity**  \n{severity_badge(a['severity'])}")
    cols[1].metric("Confidence", f"{a['confidence']:.0%}")
    cols[2].metric("Affected asset", a["affected"] or "–")
    cols[3].metric("Port", f"{a['dst_port']}/{a['protocol']}")
    st.caption(f"Detected at {a['timestamp'] or 'unknown time'} (capture time).")
    if detail.get("revealed"):
        st.warning(
            f"Real identities shown for {len(detail['revealed_tokens'])} token(s): "
            f"{', '.join(detail['revealed_tokens']) or 'none'}. This reveal is recorded in the "
            "audit log under your name."
        )

    if detail["explanation"] is None:
        st.info(
            "Not explained yet."
            + (
                " Generate an explanation below."
                if role == "analyst"
                else " An analyst can generate one."
            )
        )
    elif role == "analyst":
        tab_m, tab_a, tab_d = st.tabs(["Manager view", "Analyst view", "Alert data"])
        with tab_m:
            manager_view(detail["manager"])
        with tab_a:
            analyst_view(detail["analyst"])
        with tab_d:
            st.json(detail["alert_data"] or {}, expanded=False)
        explanation_meta(detail["explanation"])
    else:
        manager_view(detail["manager"])
        explanation_meta(detail["explanation"])

    if role == "analyst":
        analyst_actions(c, alert_id, detail)


def manager_view(m: dict[str, Any] | None) -> None:
    if not m:
        return
    st.markdown(f"#### {plain(m['headline'])}")
    st.markdown(f"**What happened.** {plain(m['what_happened'])}")
    st.markdown(f"**Business impact.** {plain(m['business_impact'])}")
    st.markdown(f"**Recommended action.** {plain(m['recommended_action'])}")
    st.markdown(f"**Severity:** {severity_badge(m['severity_echo'])}")


def analyst_view(a: dict[str, Any] | None) -> None:
    if not a:
        return
    st.markdown(plain(a["summary"]))
    st.markdown(f"**ATT&CK technique:** {plain(a['technique_id'])} {plain(a['technique_name'])}")
    st.markdown("**Evidence**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Feature": e["feature"],
                    "Value": e["value"],
                    "Why it matters": e["why_it_matters"],
                }
                for e in a["evidence"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("**Investigation steps**")
    st.markdown("\n".join(f"{i}. {plain(s)}" for i, s in enumerate(a["investigation_steps"], 1)))
    st.markdown(f"**False-positive considerations.** {plain(a['false_positive_considerations'])}")


def explanation_meta(e: dict[str, Any]) -> None:
    if e["source"] == "llm":
        how = (
            "the local model's answer, which passed every validator check first time"
            if not e["first_attempt_failures"]
            else f"the local model's answer after one retry (first attempt failed: "
            f"{', '.join(e['first_attempt_failures'])})"
        )
    else:
        failed = ", ".join(e["first_attempt_failures"]) or "no LLM configured"
        how = f"the deterministic template (the model's answer was not used: {failed})"
    st.caption(
        f"Shown: {how}. Model {e['model'] or 'none'} · prompt {e['prompt_version']} "
        f"({e['prompt_hash']}) · {e['attempts']} attempt(s) · {e['latency_s']:.1f} s · "
        f"created {e['created_at'][:19]}"
    )


def analyst_actions(c: api.ApiClient, alert_id: str, detail: dict[str, Any]) -> None:
    st.markdown("##### Actions")
    left, right = st.columns(2)
    with left:
        label = "Generate explanation" if detail["explanation"] is None else "Re-explain"
        if st.button(label, key=f"explain:{alert_id}"):
            with st.spinner("Asking the local model (this can take a minute or two)…"):
                result = call(c.explain, alert_id, "analyst")
            if result is not None:
                st.session_state.pop("revealed", None)
                st.toast(f"Explanation stored ({result['explanation']['source']})")
                st.rerun()
    with right:
        if detail.get("revealed"):
            if st.button("Hide identities", key=f"hide:{alert_id}"):
                st.session_state.pop("revealed", None)
                st.rerun()
            return
        confirm = st.checkbox(
            "I need the real identities for this investigation (the reveal is audited)",
            key=f"confirm:{alert_id}",
        )
        if st.button("Reveal identities", key=f"reveal:{alert_id}", disabled=not confirm):
            revealed = call(c.alert, alert_id, reveal=True)
            if revealed is not None:
                st.session_state["revealed"] = {"alert_id": alert_id, "detail": revealed}
                st.rerun()


# --------------------------------------------------------------------------- admin pages


def audit_page(c: api.ApiClient) -> None:
    st.header("Audit log")
    st.caption(
        "Append-only and hash-chained: each entry's hash covers the previous one, so an edit "
        "anywhere breaks the chain from that entry on."
    )
    left, middle, right = st.columns(3)
    action = left.selectbox("Action", ["All", *AUDIT_ACTIONS], key="a_action")
    username = middle.text_input("Username", key="a_user", max_chars=64).strip().lower()
    page = int(right.number_input("Page", min_value=1, value=1, step=1, key="a_page"))
    if st.button("Verify hash chain", key="verify"):
        v = call(c.audit_verify)
        if v is not None:
            if v["ok"]:
                st.success(f"Chain intact: {v['entries']} entries checked.")
            else:
                st.error(f"Chain broken at entry {v['first_bad_id']}: {v['reason']}")
    data = call(c.audit, page, 50, None if action == "All" else action, username or None)
    if data is None:
        return
    st.caption(f"{data['total']} entries · page {data['page']}")
    rows = [
        {
            "ID": e["id"],
            "Time (UTC)": e["ts"][:19],
            "User": e["username"],
            "Role": e["role"],
            "Action": e["action"],
            "Resource": e["resource_id"],
            "Validator": e["validator_result"],
            "Model": e["model_version"],
            "Detail": json.dumps(e["detail"], ensure_ascii=False)[:200],
        }
        for e in data["items"]
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No entries match.")


def _counts(title: str, counts: dict[str, int], order: list[str] | None = None) -> None:
    st.markdown(f"**{title}**")
    if not counts:
        st.caption("none yet")
        return
    keys = [k for k in (order or sorted(counts)) if k in counts] + [
        k for k in counts if order and k not in order
    ]
    frame = pd.DataFrame({"count": [counts[k] for k in keys]}, index=pd.Index(keys, name=title))
    chart, table = st.columns([3, 2])
    chart.bar_chart(frame, horizontal=True, height=40 + 32 * len(keys))
    table.dataframe(frame, width="stretch")


def system_page(c: api.ApiClient) -> None:
    st.header("System")
    m = call(c.metrics)
    if m is None:
        return
    ex = m["explanations"]
    cols = st.columns(4)
    cols[0].metric("Alerts", m["alerts"]["total"])
    cols[1].metric("Explanations", ex["total"])
    rate = ex["shown_validator_pass_rate"]
    cols[2].metric("Shown answers passing the validator", "–" if rate is None else f"{rate:.0%}")
    median = ex["llm_latency_s_median"]
    cols[3].metric("Median LLM explanation", "–" if median is None else f"{median:.0f} s")
    _counts("Alerts by severity", m["alerts"]["by_severity"], SEVERITIES)
    _counts("Alerts by family", m["alerts"]["by_family"])
    _counts("Explanations by source", ex["by_source"], ["llm", "template"])
    _counts("First-attempt validator failures", ex["first_attempt_failures"])
    st.caption(
        f"Vault entries {m['vault_entries']} · audit entries {m['audit_entries']} · users "
        + ", ".join(f"{k} {v}" for k, v in sorted(m["users_by_role"].items()))
    )


# --------------------------------------------------------------------------- app


def main() -> None:
    st.set_page_config(page_title="Alert Explainer", page_icon="🛡️", layout="wide")
    if "token" not in st.session_state:
        login_page()
        return
    if time.time() >= st.session_state.get("expires_at", 0):
        sign_out("Your session has expired. Please sign in again.")
        st.rerun()
    role = st.session_state["role"]
    c = client()
    with st.sidebar:
        st.markdown(f"**{plain(st.session_state['username'])}** · {role}")
        st.caption(ROLE_TEXT.get(role, ""))
        left = max(0, int(st.session_state["expires_at"] - time.time()) // 60)
        st.caption(f"Session ends in about {left} min.")
        pages = ["Alerts"] + (["Audit log", "System"] if role == "admin" else [])
        page = st.radio("Page", pages, key="nav")
        if st.button("Sign out", key="signout"):
            sign_out("Signed out.")
            st.rerun()
    if page == "Audit log":
        audit_page(c)
    elif page == "System":
        system_page(c)
    else:
        alerts_page(c)


if __name__ == "__main__":  # `streamlit run` (and AppTest) execute the file as __main__
    main()
