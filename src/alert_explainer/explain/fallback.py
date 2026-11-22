"""Deterministic template explanation (blueprint §7.5; Day 9).

Built only from the LLM payload and the retrieved ATT&CK names, so it can never contradict the
detection and always passes the validator (a unit test checks this for every family). It is what
users see whenever the LLM's answer fails validation, or when no LLM is configured.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from alert_explainer.explain.retrieve import SERVICES, TechniqueRef
from alert_explainer.explain.schemas import AnalystView, Evidence, Explanation, ManagerView

# family → (short plain name, what it is in plain words)
PLAIN: dict[str, tuple[str, str]] = {
    "DoS": ("denial-of-service", "a flood of requests trying to overwhelm one service so it stops responding"),
    "DDoS": ("distributed denial-of-service", "a flood of traffic trying to swamp the network connection"),
    "PortScan": ("port scan", "someone checking which network services are open, which is often the first step before an attack"),
    "BruteForce": ("password-guessing", "repeated login attempts that try to guess a password"),
    "WebAttack": ("web application attack", "malicious requests aimed at a website or web application"),
    "Bot": ("possible botnet", "a computer that may be infected and taking orders from an outside controller"),
    "Other-rare": ("unusual attack", "rare traffic that resembles a less common kind of attack"),
}  # fmt: skip
IMPACT: dict[str, str] = {
    "DoS": "The targeted service could slow down or stop for staff and customers.",
    "DDoS": "The network link could be saturated, cutting off services that depend on it.",
    "PortScan": "On its own nothing is damaged, but the attacker learns which services they could target next.",
    "BruteForce": "If a password is guessed, an attacker could log in and act as that user.",
    "WebAttack": "A successful attack could expose or change data held by the web application.",
    "Bot": "An infected computer can steal data or be used to attack others.",
    "Other-rare": "The impact is unclear until an analyst confirms what the traffic is.",
}  # fmt: skip
ACTION: dict[str, str] = {
    "DoS": "Ask the security team to confirm the flood and, if it is real, block or rate-limit the source.",
    "DDoS": "Ask the security team to confirm the flood and contact the network provider about filtering it.",
    "PortScan": "Ask the security team to check where the scan came from and block it if it is not authorised.",
    "BruteForce": "Ask the security team to block the source and check whether any login succeeded.",
    "WebAttack": "Ask the security team to check the web server logs and block the source if the requests are malicious.",
    "Bot": "Ask the security team to check the computer for infection and isolate it if needed.",
    "Other-rare": "Ask the security team to review this alert before taking any action.",
}  # fmt: skip
STEPS: dict[str, tuple[str, ...]] = {
    "DoS": (
        "Check the request rate and response times on {asset} around {when}.",
        "Identify the sources sending the most requests to port {port} and compare them with normal clients.",
        "Rate-limit or block the offending sources at the firewall or load balancer if the flood is confirmed.",
    ),
    "DDoS": (
        "Measure inbound traffic volume to {asset} around {when} and compare it with the usual baseline.",
        "List the top source addresses and check whether many sources target port {port} at once.",
        "Engage upstream filtering or the network provider if the link is saturated.",
    ),
    "PortScan": (
        "List every port {src} contacted on {asset} and nearby hosts in the same time window.",
        "Check whether {src} is an authorised scanner (for example a vulnerability-management tool).",
        "Look for follow-up connections from {src} to any service the scan found open.",
    ),
    "BruteForce": (
        "Review authentication logs on {asset} for failed and successful logins from {src} around {when}.",
        "Check whether any account on port {port} was logged into successfully after the failures.",
        "Block {src} and reset the password of any account that may have been guessed.",
    ),
    "WebAttack": (
        "Review the web server and application logs on {asset} for requests from {src} around {when}.",
        "Look for injection or script payloads in the request parameters and any error responses.",
        "Check the application database and sessions for signs of unauthorised access.",
    ),
    "Bot": (
        "Inspect {asset} for unknown processes and scheduled tasks making outbound web requests.",
        "Check how regularly {asset} contacts the remote address; fixed intervals suggest beaconing.",
        "Isolate {asset} from the network if the beaconing is confirmed, and collect evidence first.",
    ),
    "Other-rare": (
        "Review all traffic between {src} and {asset} around {when}.",
        "Compare the flow with known attack patterns for the listed candidate techniques.",
        "Escalate to a senior analyst before taking containment action.",
    ),
}
FALSE_POSITIVES: dict[str, str] = {
    "DoS": "Load tests, backup jobs or a sudden rise in genuine demand can look like a flood.",
    "DDoS": "Large legitimate events, content updates or misconfigured clients can produce similar volume.",
    "PortScan": "Authorised vulnerability scanners and network-monitoring tools scan ports routinely.",
    "BruteForce": "A misconfigured script or a user repeatedly mistyping a password can cause many failed logins.",
    "WebAttack": "Security testing, crawlers or unusual but valid form input can resemble attack requests.",
    "Bot": "Software updaters and monitoring agents also contact servers at regular intervals.",
    "Other-rare": "Rare traffic is often unusual rather than malicious; the detection may simply be wrong.",
}  # fmt: skip


def _side(payload: dict[str, Any], side: str) -> str:
    return str(payload.get(f"{side}_host") or payload.get(f"{side}_ip") or f"the {side} address")


def _feature_reason(f: dict[str, Any]) -> str:
    if "benign_percentile" in f:
        p = f["benign_percentile"]
        if p >= 50:
            return f"Higher than {p:g}% of normal flows."
        return f"Lower than {100 - p:.1f}% of normal flows."
    if "benign_share" in f:
        share = f["benign_share"] * 100
        return (
            f"Only {share:.1f}% of normal flows have this value."
            if share < 10
            else (f"{share:.0f}% of normal flows have this value, so it adds little on its own.")
        )
    return "One of the measurements that most influenced the detection."


def template_explanation(payload: dict[str, Any], refs: Sequence[TechniqueRef]) -> Explanation:
    family = payload["family"]
    severity = payload["severity"]
    confidence = float(payload["confidence"])
    short, plain = PLAIN.get(family, PLAIN["Other-rare"])
    ours = payload.get("affected_asset") or "dst"
    asset = _side(payload, ours)
    other = _side(payload, "src" if ours == "dst" else "dst")
    port, protocol = payload["dst_port"], payload["protocol"]
    service = SERVICES.get(int(port))
    when = payload.get("timestamp") or "the alert time"
    pct = round(confidence * 100)
    certainty = "high" if confidence >= 0.9 else "moderate" if confidence >= 0.6 else "low"
    mapped = [r for r in refs if r.source == "mapping"] or list(refs)
    tech = mapped[0]

    manager = ManagerView(
        headline=f"{severity}-severity {short} activity detected involving {asset}",
        what_happened=(
            f"Our monitoring flagged {plain}. It involved {asset} and {other}, on network "
            f"port {port}{f' ({service})' if service else ''}. The detector's confidence is "
            f"{certainty} ({pct}%)."
        ),
        business_impact=IMPACT.get(family, IMPACT["Other-rare"]),
        recommended_action=ACTION.get(family, ACTION["Other-rare"]),
        severity_echo=severity,
    )
    features = payload.get("top_features", [])[:3]
    evidence = [
        Evidence(feature=f["name"], value=f["value"], why_it_matters=_feature_reason(f))
        for f in features
    ]
    fmt = {"asset": asset, "src": _side(payload, "src"), "port": port, "when": when}
    steps = [s.format(**fmt) for s in STEPS.get(family, STEPS["Other-rare"])]
    if tech.mitigations:
        steps.append(
            f"Apply the ATT&CK mitigation '{tech.mitigations[0]['name']}' if the attack is confirmed."
        )
    fp = FALSE_POSITIVES.get(family, FALSE_POSITIVES["Other-rare"])
    if confidence < 0.6:
        fp += f" The detector's confidence is only {confidence:.2f}, so treat this as a lead to check, not a confirmed attack."
    candidates = [r.id for r in refs if r.source == "embedding"]
    summary = (
        f"{family} alert: {_side(payload, 'src')} to {_side(payload, 'dst')} on port {port}/{protocol}, "
        f"confidence {confidence:.2f}, severity {severity}. Mapped technique {tech.id} ({tech.name})."
    )
    if candidates:
        summary += f" Similarity-search candidates: {', '.join(candidates)}."
    analyst = AnalystView(
        summary=summary,
        evidence=evidence,
        technique_id=tech.id,
        technique_name=tech.name,
        investigation_steps=steps[:5],
        false_positive_considerations=fp,
    )
    return Explanation(manager=manager, analyst=analyst)
