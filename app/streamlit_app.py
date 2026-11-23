"""SMS Spam Shield ML: Streamlit front-end.

Loads a versioned, integrity-checked model artefact. It never trains at start-up.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import sklearn
import streamlit as st

from spamshield import monitoring, registry, robustness, service
from spamshield.text import MAX_CHARS, InputError

st.set_page_config(page_title="SMS Spam Shield ML", page_icon="🛡️", layout="wide")

EXAMPLES = {
    "Choose an example...": "",
    "Legitimate: running late": "Hi, I'm running 10 minutes late. Start without me and I'll grab the tickets on the way.",
    "Spam: prize": "WINNER!! You have been selected for a £1000 cash prize. Call 09061701461 now to claim. T&Cs apply.",
    "Spam: free entry": "Free entry in this week's competition! Text WIN to 80086 to enter. 18+ only, 16p/msg",
    "Tricky legitimate: bank alert": "Your card ending 4417 was used for £23.50 at Tesco. If this wasn't you, call the number on the back of your card.",
    "Obfuscated spam": "FR33 c4sh pr1ze! Cl4im y0ur w1nnings n0w at www.claim-prize.example",
}


@st.cache_resource(show_spinner="Loading model artefact...")
def get_artefact():
    return registry.load_artefact()


def _load_example() -> None:
    text = EXAMPLES[st.session_state["example"]]
    if text:
        st.session_state["msg"] = text


def _ci(lo, hi, pct=False) -> str:
    if lo is None or hi is None:
        return "n/a"
    return f"{lo:.1%} to {hi:.1%}" if pct else f"{lo:.3f} to {hi:.3f}"


try:
    model, meta = get_artefact()
except registry.ArtefactError as exc:
    st.error(f"Model artefact unavailable: {exc}")
    st.stop()

with st.sidebar:
    st.title("🛡️ SMS Spam Shield ML")
    st.caption(f"Model {meta['version']} · {meta['selected_variant']} · trained {meta['created_utc'][:10]}")
    st.markdown(
        "Filters spam **without blocking real customer messages**: the decision threshold "
        f"is set so at most {meta['max_fpr']:.1%} of legitimate messages are blocked "
        "on validation data."
    )
    st.caption(
        "Messages are not stored. Only length, digit ratio, vocabulary novelty and the spam probability are logged for drift monitoring."
    )
    if meta["data"].get("synthetic"):
        st.warning("Demo model trained on SYNTHETIC data. Train on the UCI dataset for real results.")

tab_predict, tab_explain, tab_model = st.tabs(["🔍 Predict", "💡 Explain", "📊 Model & monitoring"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    st.selectbox("Try an example", list(EXAMPLES), key="example", on_change=_load_example)
    st.text_area(
        "SMS message",
        key="msg",
        height=140,
        max_chars=MAX_CHARS,
        placeholder="Paste a message here...",
    )
    if st.button("Analyse message", type="primary", key="analyse"):
        try:
            st.session_state["result"] = service.analyse(
                model, st.session_state.get("msg", ""), model_version=meta["version"]
            )
        except InputError as exc:
            st.session_state.pop("result", None)
            st.error(str(exc))

    res = st.session_state.get("result")
    if res:
        if res["is_spam"]:
            st.error("🚫 **Spam**: this message would be blocked.")
        else:
            st.success("✅ **Not spam (ham)**: this message would be delivered.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Spam probability", f"{res['p_spam']:.1%}")
        c2.metric("Confidence in label", f"{res['confidence']:.1%}")
        c3.metric("Block threshold", f"{res['threshold']:.2f}")
        c4.metric("Inference time", f"{res['latency_ms']:.1f} ms")
        st.progress(min(max(res["p_spam"], 0.0), 1.0), text="Spam probability")

# ---------------------------------------------------------------- Explain
with tab_explain:
    res = st.session_state.get("result")
    if not res:
        st.info("Analyse a message in the Predict tab to see which words drove the decision.")
    else:
        words = pd.DataFrame(res["explanation"]["word"])
        st.subheader("Most influential words")
        if words.empty:
            st.write("None of the words in this message were seen in training.")
        else:
            chart = pd.DataFrame(
                {
                    "Toward spam": words["contribution"].clip(lower=0).to_numpy(),
                    "Toward not spam": (-words["contribution"]).clip(lower=0).to_numpy(),
                },
                index=words["feature"].to_numpy(),
            )
            st.bar_chart(chart, color=["#d62728", "#2ca02c"], horizontal=True)
            st.dataframe(
                words.assign(direction=words["contribution"].map(lambda c: "spam" if c > 0 else "not spam"))[
                    ["feature", "contribution", "direction"]
                ],
                hide_index=True,
                use_container_width=True,
            )
        st.caption(
            "Contribution = TF-IDF weight x model coefficient (exact for this linear model). "
            "Words are shown after normalisation, e.g. links appear as 'urltoken' and long numbers as 'phonenum'."
        )
        chars = res["explanation"].get("char")
        if chars:
            with st.expander("Character patterns"):
                st.dataframe(pd.DataFrame(chars)[["feature", "contribution"]], hide_index=True)

        st.subheader("Robustness probe")
        st.write("Try an evasion trick on this message and see whether the label flips.")
        attack = st.selectbox("Evasion trick", robustness.ATTACKS, key="attack")
        if st.button("Apply trick and re-score", key="perturb"):
            mutated = robustness.perturb_text(res["text"], attack, mode="targeted", model=model)
            try:
                again = service.analyse(model, mutated, explain=False, log=False)
                st.code(mutated)
                a, b = st.columns(2)
                a.metric("Before", f"{res['p_spam']:.1%}", res["label"])
                b.metric("After", f"{again['p_spam']:.1%}", again["label"])
                if again["label"] != res["label"]:
                    st.warning("The trick changed the decision.")
                else:
                    st.success("The decision held.")
            except InputError as exc:
                st.error(str(exc))

# ---------------------------------------------------------------- Model & monitoring
with tab_model:
    st.subheader("Model information")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Version", meta["version"])
    c2.metric("Variant", meta["selected_variant"])
    c3.metric("Test messages", f"{meta['data']['splits']['test']['n']:,}")
    c4.metric("Block threshold", f"{meta['threshold']:.2f}")
    if meta["sklearn"] != sklearn.__version__:
        st.warning(f"Artefact built with scikit-learn {meta['sklearn']}; running a different version.")
    st.caption(
        f"Data: UCI SMS Spam Collection (CC BY 4.0) · SHA-256 {meta['data'].get('sha256', 'n/a')[:16]}... · git {meta['git_sha']}"
    )

    tm, ci = meta["test_metrics"], meta["test_ci"]
    st.markdown("**Held-out test performance (95% bootstrap CI)**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "metric": k,
                    "value": None if tm[k] is None else round(tm[k], 4),
                    "95% CI": _ci(*ci[k], pct=k in {"recall", "precision", "fpr"}),
                }
                for k in ("recall", "precision", "f1", "fpr", "roc_auc", "pr_auc", "brier", "ece")
            ]
        ),
        hide_index=True,
    )
    st.markdown("**Baseline vs stronger models**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "variant": n + (" (baseline)" if v["baseline"] else " (ablation)" if v["ablation"] else ""),
                    "F1": round(v["test_metrics"]["f1"], 3),
                    "recall": round(v["test_metrics"]["recall"], 3),
                    "ham blocked": round(v["test_metrics"]["fpr"], 4),
                    "ROC-AUC": round(v["test_metrics"]["roc_auc"] or 0, 3),
                }
                for n, v in meta["variants"].items()
            ]
        ),
        hide_index=True,
    )
    rel = pd.DataFrame(meta["reliability"])
    if not rel.empty:
        st.markdown("**Calibration** (points on the diagonal mean probabilities can be trusted)")
        st.line_chart(
            rel.rename(columns={"mean_predicted": "predicted", "fraction_spam": "observed"}).set_index("predicted")[
                ["observed"]
            ]
        )
    st.markdown("**Robustness to evasion tricks** (attack success rate on detected spam)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "attack": r["attack"],
                    "mode": r["mode"],
                    "recall under attack": round(r["recall_attacked"], 3),
                    "attack success": round(r["attack_success_rate"], 3),
                    "95% CI": _ci(*r["asr_ci"], pct=True),
                }
                for r in meta["robustness"]
            ]
        ),
        hide_index=True,
    )
    st.markdown("**Error analysis by slice**")
    st.dataframe(pd.DataFrame(meta["error_analysis"]["slices"]), hide_index=True)

    st.divider()
    st.subheader("Monitoring")
    log_df = monitoring.read_log()
    drift = monitoring.compute_drift(meta["reference_stats"], log_df)
    if drift["status"] == "insufficient_data":
        st.info(f"Collecting traffic: {drift['n']}/{drift['min_n']} predictions logged.")
    elif drift["status"] == "alert":
        monitoring.raise_alert(drift)
        st.error("🚨 DRIFT ALERT: incoming traffic differs strongly from the training distribution.")
    elif drift["status"] == "warning":
        st.warning("Moderate drift detected: keep an eye on it.")
    else:
        st.success("No significant drift in recent traffic.")
    if drift["features"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "feature": f,
                        "PSI": round(v["psi"], 3),
                        "status": v["status"],
                        "reference mean": round(v["reference_mean"], 3),
                        "current mean": round(v["current_mean"], 3),
                    }
                    for f, v in drift["features"].items()
                ]
            ),
            hide_index=True,
        )
    st.caption("PSI: below 0.10 stable, 0.10 to 0.20 moderate shift, above 0.20 major shift.")
    if not log_df.empty:
        st.metric("Spam share of recent traffic", f"{(log_df['label'] == 'spam').mean():.1%}")
    b1, b2, b3 = st.columns(3)
    if b1.button("Simulate drifted traffic (demo)", key="simulate"):
        for text in monitoring.simulate_drifted_messages(60, seed=len(log_df)):
            service.analyse(model, text, explain=False, model_version=meta["version"])
        st.rerun()
    if b2.button("Clear prediction log", key="clear_log"):
        monitoring.clear_log()
        st.rerun()
    b3.download_button("Download prediction log (CSV)", log_df.to_csv(index=False), "predictions_log.csv", "text/csv")
