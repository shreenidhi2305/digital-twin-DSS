"""
evidence_schema.py
====================
Step 1 of the DSS fusion layer.

PROVENANCE — carried through strictly, matching each twin's own README
vocabulary (the healthcare and retail twins already label every number as
OBSERVED / ASSUMED / CALIBRATED-DERIVED / SIMULATED / PREDICTED; this module
extends that same vocabulary to the fused layer instead of flattening it
away). Every field in `key_metrics` gets a matching entry in `provenance`
using this shared vocabulary:

  OBSERVED        -- read directly from a real dataset, unmodified
  ASSUMED         -- a modelling input the twin's author chose (e.g. a
                     scenario starting condition, a literature-baseline
                     parameter) -- not measured, not fitted
  CALIBRATED       -- fitted/derived from observed data by the twin's own
                     deterministic formula (not a trained ML model)
  SIMULATED        -- produced by running the twin's state-transition /
                     simulation logic forward; does not exist in source data
  PREDICTED        -- output of a trained ML model (classifier/regressor)
  DSS_DERIVED      -- computed by this fusion layer itself (e.g. the
                     healthcare operational_score, which no twin computes on
                     its own — see each README: "that's the overarching
                     DSS's job")

score_provenance on the top-level record uses "twin" (the number/formula is
the twin's own, e.g. PREDICTED or CALIBRATED) or "dss_derived" (computed
here, not by the twin).

Your three twins already each produce a "decision-ready evidence packet"
(manufacturing: twin.evidence_for_dss(), healthcare: dss_interface.build_evidence(),
retail: simulation.export_dss_evidence() payload). They're all well-formed, but
each has a *different shape* and a different notion of "how healthy is this
domain right now" (healthcare and manufacturing do not emit a 0–100 score
themselves — that number is derived here).

This module is that translation step: three adapter functions that take each
twin's native output and produce one shared `StandardEvidence` shape. Nothing
here re-simulates or overrides the twins' own numbers — every field in
`raw_evidence` is untouched, and any score this module *does* compute is
clearly labelled as DSS-DERIVED, not as something the twin claimed.

Common schema (a plain dict, so it's trivial to json.dumps / put in a
DataFrame / feed to a template):

{
    "domain":            "manufacturing" | "healthcare" | "business",
    "entity":            str   -- e.g. "APU-01", "MIDDLESEX HOSPITAL", "retail_network"
    "generated_at":      ISO-8601 str
    "status":            "Healthy" | "Warning" | "Critical"   -- 3-tier, common across domains
    "operational_score":  float 0-100, higher = healthier      -- DSS-derived if the twin
                                                                    didn't already supply one
    "score_provenance":  "twin" | "dss_derived"                -- who computed operational_score
    "risk_flags":        list[str]                              -- short, human-readable
    "recommendation":    str
    "key_metrics":       dict                                   -- the handful of numbers
                                                                    worth surfacing on a card
    "raw_evidence":      dict                                   -- the twin's untouched output,
                                                                    kept for traceability
}
"""

from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Shared 3-tier status vocabulary. Each adapter maps its domain's own
# labels/thresholds onto this so the dashboard can use one status pill design
# everywhere instead of three different vocabularies.
# ---------------------------------------------------------------------------
STATUS_LEVELS = ("Healthy", "Warning", "Critical")


def _now():
    return datetime.now(timezone.utc).isoformat()


PROVENANCE_LEVELS = ("OBSERVED", "ASSUMED", "CALIBRATED", "SIMULATED", "PREDICTED", "DSS_DERIVED")


def _standard(domain, entity, status, operational_score, score_provenance,
              risk_flags, recommendation, key_metrics, raw_evidence, provenance):
    if status not in STATUS_LEVELS:
        raise ValueError(f"status must be one of {STATUS_LEVELS}, got {status!r}")
    if score_provenance not in ("twin", "dss_derived", "unavailable"):
        raise ValueError(
            "score_provenance must be 'twin', 'dss_derived', or 'unavailable', "
            f"got {score_provenance!r}"
        )
    if operational_score is not None:
        operational_score = round(float(operational_score), 1)
    bad_tags = {k: v for k, v in provenance.items() if v not in PROVENANCE_LEVELS}
    if bad_tags:
        raise ValueError(f"Unknown provenance tag(s): {bad_tags}; must be one of {PROVENANCE_LEVELS}")
    untagged = set(key_metrics) - set(provenance)
    if untagged:
        raise ValueError(f"key_metrics missing a provenance tag: {untagged}")
    return {
        "domain": domain,
        "entity": entity,
        "generated_at": _now(),
        "status": status,
        "operational_score": operational_score,
        "score_provenance": score_provenance,
        "risk_flags": risk_flags,
        "recommendation": recommendation,
        "key_metrics": key_metrics,
        "provenance": provenance,
        "raw_evidence": raw_evidence,
    }


# ---------------------------------------------------------------------------
# Manufacturing — MetroPT-3 sparse autoencoder (anomaly detection).
#
# The twin reports a reconstruction-error alarm. It does not produce a
# failure probability or a remaining useful life. The 0–100 operational
# score is the twin's detection record on this replay (DSS-derived): the
# share of reported failures inside the window that an alarm episode
# overlaps. A high anomaly score is the finding, not a penalty.
# ---------------------------------------------------------------------------
def _manufacturing_operational_score(evidence: dict):
    """100 × reported events caught / reported events inside the replay window."""
    detection = evidence.get("reported_event_detection") or {}
    try:
        in_window = int(detection.get("events_in_window") or 0)
        caught = int(detection.get("events_caught") or 0)
    except (TypeError, ValueError):
        return None
    if in_window <= 0:
        return None
    return max(0.0, min(100.0, 100.0 * caught / in_window))


def adapt_manufacturing_evidence(evidence: dict) -> dict:
    if not evidence:
        raise ValueError("Empty manufacturing evidence — has the twin been update()'d yet?")

    alarm = bool(evidence["alarm"])
    quality = list(evidence.get("data_quality") or [])
    score = evidence.get("anomaly_score")
    if score is None or quality:
        status = "Warning" if not alarm else "Critical"
    else:
        status = "Critical" if alarm else "Healthy"

    risk_flags = []
    if alarm:
        risk_flags.append(
            "Anomaly alarm: reconstruction error is at or above the frozen "
            f"threshold for budget {evidence.get('budget')} episodes/day. "
            "This is not a failure prediction."
        )
    if evidence.get("model_may_be_drifting"):
        risk_flags.append(
            "Model may be drifting: the rolling alarm rate over 7 days exceeds "
            "twice the selected budget."
        )
    for flag in quality:
        risk_flags.append(f"Data quality: {flag}")

    episode = evidence.get("active_episode") or {}
    detection = evidence.get("reported_event_detection") or {}
    operational_score = _manufacturing_operational_score(evidence)
    key_metrics = {
        "anomaly_score": score,
        "threshold": evidence["threshold"],
        "alarm": alarm,
        "budget_episodes_per_day": float(evidence["budget"]),
        "operating_state": evidence.get("operating_state"),
        "active_episode_start": episode.get("start"),
    }
    provenance = {
        "anomaly_score": "PREDICTED",
        "threshold": "CALIBRATED",
        "alarm": "PREDICTED",
        "budget_episodes_per_day": "ASSUMED",
        "operating_state": "CALIBRATED",
        "active_episode_start": "PREDICTED",
    }
    if operational_score is not None:
        key_metrics["events_in_window"] = ", ".join(detection.get("event_ids_in_window") or [])
        key_metrics["events_caught"] = ", ".join(detection.get("event_ids_caught") or []) or "none"
        provenance["events_in_window"] = "DSS_DERIVED"
        provenance["events_caught"] = "DSS_DERIVED"
    return _standard(
        domain="manufacturing",
        entity=evidence.get("machine", "APU-01"),
        status=status,
        operational_score=operational_score,
        score_provenance="dss_derived" if operational_score is not None else "unavailable",
        risk_flags=risk_flags,
        recommendation=evidence["recommendation"],
        key_metrics=key_metrics,
        provenance=provenance,
        raw_evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Healthcare — Middlesex Hospital weekly extract.
#
# The twin reports observed bed counts, a derived occupancy percentage, and
# a one-week forecast error. It does not report staffing. The 0–100 score is
# computed here from derived occupancy on an assumed scale (see
# healthcare_twin/dss_interface.py) and is labelled DSS-derived.
# ---------------------------------------------------------------------------
def adapt_healthcare_evidence(evidence: dict, scenario: str | None = None) -> dict:
    del scenario  # retained so older callers fail loudly only on a wrong shape
    if isinstance(evidence, list):
        if len(evidence) != 1:
            raise ValueError("Healthcare evidence must be one Middlesex packet, not a scenario list")
        evidence = evidence[0]
    if not isinstance(evidence, dict):
        raise ValueError("Healthcare evidence must be a dict")

    status = evidence.get("status_hint", "Warning")
    score = evidence.get("operational_score_input")
    key_metrics = {
        "forecast_horizon_weeks": evidence.get("forecast_horizon_weeks"),
    }
    provenance = {
        "forecast_horizon_weeks": "ASSUMED",
    }

    def add(name, value, tag):
        if value is None:
            return
        key_metrics[name] = round(float(value), 3)
        provenance[name] = tag

    add("occupied_staffed_beds", evidence.get("occupied_staffed_beds"), "OBSERVED")
    add("reported_staffed_capacity", evidence.get("reported_staffed_capacity"), "OBSERVED")
    add("derived_occupancy_pct", evidence.get("derived_occupancy_pct"), "CALIBRATED")
    add("forecast_mae_beds", evidence.get("forecast_mae_beds"), "PREDICTED")

    return _standard(
        domain="healthcare",
        entity=evidence.get("twin_entity", "MIDDLESEX HOSPITAL"),
        status=status,
        operational_score=score,
        score_provenance="dss_derived" if score is not None else "unavailable",
        risk_flags=list(evidence.get("risk_flags") or []),
        recommendation=evidence.get(
            "recommendation",
            "Historical Middlesex Hospital extract. Not a live monitor and not a staffing instruction.",
        ),
        key_metrics=key_metrics,
        provenance=provenance,
        raw_evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Retail / business — from retail_digital_twin/simulation.py:
# export_dss_evidence() payload + business_health_score()
#
# Native payload already carries "domain": "business" and a full impact
# comparison; business_health_score() is a separate function returning
# {"score": float 0-100, "components": {...}}. This adapter fuses the two
# (score_provenance = "twin", since business_health_score is the twin's own
# documented formula, not something invented by the DSS layer).
# ---------------------------------------------------------------------------
def adapt_retail_evidence(dss_payload: dict, health_score: dict) -> dict:
    if not dss_payload:
        raise ValueError("Empty retail DSS payload")

    score = health_score.get("score")
    if score is None:
        raise ValueError("health_score['score'] is None — was business_health_score() run "
                          "on an empty aggregate?")

    if score >= 80:
        status = "Healthy"
    elif score >= 50:
        status = "Warning"
    else:
        status = "Critical"

    scenario_agg = dss_payload.get("scenario", {})
    impact = dss_payload.get("impact", {})
    critical_entities = dss_payload.get("critical_entities", [])

    risk_flags = []
    n_critical = len(critical_entities)
    if n_critical:
        risk_flags.append(f"{n_critical} store-item pairs flagged as elevated risk")
    service_level = scenario_agg.get("service_level")
    if service_level is not None and service_level < 0.9:
        risk_flags.append(f"Service level at {service_level:.1%} under scenario "
                           f"'{scenario_agg.get('name')}'")

    recommendations = dss_payload.get("recommendations", [])
    if recommendations:
        top_rec = recommendations[0]
        # recommendations.py returns structured dicts ({finding, cause,
        # recommendation, expected_effect}), unlike the manufacturing/
        # healthcare twins' plain-string recommendations. Normalize to a
        # string here for schema consistency across domains -- the full
        # structured object is still available in raw_evidence.
        recommendation = (
            top_rec.get("recommendation", str(top_rec))
            if isinstance(top_rec, dict) else str(top_rec)
        )
    else:
        recommendation = "No specific action flagged"

    return _standard(
        domain="business",
        entity="retail_network",
        status=status,
        operational_score=score,
        score_provenance="twin",
        risk_flags=risk_flags,
        recommendation=recommendation,
        key_metrics={
            "scenario": scenario_agg.get("name"),
            "service_level": service_level,
            "stockout_events": scenario_agg.get("stockout_events"),
            "unmet_demand": scenario_agg.get("unmet_demand"),
            "score_components": health_score.get("components", {}),
        },
        provenance={
            # which named scenario preset (Baseline/Demand Surge/...) — ASSUMED,
            # a disruption the author configured, not observed
            "scenario": "ASSUMED",
            # service_level/stockouts/unmet_demand all come out of
            # DigitalTwin.run() state transitions built on top of the trained
            # XGBoost demand forecast — per the retail twin's own README table
            # ("Simulated" layer), these do not exist in the source dataset
            "service_level": "SIMULATED",
            "stockout_events": "SIMULATED",
            "unmet_demand": "SIMULATED",
            # business_health_score()'s own documented formula, applied to the
            # simulated aggregates above
            "score_components": "CALIBRATED",
        },
        raw_evidence={"dss_payload": dss_payload, "health_score": health_score},
    )
