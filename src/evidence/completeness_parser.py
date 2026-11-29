def extract_completeness_features(
    events: list[dict]
) -> dict:

    event_types = {

        event.get("event_type")

        for event in events
    }

    missing_owner = sum(

        not event.get("owner_execution_id")

        for event in events
    )

    missing_provenance = sum(

        not event.get("provenance")

        for event in events
    )

    gap_events = [

        event

        for event in events

        if event.get("event_type") == "EVIDENCE_GAP"
    ]

    total_events = len(events)

    return {

        "has_loaded_log_evidence":
            int(total_events > 0),

        "has_start_event":
            int("TEST_START" in event_types),

        "has_end_event":
            int("TEST_END" in event_types),

        "has_assertion_event":
            int("ASSERTION" in event_types),

        "has_evidence_gap_event":
            int(bool(gap_events)),

        "missing_owner_event_count":
            missing_owner,

        "missing_provenance_event_count":
            missing_provenance,

        "missing_owner_ratio":

            missing_owner / total_events

            if total_events > 0

            else None,

        "missing_provenance_ratio":

            missing_provenance / total_events

            if total_events > 0

            else None
    }