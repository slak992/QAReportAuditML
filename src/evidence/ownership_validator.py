def get_primary_execution_evidence(
    report,
    execution_index: dict
) -> tuple[list[dict], dict]:

    execution_id = str(
        report["execution_id"]
    )

    test_case_id = str(
        report["test_case_id"]
    )

    candidates = execution_index.get(
        execution_id,
        []
    )

    accepted_events = []

    conflicting_events = 0

    unknown_owner_events = 0

    for event in candidates:

        # Verify test case attribution
        if event.get("test_case_id") != test_case_id:

            conflicting_events += 1

            continue

        owner_id = event.get(
            "owner_execution_id"
        )

        # Explicit conflicting ownership
        if owner_id and owner_id != execution_id:

            conflicting_events += 1

            continue

        # Direct match, but explicit owner unavailable
        if not owner_id:

            unknown_owner_events += 1

        accepted_events.append(event)

    ownership_summary = {

        "candidate_event_count":
            len(candidates),

        "accepted_event_count":
            len(accepted_events),

        "conflicting_event_count":
            conflicting_events,

        "unknown_owner_event_count":
            unknown_owner_events,

        "direct_evidence_available":
            bool(accepted_events)
    }

    return accepted_events, ownership_summary