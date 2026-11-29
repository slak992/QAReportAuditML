from collections import Counter


def extract_event_features(
    events: list[dict]
) -> dict:

    event_counts = Counter(

        event.get("event_type")

        for event in events
    )

    return {

        "log_event_count":
            len(events),

        "test_start_count":
            event_counts["TEST_START"],

        "test_end_count":
            event_counts["TEST_END"],

        "assertion_event_count":
            event_counts["ASSERTION"],

        "info_event_count":
            event_counts["INFO"],

        "warning_event_count":
            event_counts["WARNING"],

        "evidence_gap_count":
            event_counts["EVIDENCE_GAP"],

        "unique_event_type_count":
            len(event_counts)
    }
