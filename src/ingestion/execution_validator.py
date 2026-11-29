#investigates relationships between execution events and identifies potential evidence quality issues.

from collections import defaultdict, Counter
from src.utils.logger import get_logger


logger = get_logger(__name__)


def validate_execution_integrity(
    records: list[dict]
) -> dict:

    execution_groups = defaultdict(list)

    # Group all events by execution ID
    for record in records:

        execution_id = record["execution_id"]

        execution_groups[execution_id].append(
            record
        )

    missing_start = []

    missing_end = []

    multiple_start = []

    multiple_end = []

    duplicate_sequence = []

    conflicting_test_cases = []

    missing_owner_events = 0

    missing_provenance_events = 0

    event_distribution = Counter()

    for execution_id, events in execution_groups.items():

        event_types = Counter(
            event["event_type"]
            for event in events
        )

        event_distribution.update(
            event_types
        )

        # Check start events
        if event_types["TEST_START"] == 0:

            missing_start.append(execution_id)

        elif event_types["TEST_START"] > 1:

            multiple_start.append(execution_id)

        # Check terminal events
        if event_types["TEST_END"] == 0:

            missing_end.append(execution_id)

        elif event_types["TEST_END"] > 1:

            multiple_end.append(execution_id)

        # Check sequence uniqueness within run
        sequences = [

            (
                event["run_id"],
                event["event_sequence"]
            )

            for event in events
        ]

        if len(sequences) != len(set(sequences)):

            duplicate_sequence.append(
                execution_id
            )

        # Check test case consistency
        test_case_ids = {

            event["test_case_id"]

            for event in events
        }

        if len(test_case_ids) > 1:

            conflicting_test_cases.append(
                execution_id
            )

        # Check optional evidence metadata
        for event in events:

            if not event.get("owner_execution_id"):

                missing_owner_events += 1

            if not event.get("provenance"):

                missing_provenance_events += 1

    summary = {

        "total_events": len(records),

        "unique_executions":
            len(execution_groups),

        "event_distribution":
            dict(event_distribution),

        "executions_missing_start":
            len(missing_start),

        "executions_missing_end":
            len(missing_end),

        "executions_multiple_start":
            len(multiple_start),

        "executions_multiple_end":
            len(multiple_end),

        "executions_duplicate_sequence_candidates":
            len(duplicate_sequence),

        "executions_conflicting_test_cases":
            len(conflicting_test_cases),

        "events_missing_owner":
            missing_owner_events,

        "events_missing_provenance":
            missing_provenance_events,

        "execution_details": {

            "missing_start": missing_start,

            "missing_end": missing_end,

            "multiple_start": multiple_start,

            "multiple_end": multiple_end,

            "duplicate_sequence_candidates":
                duplicate_sequence,

            "conflicting_test_cases":
                conflicting_test_cases
        }
    }

    logger.info(
        "Execution integrity analysis completed"
    )

    return summary
