def extract_retry_features(
    events: list[dict]
) -> dict:

    retry_counts = []

    attempt_numbers = set()

    total_attempt_values = set()

    final_attempt_event_count = 0

    for event in events:

        retry_count = event.get(
            "retry_count"
        )

        if (
            isinstance(retry_count, int)
            and not isinstance(retry_count, bool)
            and retry_count >= 0
        ):

            retry_counts.append(
                retry_count
            )

        attempt_number = event.get(
            "attempt_number"
        )

        if (
            isinstance(attempt_number, int)
            and not isinstance(attempt_number, bool)
        ):

            attempt_numbers.add(
                attempt_number
            )

        total_attempts = event.get(
            "total_attempts"
        )

        if (
            isinstance(total_attempts, int)
            and not isinstance(total_attempts, bool)
        ):

            total_attempt_values.add(
                total_attempts
            )

        if event.get("is_final_attempt") is True:

            final_attempt_event_count += 1

    max_retry_count = (

        max(retry_counts)

        if retry_counts

        else None
    )

    return {

        "max_observed_retry_count":
            max_retry_count,

        "has_retry":

            int(max_retry_count > 0)

            if max_retry_count is not None

            else None,

        "observed_attempt_number_count":
            len(attempt_numbers),

        "reported_total_attempts":

            max(total_attempt_values)

            if total_attempt_values

            else None,

        "conflicting_total_attempt_values":
            int(len(total_attempt_values) > 1),

        "final_attempt_event_count":
            final_attempt_event_count,

        "attempt_metadata_available":
            int(
                bool(attempt_numbers)
                or bool(total_attempt_values)
            )
    }