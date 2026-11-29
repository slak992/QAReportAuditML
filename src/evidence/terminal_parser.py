def extract_terminal_features(
    events: list[dict]
) -> dict:

    terminal_events = [

        event

        for event in events

        if event.get("event_type") == "TEST_END"
    ]

    terminal_count = len(
        terminal_events
    )

    final_attempt_events = [

        event

        for event in terminal_events

        if event.get("is_final_attempt") is True
    ]

    selected_terminal = None

    # Single terminal event
    if terminal_count == 1:

        candidate = terminal_events[0]

        if candidate.get("is_final_attempt") is not False:

            selected_terminal = candidate

    # Explicit final attempt
    elif len(final_attempt_events) == 1:

        selected_terminal = final_attempt_events[0]

    terminal_assertion_result = None

    terminal_observed_result = None

    terminal_duration_ms = None

    if selected_terminal is not None:

        terminal_assertion_result = (
            selected_terminal.get(
                "assertion_result"
            )
        )

        terminal_observed_result = (
            selected_terminal.get(
                "observed_result"
            )
        )

        terminal_duration_ms = (
            selected_terminal.get(
                "duration_ms"
            )
        )

    return {

        "has_terminal_event":
            int(terminal_count > 0),

        "terminal_event_count":
            terminal_count,

        "multiple_terminal_events":
            int(terminal_count > 1),

        "explicit_final_terminal_count":
            len(final_attempt_events),

        "terminal_selection_resolved":
            int(selected_terminal is not None),

        "terminal_assertion_result":
            terminal_assertion_result,

        "terminal_observed_result":
            terminal_observed_result,

        "terminal_duration_ms":
            terminal_duration_ms
    }