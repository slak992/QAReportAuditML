def extract_error_features(
    events: list[dict]
) -> dict:

    exception_events = 0

    exception_types = set()

    http_status_codes = []

    browser_console_error_count = 0

    for event in events:

        exception_type = (
            event.get("exception_type") or ""
        ).strip()

        exception_message = (
            event.get("exception_message") or ""
        ).strip()

        if exception_type or exception_message:

            exception_events += 1

        if exception_type:

            exception_types.add(
                exception_type
            )

        http_status = event.get(
            "http_status_code"
        )

        if (
            isinstance(http_status, int)
            and not isinstance(http_status, bool)
        ):

            http_status_codes.append(
                http_status
            )

        browser_errors = event.get(
            "browser_console_errors"
        )

        if isinstance(browser_errors, list):

            browser_console_error_count += len(
                browser_errors
            )

    client_error_count = sum(

        400 <= status < 500

        for status in http_status_codes
    )

    server_error_count = sum(

        500 <= status < 600

        for status in http_status_codes
    )

    return {

        "exception_event_count":
            exception_events,

        "unique_exception_type_count":
            len(exception_types),

        "has_exception":
            int(exception_events > 0),

        "http_status_observation_count":
            len(http_status_codes),

        "http_client_error_count":
            client_error_count,

        "http_server_error_count":
            server_error_count,

        "browser_console_error_observation_count":
            browser_console_error_count,

        "has_browser_console_error":
            int(browser_console_error_count > 0)
    }