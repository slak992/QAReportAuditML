def extract_assertion_features(
    events: list[dict]
) -> dict:

    assertions = [

        event

        for event in events

        if event.get("event_type") == "ASSERTION"
    ]

    passed = sum(

        event.get("assertion_result") is True

        for event in assertions
    )

    failed = sum(

        event.get("assertion_result") is False

        for event in assertions
    )

    unknown = sum(

        event.get("assertion_result") is None

        for event in assertions
    )

    total = len(assertions)

    known = passed + failed

    pass_rate = (

        passed / known

        if known > 0

        else None
    )

    failure_rate = (

        failed / known

        if known > 0

        else None
    )

    return {

        "total_assertions":
            total,

        "passed_assertions":
            passed,

        "failed_assertions":
            failed,

        "unknown_assertions":
            unknown,

        "assertion_pass_rate":
            pass_rate,

        "assertion_failure_rate":
            failure_rate,

        "has_failed_assertion":
            int(failed > 0),

        "assertion_evidence_available":
            int(known > 0)
    }