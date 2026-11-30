
import json
import re
from collections import defaultdict

import pandas as pd
#util function to clean the exception messages, etc
def clean_value(value):
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False
        )
    if pd.isna(value):
        return ""
    return re.sub(
        r"\s+",
        " ",
        str(value)
    ).strip()



#Execution index builder
def build_execution_index(logs):
    index = defaultdict(list)
    for event in logs:
        execution_id = event["execution_id"]
        index[execution_id].append(event)
    for execution_id in index:
        index[execution_id].sort(
            key=lambda event: event["event_sequence"]
        )

    return index




#Explicite execution parser
def parse_comparison_ids(value):

    value = clean_value(value)

    if value.upper() in {
        "",
        "NOT_APPLICABLE",
        "NONE",
        "N/A",
        "UNKNOWN"
    }:
        return []

    return list(dict.fromkeys(

        execution_id.strip()

        for execution_id in value.split("|")

        if execution_id.strip()
    ))


# evidence attribution validation
def get_attributable_events(
    execution_id,
    test_case_id,
    execution_index
):
    # events = execution_index.get(test_case_id),
    #                              []
    #                              )
    events = execution_index.get( execution_id,
        []
    )
    accepted = []
    rejected = []
    for event in events:
        owner = clean_value(
            event.get("owner_execution_id")
        )
        correct_test_case = (
            event.get("test_case_id")
            == test_case_id
        )
        correct_owner = (
            not owner
            or owner == execution_id
        )
        if correct_test_case and correct_owner:
            accepted.append(event)
        else:
            rejected.append(event)
    return accepted, rejected




#Assertion oarser
def parse_assertion_result(value):

    if isinstance(value, bool):

        return value

    value = clean_value(value).lower()

    if value in {"true", "pass", "passed", "1"}:

        return True

    if value in {"false", "fail", "failed", "0"}:

        return False

    return None



#extracting the terminal contents
def extract_terminal_outcome(events):

    terminal_events = [

        event
        for event in events
        if event.get("event_type") == "TEST_END"
    ]
    if not terminal_events:

        return "UNKNOWN"
    final_events = [
        event

        for event in terminal_events

        if parse_assertion_result(
            event.get("is_final_attempt")
        ) is True
    ]
    # if len(final_events) != 1:
    #
    #     terminal = final_events[0]

    if len(final_events) == 1:

        terminal = final_events[0]

    elif len(terminal_events) == 1:

        terminal = terminal_events[0]

        if parse_assertion_result(
            terminal.get("is_final_attempt")
        ) is False:

            return "UNKNOWN"

    else:

        return "UNKNOWN"

    observed_result = clean_value(
        terminal.get("observed_result")
    ).lower()
    if observed_result in {
        "status=pass",
        "pass",
        "passed"
    }:

        return "PASS"

    if observed_result in {
        "status=fail",
        "fail",
        "failed"
    }:
        return "FAIL"

    return "UNKNOWN"




#raw evidence construciton
def build_execution_evidence_text(events):

    sections = []
    allowed_event_types = {

        "ASSERTION",

        "TEST_END",

        "INFO",

        "WARNING"
    }

    for event in events:

        event_type = event.get(
            "event_type"
        )

        if event_type not in allowed_event_types:

            continue

        fields = []

        # Event type

        fields.append(
            f"Event: {event_type}"
        )

        # Preserve meaningful execution observations

        for field, title in [

            ("step_name", "Step"),
            ("action", "Action"),
            ("expected_result", "Expected"),

            ("observed_result", "Observed"),

            ("exception_type", "Exception"),

            ("exception_message", "Error")
        ]:

            value = clean_value(
                event.get(field)
            )

            if value:

                fields.append(
                    f"{title}: {value}"
                )

        if event_type == "ASSERTION":

            result = parse_assertion_result(
                event.get("assertion_result")
            )

            if result is True:

                fields.append(
                    "Assertion outcome: PASS"
                )

            elif result is False:

                fields.append(
                    "Assertion outcome: FAIL"
                )

            else:

                fields.append(
                    "Assertion outcome: UNKNOWN"
                )

        http_status = event.get(
            "http_status_code"
        )

        if http_status is not None:

            fields.append(
                f"HTTP status: {http_status}"
            )

        browser_errors = event.get(
            "browser_console_errors"
        )

        if browser_errors:

            fields.append(

                "Browser errors: "

                + clean_value(browser_errors)
            )

        sections.append(
            " | ".join(fields)
        )

    return "\n".join(sections)




#Extracting the summary of test cases
def summarize_execution(events):
    assertions = [
        event
        for event in events
        if event.get("event_type") == "ASSERTION"
    ]
    outcomes = [
        parse_assertion_result(
            event.get("assertion_result")
        )
        for event in assertions
    ]
    passed = sum(
        value is True
        for value in outcomes
    )
    failed = sum(
        value is False
        for value in outcomes
    )
    unknown = sum(
        value is None
        for value in outcomes
    )
    exceptions = sum(
        bool(
            clean_value(event.get("exception_type"))
            or clean_value(
                event.get("exception_message")
            )
        )
        for event in events
    )
    return {
        "event_count":
            len(events),

        "total_assertions":
            len(assertions),

        "passed_assertions":
            passed,

        "failed_assertions":
            failed,

        "unknown_assertions":
            unknown,

        "exception_event_count":
            exceptions,

        "terminal_outcome":
            extract_terminal_outcome(events),

        "evidence_text":
            build_execution_evidence_text(events)
    }



def extract_scenario_features(reports, logs):
    #creating execution index for the logs
    execution_index = build_execution_index(
        logs
    )
    feature_rows = []
    relationship_rows = []
    for report in reports.to_dict("records"):
        report_id = report["report_id"]
        execution_id = report["execution_id"]
        test_case_id = report["test_case_id"]
        #validating the evidence
        primary_events, primary_rejected = (
            get_attributable_events(
                execution_id,
                test_case_id,
                execution_index
            )
        )
        primary_summary = summarize_execution(
            primary_events
        )

        comparison_ids = parse_comparison_ids(

            report.get(
                "comparison_execution_ids"
            )
        )

        comparison_ids = [

            related_id

            for related_id in comparison_ids

            if related_id != execution_id
        ]

        related_summaries = []

        missing_related_count = 0

        unresolved_related_count = 0

        for related_id in comparison_ids:

            related_events, rejected_events = (
                get_attributable_events(

                    related_id,

                    test_case_id,

                    execution_index
                )
            )

            # Conservative attribution policy
            if related_id not in execution_index:

                status = "MISSING"

                reason = "Execution ID not found"

                missing_related_count += 1

            elif rejected_events:

                status = "CONFLICTING"
                reason = "Conflicting event attribution"

                unresolved_related_count += 1

            elif not related_events:
                status = "UNRESOLVED"
                reason = "No attributable events"

                unresolved_related_count += 1

            elif any(
                clean_value(
                    event.get("owner_execution_id")
                ) != related_id

                for event in related_events
            ):
                status = "UNRESOLVED"
                reason = "Related execution owner not verified"

                unresolved_related_count += 1

            else:

                status = "ATTRIBUTED_CANDIDATE"

                reason = (
                    "Explicit reference and matching "
                    "test case and execution owner"
                )

                related_summaries.append(
                    summarize_execution(
                        related_events
                    )
                )
            relationship_rows.append({

                "report_id":
                    report_id,

                "primary_execution_id":
                    execution_id,

                "related_execution_id":
                    related_id,

                "test_case_id":
                    test_case_id,

                "relationship_source":
                    "comparison_execution_ids",

                "relationship_status":
                    status,

                "relationship_reason":
                    reason,

                "accepted_event_count":
                    len(related_events),

                "rejected_event_count":
                    len(rejected_events)
            })

        summaries = []

        if primary_events:

            summaries.append(
                primary_summary
            )

        summaries.extend(
            related_summaries
        )

        scenario_available = bool(
            summaries
        )

        passed = sum(

            item["passed_assertions"]

            for item in summaries
        )

        failed = sum(

            item["failed_assertions"]

            for item in summaries
        )

        unknown = sum(

            item["unknown_assertions"]

            for item in summaries
        )

        total = passed + failed + unknown

        known = passed + failed

        terminal_outcomes = [

            item["terminal_outcome"]

            for item in summaries
        ]

        passed_executions = (
            terminal_outcomes.count("PASS")
        )

        failed_executions = (
            terminal_outcomes.count("FAIL")
        )

        unknown_executions = (
            terminal_outcomes.count("UNKNOWN")
        )

        known_execution_count = (
            passed_executions
            + failed_executions
        )

        related_text = "\n\n".join(

            f"Related execution {position}:\n"

            + item["evidence_text"]

            for position, item in enumerate(
                related_summaries,
                start=1
            )
        )

        scenario_text_sections = []

        if primary_summary["evidence_text"]:

            scenario_text_sections.append(

                "Primary execution:\n"

                + primary_summary["evidence_text"]
            )

        if related_text:

            scenario_text_sections.append(
                related_text
            )

        scenario_text = "\n\n".join(
            scenario_text_sections
        )

        feature_rows.append({

            "report_id":
                report_id,

            "execution_id":
                execution_id,

            "test_case_id":
                test_case_id,

            "primary_execution_evidence_text":
                primary_summary["evidence_text"],

            "related_execution_evidence_text":
                related_text,

            "execution_evidence_text":
                scenario_text,

            "referenced_execution_count":
                len(comparison_ids),

            "related_execution_count":
                len(related_summaries),

            "missing_related_execution_count":
                missing_related_count,

            "unresolved_related_execution_count":
                unresolved_related_count,

            "scenario_execution_count":
                len(summaries),

            "scenario_total_assertions":
                total if scenario_available else None,

            "scenario_passed_assertions":
                passed if scenario_available else None,

            "scenario_failed_assertions":
                failed if scenario_available else None,

            "scenario_unknown_assertions":
                unknown if scenario_available else None,

            "scenario_assertion_pass_rate":
                passed / known if known else None,

            "scenario_passed_execution_count":
                passed_executions
                if scenario_available else None,

            "scenario_failed_execution_count":
                failed_executions
                if scenario_available else None,

            "scenario_unknown_execution_count":
                unknown_executions
                if scenario_available else None,

            "scenario_mixed_outcomes":

                int(
                    passed_executions > 0
                    and failed_executions > 0
                )

                if known_execution_count >= 2

                else None,

            "scenario_exception_count":

                sum(

                    item["exception_event_count"]

                    for item in summaries
                )

                if scenario_available else None,

            "scenario_evidence_available":
                scenario_available
        })

    features = pd.DataFrame(
        feature_rows
    )

    relationships = pd.DataFrame(
        relationship_rows
    )

    return features, relationships
