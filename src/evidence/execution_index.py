from collections import defaultdict

from src.utils.logger import get_logger


logger = get_logger(__name__)

#Grouping the evidences based on the execution id
def build_execution_index(
    records: list[dict]
) -> dict[str, list[dict]]:
    execution_index = defaultdict(list)
    for record in records:

        execution_id = record["execution_id"]

        execution_index[execution_id].append(
            record
        )

    logger.info(
        "Created index for %s executions",
        len(execution_index)
    )

    return dict(execution_index)