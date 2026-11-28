import io
import json
import logging
from app.logging_conf import JsonFormatter


def test_json_formatter():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="prediction_made",
        args=(),
        exc_info=None
    )
    record.extra_data = {
        "event": "predict",
        "predicted_catch_kg": 245.5,
        "boat": "trawler",
        "harbour": "South Jetty"
    }

    formatted = formatter.format(record)
    parsed = json.loads(formatted)

    assert parsed["message"] == "prediction_made"
    assert parsed["level"] == "INFO"
    assert parsed["predicted_catch_kg"] == 245.5
    assert parsed["boat"] == "trawler"
    assert "timestamp" in parsed