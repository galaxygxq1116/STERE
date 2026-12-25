import json


def save_report(path, report):
    pending = path / "complete.tmp"
    pending.write_text(json.dumps(report, allow_nan=False) + "\n")
    pending.replace(path / "complete.json")
