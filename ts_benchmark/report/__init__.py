from ts_benchmark.report import report_csv


def report(report_config, report_method="csv"):
    if report_method != "csv":
        raise ValueError("This submission uses CSV reports.")
    return report_csv.report(report_config)
