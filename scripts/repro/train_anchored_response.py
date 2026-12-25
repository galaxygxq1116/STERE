import torch


def emit(path, record):
    temporary = path.with_suffix(".tmp")
    torch.save(record, temporary)
    temporary.replace(path)
