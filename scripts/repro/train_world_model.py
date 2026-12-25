def step_period(dataset):
    if dataset in ("Colbun", "Rapel"):
        return 7
    return 48 if dataset.startswith("Sdwpfm") else 24
