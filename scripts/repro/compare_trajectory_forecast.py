import numpy as np
from diagnose_trajectory_dynamics import turn_type


def strong_turns(delta, cutoff):
    return turn_type(delta) * (np.minimum(np.abs(delta[:, :-1]), np.abs(delta[:, 1:])) >= cutoff)


def turn_metrics(target, predicted, cutoff):
    actual_change, predicted_change = np.diff(target, axis=1), np.diff(predicted, axis=1)
    truth = strong_turns(actual_change, cutoff)
    estimate = strong_turns(predicted_change, cutoff)
    actual_turn = truth != 0
    near = np.zeros_like(actual_change, dtype=bool)
    near[:, :-1] |= actual_turn
    near[:, 1:] |= actual_turn
    right_direction = actual_change * predicted_change > 0
    actual_count = int(actual_turn.sum())
    predicted_count = int((estimate != 0).sum())
    actual_matched = np.zeros_like(actual_turn)
    predicted_matched = np.zeros_like(actual_turn)
    timing_error = amplitude_error = 0.0
    width = truth.shape[1]
    # Match same-type turns in each forecast window, prioritizing smaller timing errors.
    for offset in (0, -1, 1, -2, 2):
        actual_slice = slice(max(0, -offset), min(width, width - offset))
        predicted_slice = slice(max(0, offset), min(width, width + offset))
        matches = (
            actual_turn[:, actual_slice]
            & (truth[:, actual_slice] == estimate[:, predicted_slice])
            & ~actual_matched[:, actual_slice]
            & ~predicted_matched[:, predicted_slice]
        )
        timing_error += abs(offset) * int(matches.sum())
        error = target[:, 1:-1][:, actual_slice] - predicted[:, 1:-1][:, predicted_slice]
        amplitude_error += float(np.abs(error[matches]).sum())
        actual_matched[:, actual_slice] |= matches
        predicted_matched[:, predicted_slice] |= matches
    matched = int(actual_matched.sum())
    return {
        "strong_turns": actual_count,
        "predicted_strong_turns": predicted_count,
        "near_turn_direction_accuracy": float(right_direction[near].mean())
        if actual_count
        else None,
        "turn_level_mae_norm": float(
            np.abs(predicted[:, 1:-1] - target[:, 1:-1])[actual_turn].mean()
        )
        if actual_count
        else None,
        "exact_turn_recall": float((estimate == truth)[actual_turn].mean())
        if actual_count
        else None,
        "within_2_matched_turns": matched,
        "within_2_turn_precision": matched / predicted_count if predicted_count else None,
        "within_2_turn_recall": matched / actual_count if actual_count else None,
        "within_2_turn_f1": 2 * matched / (actual_count + predicted_count)
        if actual_count + predicted_count
        else None,
        "matched_turn_timing_mae_steps": timing_error / matched if matched else None,
        "matched_turn_level_mae_norm": amplitude_error / matched if matched else None,
    }
