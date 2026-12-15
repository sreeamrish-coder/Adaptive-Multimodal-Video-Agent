def process_reward(
    probability_improvement,
    process_cost=0.03
):
    return 1.5 * probability_improvement - process_cost


def skip_reward(skip_cost=0.005):
    return -skip_cost


def jump_reward(jump_cost=0.01):
    return -jump_cost


def stop_reward(
    prediction_correct,
    processed_ratio,
    efficiency_weight=0.8
):
    correctness_reward = (
        2.0 if prediction_correct else -2.0
    )

    efficiency_bonus = (
        efficiency_weight * (1.0 - processed_ratio)
    )

    return correctness_reward + efficiency_bonus


def calculate_reward(
    action,
    probability_improvement=0.0,
    prediction_correct=None,
    processed_ratio=0.0
):
    if action == 0:
        return process_reward(probability_improvement)

    elif action == 1:
        return skip_reward()

    elif action == 2:
        return jump_reward()

    elif action == 3:
        if prediction_correct is None:
            raise ValueError(
                "prediction_correct is required for STOP."
            )

        return stop_reward(
            prediction_correct,
            processed_ratio
        )

    else:
        raise ValueError("Invalid PPO action.")
