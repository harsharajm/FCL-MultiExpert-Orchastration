import copy


def scale_state_dict(state_dict, scale):
    return {key: value * scale for key, value in state_dict.items()}


def add_state_dicts(state_dict1, state_dict2):
    if state_dict1.keys() != state_dict2.keys():
        raise ValueError("Keys of state_dict1 and state_dict2 are not the same")

    return {key: state_dict1[key] + state_dict2[key] for key in state_dict1}


def sum_state_dicts(state_dicts):
    if not state_dicts:
        return {}

    state_dict_sum = copy.deepcopy(state_dicts[0])
    for state_dict in state_dicts[1:]:
        state_dict_sum = add_state_dicts(state_dict_sum, state_dict)

    return state_dict_sum
