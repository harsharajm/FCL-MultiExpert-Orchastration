import torch


def compute_prototype_weight(features, proto, temperature=0.2, eps=1e-6):

    # features: (num_samples, dim)
    # proto: (dim,)

    dist = torch.cdist(features, proto.unsqueeze(0)).squeeze(1)
    p = 1 / (dist + eps)
    p_min, p_max = p.min(), p.max()
    if p_max == p_min:
        alpha = torch.zeros_like(p)
    else:
        alpha = (p - p_min) / (p_max - p_min)

    weight = torch.nn.functional.softmax(alpha / temperature, dim=0)

    return weight


def raw_collate_fn(batch):
    images, labels = zip(*batch)

    labels = torch.tensor(labels)
    return images, labels


def detach_params(params):
    for key, value in params.items():
        params[key] = value.clone().detach().cpu()

    return params


def count_parameters(model, trainable=False):
    if trainable:
        return sum(param.numel() for param in model.parameters() if param.requires_grad)
    else:
        return sum(param.numel() for param in model.parameters())
