from networks.alphaGo import alphaGoModel


def alphago_model(input_shape, is_policy_net=False, num_filters=192):
    return alphaGoModel(input_shape, is_policy_net, num_filters)
