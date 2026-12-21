"""AlphaGo networks. Inputs are channels-first (planes, 19, 19) like the encoder."""
import keras
from keras import layers

NUM_POINTS = 19 * 19


def _trunk(input_shape, num_filters, num_layers):
    model_layers = [keras.Input(shape=input_shape), layers.Permute((2, 3, 1))]
    for i in range(num_layers):
        model_layers.append(layers.Conv2D(num_filters, 5 if i == 0 else 3, padding='same',
                                          activation='relu', kernel_initializer='he_normal'))
    return model_layers


def alphaGoModel(input_shape, is_policy_net=False, num_filters=192, num_layers=12):
    model_layers = _trunk(input_shape, num_filters, num_layers)
    if is_policy_net:
        # one logit per point, then ONE softmax over all 361 points
        model_layers += [layers.Conv2D(1, 1),
                         layers.Flatten(),
                         layers.Activation('softmax', dtype='float32')]
    else:
        model_layers += [layers.Conv2D(1, 1, activation='relu', kernel_initializer='he_normal'),
                         layers.Flatten(),
                         layers.Dense(256, activation='relu'),
                         layers.Dense(1, activation='tanh', dtype='float32')]
    return keras.Sequential(model_layers)


def fast_policy_model(input_shape):
    """Small and cheap policy used for rollouts."""
    return alphaGoModel(input_shape, is_policy_net=True, num_filters=32, num_layers=3)
