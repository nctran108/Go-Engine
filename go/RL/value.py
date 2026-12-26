import numpy as np

from keras.optimizers import SGD

from go import encoders, goboard, kerasutil
from go.agent import Agent
from go.agent.helpers import is_point_an_eye

__all__ = ['ValueAgent',
           'load_value_agent']

class ValueAgent(Agent):
    def __init__(self, model, encoder, policy = 'eps-greedy'):
        self.model = model
        self.encoder = encoder
        self.collector = None
        self.temperature = 0.0
        self.policy = policy

        self.last_move_value = 0

    def set_temperature(self, temperature):
        self.temperature = temperature

    def set_collector(self, collector):
        self.collector = collector

    def set_policy(self, policy):
        if policy not in ('eps-greedy', 'weighted'):
            raise ValueError('Policy must be either "eps-greedy" or "weighted"')
        self.policy = policy

    def select_move(self, game_state):
        # Loop over all legal moves
        moves = []
        board_tensors = []
        for move in game_state.legal_moves():
            if not move.is_play:
                continue
            next_state = game_state.apply_move(move)
            moves.append(move)
            board_tensors.append(self.encoder.encode(next_state))

        if not moves:
            return goboard.Move.pass_turn()

        board_tensors = np.array(board_tensors)

        # values of the next state from opponent's perspective
        opp_values = self.model.predict(board_tensors)
        opp_values = np.reshape(opp_values, len(moves))

        # Values from our perspective
        values = -opp_values

        if self.policy == 'eps-greedy':
            ranked_moves = self.rank_moves_eps_greedy(values)
        elif self.policy == 'weighted':
            ranked_moves = self.rank_moves_weighted(values)

        for move_idx in ranked_moves:
            move = moves[move_idx]
            if not is_point_an_eye(game_state.board, move.point, game_state.next_player):
                if self.collector is not None:
                    self.collector.record_decision(state=board_tensors[move_idx],
                                                    action=self.encoder.encode_point(move.point))
                self.last_move_value = float(values[move_idx])
                return move
        return goboard.Move.pass_turn()

    def rank_moves_eps_greedy(self, values):
        if np.random.random() < self.temperature:
            # Explore random moves.
            values = np.random.random(values.shape)
        # ranks the moves from worst to best
        ranked_moves = np.argsort(values)
        # return them in best to worst order
        return ranked_moves[::-1]

    def rank_moves_weighted(self, values):
        p = (values + 1) / np.sum(values + 1)  # values are in [-1, 1]
        p = np.power(p, 1.0 / self.temperature)
        p = p / np.sum(p)
        return np.random.choice(np.arange(0, len(values)),
                                size=len(values),
                                p=p,
                                replace=False)

    def serialize(self, h5file):
        h5file.create_group('encoder')
        h5file['encoder'].attrs['name'] = self.encoder.name()
        h5file['encoder'].attrs['board_width'] = self.encoder.board_width
        h5file['encoder'].attrs['board_height'] = self.encoder.board_height

        h5file.create_group('model')
        kerasutil.save_model_to_hdf5_group(self.model, h5file['model'])

    def train(self, experience, lr=0.1, batch_size=128):
        opt = SGD(learning_rate=lr)
        self.model.compile(loss='mse', optimizer=opt)

        n = experience.states.shape[0]
        y = np.zeros((n,))
        for i in range(n):
            reward = experience.rewards[i]
            y[i] = 1 if reward > 0 else -1
        
        self.model.fit(experience.states, y,
                        batch_size=batch_size,
                        epochs=1)

    def diagnostics(self):
        return {'value': self.last_move_value}

def load_value_agent(h5file, custom_objects=None, compile=True):
    model = kerasutil.load_model_from_hdf5_group(
        h5file['model'], custom_objects=custom_objects, compile=compile)
    encoder_name = h5file['encoder'].attrs['name']
    if not isinstance(encoder_name, str):
        encoder_name = encoder_name.decode('ascii')
    board_width = h5file['encoder'].attrs['board_width']
    board_height = h5file['encoder'].attrs['board_height']
    encoder = encoders.get_encoder_by_name(encoder_name, (board_width, board_height))
    return ValueAgent(model, encoder)