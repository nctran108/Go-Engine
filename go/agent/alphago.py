import numpy as np
from go.agent.base import Agent
from go.encoders.alphago import offset
from go.goboard import Move
from go.score import compute_game_result

__all__ = ['AlphaGoNode',
           'AlphaGoMCTS']


class AlphaGoNode:
    def __init__(self, prior=1.0):
        self.children = {}  # point index (None = pass) -> node
        self.prior = prior
        self.visit_count = 0
        self.q_value = 0.0  # from the point of view of the player who moved here

    def select_child(self, c_puct):
        total = np.sqrt(self.visit_count + 1)
        return max(self.children.items(),
                   key=lambda item: item[1].q_value +
                   c_puct * item[1].prior * total / (1 + item[1].visit_count))

    def update(self, value):
        self.visit_count += 1
        self.q_value += (value - self.q_value) / self.visit_count


class AlphaGoMCTS(Agent):
    """PUCT search guided by the policy network, evaluated by value net and rollouts."""
    def __init__(self, policy_agent, fast_policy_agent, value_agent,
                 lambda_value=0.5, num_simulations=200,
                 depth=50, rollout_limit=200, c_puct=5.0):
        Agent.__init__(self)
        self.policy_agent = policy_agent
        self.rollout_policy_agent = fast_policy_agent
        self.value_agent = value_agent

        self.lambda_value = lambda_value
        self.num_simulations = num_simulations
        self.depth = depth
        self.rollout_limit = rollout_limit
        self.c_puct = c_puct
        self.rng = np.random.default_rng()

    def select_move(self, game_state):
        # answer a pass with a pass when already ahead
        if game_state.last_move is not None and game_state.last_move.is_pass \
                and compute_game_result(game_state).winner == game_state.next_player:
            return Move.pass_turn()

        root = AlphaGoNode()
        self._expand(root, game_state)
        for _ in range(self.num_simulations):
            node, state, path = root, game_state, [root]
            while node.children and len(path) <= self.depth:
                point, node = node.select_child(self.c_puct)
                state = state.apply_move(self._to_move(point))
                path.append(node)
            if not state.is_over() and len(path) <= self.depth:
                self._expand(node, state)

            value = self._evaluate(state)  # for the player to move at the leaf
            for node in reversed(path):
                value = -value
                node.update(value)

        best = max(root.children, key=lambda point: root.children[point].visit_count)
        return self._to_move(best)

    def _to_move(self, point):
        if point is None:
            return Move.pass_turn()
        return Move.play(self.policy_agent.encoder.decode_point_index(point))

    def _policy(self, agent, state):
        """Probabilities over the sensible points, and which points those are."""
        planes = agent.encoder.encode(state)
        points = np.flatnonzero(planes[offset('sensibleness')])
        if len(points) == 0:
            return points, points
        probs = np.asarray(agent.model(planes[None], training=False))[0][points] + 1e-7
        return points, probs / probs.sum()

    def _expand(self, node, state):
        points, probs = self._policy(self.policy_agent, state)
        if len(points) == 0:
            node.children[None] = AlphaGoNode(1.0)
        for point, prob in zip(points, probs):
            node.children[int(point)] = AlphaGoNode(float(prob))

    def _evaluate(self, state):
        player = state.next_player
        if state.is_over():
            return 1.0 if state.winner() == player else -1.0
        value = 0.0
        if self.lambda_value < 1:
            planes = self.value_agent.encoder.encode(state)
            value = float(np.asarray(self.value_agent.model(planes[None], training=False))[0, 0])
        if self.lambda_value > 0:
            value = (1 - self.lambda_value) * value + self.lambda_value * self._rollout(state, player)
        return value

    def _rollout(self, state, player):
        for _ in range(self.rollout_limit):
            if state.is_over():
                break
            points, probs = self._policy(self.rollout_policy_agent, state)
            point = int(self.rng.choice(points, p=probs)) if len(points) else None
            state = state.apply_move(self._to_move(point))
        return 1.0 if compute_game_result(state).winner == player else -1.0

    def serialize(self, h5file):
        raise IOError("AlphaGoMCTS agent can't be serialized, "
                      "consider serializing the three underlying neural networks instead.")
