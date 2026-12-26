from go.encoders.alphago import AlphaGoEncoder


class AlphaGoValueEncoder(AlphaGoEncoder):
    """The 48 policy planes plus one plane telling which colour is to play."""
    def __init__(self, board_size):
        super().__init__(board_size, use_player_plane=True)

    def name(self):
        return 'alphago_value'


def create(board_size):
    return AlphaGoValueEncoder(board_size)
