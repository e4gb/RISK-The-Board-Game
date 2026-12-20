"""Map data (own copy, no project imports). `classic()` is the standard 42-territory Risk board."""
from risk_engine import Board

# Classic board
_NAMES = ['Alaska', 'Northwest Territory', 'Greenland', 'Alberta', 'Ontario', 'Quebec', 'Western United States',
          'Eastern United States', 'Central America', 'Venezuela', 'Brazil', 'Peru', 'Argentina', 'North Africa',
          'Egypt', 'East Africa', 'Congo', 'South Africa', 'Madagascar', 'Iceland', 'Scandinavia', 'Great Britain',
          'Northern Europe', 'Ukraine', 'Western Europe', 'Southern Europe', 'Siberia', 'Yakutsk', 'Kamchatka',
          'Ural', 'Irkutsk', 'Mongolia', 'Japan', 'Afghanistan', 'China', 'Middle East', 'India', 'Siam',
          'Indonesia', 'New Guinea', 'Western Australia', 'Eastern Australia']
_EDGES = [(0, 1), (0, 3), (0, 28), (1, 2), (1, 3), (1, 4), (2, 4), (2, 5), (2, 19), (3, 4), (3, 6), (4, 5), (4, 6),
          (4, 7), (5, 7), (6, 7), (6, 8), (7, 8), (8, 9), (9, 10), (9, 11), (10, 11), (10, 12), (10, 13), (11, 12),
          (13, 14), (13, 15), (13, 16), (13, 24), (13, 25), (14, 15), (14, 25), (14, 35), (15, 16), (15, 17),
          (15, 18), (15, 35), (16, 17), (17, 18), (19, 20), (19, 21), (20, 21), (20, 22), (20, 23), (21, 22),
          (21, 24), (22, 23), (22, 24), (22, 25), (23, 25), (23, 29), (23, 33), (23, 35), (24, 25), (25, 35),
          (26, 27), (26, 29), (26, 30), (26, 31), (26, 34), (27, 28), (27, 30), (28, 30), (28, 31), (28, 32),
          (29, 33), (29, 34), (30, 31), (31, 32), (31, 34), (33, 34), (33, 35), (33, 36), (34, 36), (34, 37),
          (35, 36), (36, 37), (37, 38), (38, 39), (38, 40), (39, 41), (40, 41)]
_CONTINENTS = [(range(0, 9), 5), (range(9, 13), 2), (range(13, 19), 3), (range(19, 26), 5),
               (range(26, 38), 7), (range(38, 42), 2)]       # N. America, S. America, Africa, Europe, Asia, Australia

def classic() -> Board:
    return Board(42, _EDGES, _CONTINENTS, _NAMES)


# Other custom boards below:

def four_node() -> Board:
    """ Small square with edges along the square, with no continents and no bonuses """
    names = ['Node1', 'Node2', 'Node3', 'Node4']
    edges = [(0, 1), (0, 2), (1, 3), (2,3)]
    return Board(4, edges, [], names)



