"""One dice round of Risk as a single random number.

Fair dice make every possible roll equally likely, so an outcome picked in proportion to how many rolls give it happens
exactly as often as with real dice.

Step 1 (once, at import): go through every possible roll and count how often the attacker loses 0, 1 or 2 armies.
Step 2 (every attack):    take one random number and see which share of those counts it falls in.
"""
from itertools import product


def count_rolls(attack_dice: int, defence_dice: int) -> list[int]:
    """counts[i] = in how many of all possible rolls the attacker loses i armies.

    Every die has 6 equally likely faces, so every one of the 6 ** (attack_dice + defence_dice) rolls is equally likely.
    Counting them therefore gives the exact probabilities: nothing is estimated.
    """
    pairs = min(attack_dice, defence_dice)                  # armies at stake: highest vs highest, then second vs second
    counts = [0] * (pairs + 1)                              # the attacker loses 0 .. pairs of them
    for roll in product(range(1, 7), repeat=attack_dice + defence_dice):
        attack = sorted(roll[:attack_dice], reverse=True)
        defence = sorted(roll[attack_dice:], reverse=True)
        lost = sum(a <= d for a, d in zip(attack, defence))     # a tie goes to the defender
        counts[lost] += 1
    return counts


# every dice combination the game allows: attacker 1-3, defender 1-2
COUNTS = {(a, d): count_rolls(a, d) for a in (1, 2, 3) for d in (1, 2)}


def roll_dice(attack_dice: int, defence_dice: int, rng) -> int:
    """Roll the dice: how many armies the attacker loses this round. The defender loses min(attack_dice, defence_dice) minus that.

    Lay the counts side by side on a line as long as their sum, pick a random point on the line, and answer which
    piece it landed in. A piece is hit in proportion to its length, which is its probability.

        3 vs 2:   |---- lose 0: 2890 ----|--- lose 1: 2611 ---|-- lose 2: 2275 --|
                  0                    2890                 5501              7776
    """
    counts = COUNTS[attack_dice, defence_dice]
    point = rng.random() * sum(counts)                      # rng.random() is uniform on [0, 1)
    end = 0
    for lost, count in enumerate(counts):
        end += count                                        # where this piece ends
        if point < end:
            return lost
    raise AssertionError("unreachable: point is always below the sum of the counts")
