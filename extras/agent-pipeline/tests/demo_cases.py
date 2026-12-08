"""Hand-written software fixtures only. No model outputs or benchmark scores."""
import itertools
import random


def fixture_output(s):
    """Construct placements without using the checker under test."""
    vertical = itertools.cycle(((1, 1), (3, 1)))
    horizontal = itertools.cycle(((4, 3), (4, 1)))
    return ''.join(f'{r} {c}\n' for r, c in
                   (next(vertical if tile == '0' else horizontal) for tile in s))


def input_groups():
    rng = random.Random(17)
    return {
        'exhaustive_short': [''.join(bits) for n in range(1, 8)
                             for bits in itertools.product('01', repeat=n)],
        'boundary': ['0' * 1000, '1' * 1000, '01' * 500, '10' * 500],
        'random_seed_17': [''.join(rng.choice('01') for _ in range(rng.randint(1, 1000)))
                           for _ in range(20)],
    }
