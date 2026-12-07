import random

import numpy as np

SEED = 2102
SIZE_X = 5000
SIZE_Y = 5000


def generate_points(start_points=20, next_points=20000, seed=SEED):
    rng = random.Random(seed)
    points = []
    seen = set()

    for _ in range(start_points):
        point = (rng.randint(-SIZE_X, SIZE_X), rng.randint(-SIZE_Y, SIZE_Y))
        while point in seen:
            point = (rng.randint(-SIZE_X, SIZE_X), rng.randint(-SIZE_Y, SIZE_Y))
        points.append(point)
        seen.add(point)

    for _ in range(next_points):
        while True:
            x, y = rng.choice(points)
            x_offset = rng.randint(max(-100, -SIZE_X - x), min(100, SIZE_X - x))
            y_offset = rng.randint(max(-100, -SIZE_Y - y), min(100, SIZE_Y - y))
            point = (x + x_offset, y + y_offset)
            if point not in seen:
                break

        points.append(point)
        seen.add(point)

    return np.asarray(points, dtype=np.int32)


if __name__ == "__main__":
    points = generate_points()
    print(f"Generated {len(points)} points")
