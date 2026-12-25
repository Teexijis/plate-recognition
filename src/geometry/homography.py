import numpy as np


def calculate_homography(src_points, dst_points):
    a = []
    b = []
    for (x, y), (u, v) in zip(src_points, dst_points):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(u)
        b.append(v)

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    coefficients = np.linalg.solve(a, b)

    h = np.append(coefficients, 1).reshape(3, 3)

    return h

def transform_point(point, h):
    x, y = point
    homogeneous_point = np.array([x, y, 1])
    transformed = h @ homogeneous_point
    u = transformed[0] / transformed[2]
    v = transformed[1] / transformed[2]

    return u, v