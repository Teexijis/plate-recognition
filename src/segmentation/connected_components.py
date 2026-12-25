from collections import deque

import numpy as np


class ComponentStats:
    def __init__(self, label, x, y, w, h, area, cx, cy):
        self.label = label
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.area = area
        self.cx = cx
        self.cy = cy


def connected_components_with_stats(binary, connectivity=8):
    if connectivity != 4 and connectivity != 8:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    foreground = binary > 0

    if height == 0 or width == 0 or not np.any(foreground):
        return 1, labels, []

    if connectivity == 8:
        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]
    else:
        neighbors = [(-1, 0), (0, -1), (0, 1), (1, 0)]

    stats = []
    comp_id = 0

    for start_y in range(height):
        for start_x in range(width):
            if not foreground[start_y, start_x]:
                continue
            if labels[start_y, start_x] != 0:
                continue

            comp_id += 1
            queue = deque()
            queue.append((start_y, start_x))
            labels[start_y, start_x] = comp_id

            min_x = start_x
            max_x = start_x
            min_y = start_y
            max_y = start_y
            area = 0
            sum_x = 0
            sum_y = 0

            while len(queue) > 0:
                cy, cx = queue.popleft()
                area += 1
                sum_x += cx
                sum_y += cy

                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy

                for dy, dx in neighbors:
                    ny = cy + dy
                    nx = cx + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if foreground[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = comp_id
                            queue.append((ny, nx))

            comp = ComponentStats(
                label=comp_id,
                x=min_x,
                y=min_y,
                w=max_x - min_x + 1,
                h=max_y - min_y + 1,
                area=area,
                cx=sum_x / area,
                cy=sum_y / area,
            )
            stats.append(comp)

    return comp_id + 1, labels, stats
