
"""
Counting logic:
- Maintains centroid history per track_id
- Defines a horizontal line at y = line_position
- For each track, if centroid crosses line from bottom->top => IN
  if top->bottom => OUT
- Avoid double counting using track state and counted set
"""

from collections import defaultdict, deque

class LineCounter:
    def __init__(self, line_position=300, direction='horizontal', buffer_len=30):
        """
        line_position: y coordinate of horizontal line
        direction: 'horizontal' currently supported
        buffer_len: length of centroid history to keep for each track
        """
        self.line_position = line_position
        self.direction = direction
        self.centroid_history = defaultdict(lambda: deque(maxlen=buffer_len))
        self.count_in = 0
        self.count_out = 0
        self.counted_ids = set()  # track ids already counted (optional per crossing)
        # To allow re-counting after someone re-enters, you can clear entries after some time.
        self.track_state = {}  # track_id -> last_side ('above'|'below'|'unknown')

    @staticmethod
    def get_centroid(bbox):
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy

    def update(self, tracks):
        """
        tracks: list of track dicts with 'track_id' and 'bbox'
        Updates centroid history and checks for crossing.
        Returns: list of events like [{'track_id', 'event': 'in'/'out'}]
        """
        events = []
        for t in tracks:
            tid = t['track_id']
            bbox = t['bbox']
            cx, cy = self.get_centroid(bbox)
            self.centroid_history[tid].append((cx, cy))

            # Determine current side relative to the line
            side = 'below' if cy > self.line_position else 'above'
            prev_side = self.track_state.get(tid, 'unknown')

            # If prev_side unknown, just set
            if prev_side == 'unknown':
                self.track_state[tid] = side
                continue

            # If crossing happened
            if side != prev_side:
                # Determine direction
                # if moved from below -> above : IN (according to your spec)
                if prev_side == 'below' and side == 'above':
                    self.count_in += 1
                    events.append({'track_id': tid, 'event': 'in'})
                # if moved from above -> below : OUT
                elif prev_side == 'above' and side == 'below':
                    self.count_out += 1
                    events.append({'track_id': tid, 'event': 'out'})

                # Update stored state
                self.track_state[tid] = side

        return events

    def get_counts(self):
        return int(self.count_in), int(self.count_out)
