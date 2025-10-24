
"""
Wrapper around deep-sort-realtime to provide track assignment given detections.
Assumes detections in format: list of [x1, y1, x2, y2, confidence, class_id]
"""

from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

class TrackerWrapper:
    def __init__(self, max_age=30, n_init=3, max_cosine_distance=0.2):
        # Create DeepSort tracker instance with default metric params
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_cosine_distance=max_cosine_distance,
            nn_budget=None,
            embedder="mobilenet",  # default embedder included in package
            half=True,
            bgr=True,
        )

    def update_tracks(self, detections, frame):
        """
        detections: list of dicts with keys: 'bbox' [x1,y1,x2,y2], 'confidence', 'class_id'
        frame: current frame (BGR)
        Returns: list of tracks: each track is dict:
                {'track_id', 'bbox' [x1,y1,x2,y2], 'confidence', 'class_id'}
        """
        dets_for_tracker = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            # deep-sort expects: (tlwh) top-left width height
            tlwh = [x1, y1, x2 - x1, y2 - y1]
            dets_for_tracker.append((tlwh, conf, det.get('class_id', 0)))

        # update returns a list of Track objects
        tracks = self.tracker.update_tracks(dets_for_tracker, frame=frame)

        out_tracks = []
        for trk in tracks:
            if not trk.is_confirmed():
                continue
            track_id = trk.track_id
            tlwh = trk.to_tlbr()  # returns [minx, miny, maxx, maxy] when using .to_tlbr()
            bbox = [int(tlwh[0]), int(tlwh[1]), int(tlwh[2]), int(tlwh[3])]
            out_tracks.append({
                'track_id': track_id,
                'bbox': bbox,
                'confidence': trk.det_conf if hasattr(trk, 'det_conf') else 1.0,
                'class_id': trk.det_class if hasattr(trk, 'det_class') else 0
            })
        return out_tracks
