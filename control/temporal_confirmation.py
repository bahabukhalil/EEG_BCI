"""
Temporal Confirmation Module
Reduces false positives in real-time EEG classification
"""

from collections import deque

class TemporalConfirmation:
    def __init__(self, window_size=3):
        """
        window_size: number of consecutive predictions required
        """
        self.buffer = deque(maxlen=window_size)

    def update(self, prediction):
        """
        Add new prediction and check if confirmed
        """
        self.buffer.append(prediction)

        if len(self.buffer) < self.buffer.maxlen:
            return None

        # All predictions must match
        if all(p == self.buffer[0] for p in self.buffer):
            return self.buffer[0]

        return None
