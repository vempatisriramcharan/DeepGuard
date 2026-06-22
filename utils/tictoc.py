import time
from datetime import datetime

class TicToc:
    """
    A simple timer utility for measuring execution time.
    """
    def __init__(self):
        self.start_time = None
        self.end_time = None

    def tic(self):
        """Start the timer."""
        self.start_time = time.time()
        print(f"[*] Process started at: {datetime.now().strftime('%H:%M:%S')}")

    def toc(self):
        """Stop the timer and return the duration."""
        if self.start_time is None:
            return 0
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        print(f"[*] Process ended at: {datetime.now().strftime('%H:%M:%S')}")
        print(f"[*] Total duration: {duration:.2f} seconds")
        return duration

    def get_times(self):
        """Return start and end times as formatted strings."""
        start = datetime.fromtimestamp(self.start_time).strftime('%H:%M:%S') if self.start_time else "N/A"
        end = datetime.fromtimestamp(self.end_time).strftime('%H:%M:%S') if self.end_time else "N/A"
        return start, end
