import time
from collections import deque

class StudentSession:
    """Tracks the student's session state for EdTech adaptation."""

    DIFFICULTY_LEVELS = {
        1: "Very Slow",
        2: "Slow",
        3: "Normal",
        4: "Fast",
        5: "Advanced"
    }

    def __init__(self):
        self.pace             = 3          # current content pace (1-5)
        self.session_start    = time.time()
        self.last_adapt_time  = time.time()
        self.state_history    = deque(maxlen=30)

        # Streaks
        self.confused_streak  = 0
        self.engaged_streak   = 0
        self.bored_streak     = 0

        # Flags
        self.hints_shown      = 0
        self.slowdowns        = 0
        self.speedups         = 0
        self.break_suggested  = False

        # Log
        self.event_log        = []

    def push_state(self, pred: int):
        self.state_history.append(pred)
        self._update_streaks(pred)

    def _update_streaks(self, pred):
        if pred == 1:   # Confused
            self.confused_streak += 1
            self.engaged_streak   = 0
            self.bored_streak     = 0
        elif pred == 0:  # Engaged
            self.engaged_streak  += 1
            self.confused_streak  = 0
            self.bored_streak     = 0
        else:            # Bored
            self.bored_streak    += 1
            self.confused_streak  = 0
            self.engaged_streak   = 0

    def dominant_state(self) -> int:
        if not self.state_history:
            return 2   # default neutral/bored
        from collections import Counter
        return Counter(self.state_history).most_common(1)[0][0]

    def confusion_ratio(self) -> float:
        if not self.state_history:
            return 0.0
        return list(self.state_history).count(1) / len(self.state_history)

    def engagement_ratio(self) -> float:
        if not self.state_history:
            return 0.0
        return list(self.state_history).count(0) / len(self.state_history)

    def session_minutes(self) -> float:
        return (time.time() - self.session_start) / 60.0

    def time_since_last_adapt(self) -> float:
        return time.time() - self.last_adapt_time

    def pace_name(self) -> str:
        return self.DIFFICULTY_LEVELS[self.pace]

    def change_pace(self, delta: int, reason: str) -> bool:
        new_pace = max(1, min(5, self.pace + delta))
        if new_pace != self.pace:
            self.pace = new_pace
            self.last_adapt_time = time.time()
            self.log_event(f"Pace → {self.pace_name()} ({reason})")
            return True
        return False

    def log_event(self, event: str):
        elapsed = self.session_minutes()
        entry   = f"[{elapsed:.1f}min] {event}"
        self.event_log.append(entry)
        print(f"  EVENT: {entry}")