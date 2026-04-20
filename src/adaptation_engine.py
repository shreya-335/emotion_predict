import time
from student_state import StudentSession

class EdTechAdaptationEngine:
    """
    EdTech adaptation rules:
      Confused  → slow down, show hint, suggest revision
      Bored     → speed up, add challenge
      Engaged   → maintain or gently increase pace
    """

    ADAPT_COOLDOWN       = 8.0    # seconds between pace changes
    CONFUSED_THRESHOLD   = 18     # frames of confusion before acting
    BORED_THRESHOLD      = 25     # frames of boredom before acting
    ENGAGED_THRESHOLD    = 30     # frames of engagement to speed up
    BREAK_AFTER_MINUTES  = 20.0

    def __init__(self, session: StudentSession):
        self.session   = session
        self.messages  = []

    def push_message(self, text, color=(255,255,255), duration=4.0):
        self.messages = [{'text': text, 'color': color,
                          'expires': time.time() + duration}]

    def get_active_message(self):
        now = time.time()
        self.messages = [m for m in self.messages if m['expires'] > now]
        return self.messages[0] if self.messages else None

    def evaluate(self, raw_pred: int) -> dict:
        s  = self.session
        s.push_state(raw_pred)

        dominant   = s.dominant_state()
        conf_ratio = s.confusion_ratio()
        eng_ratio  = s.engagement_ratio()
        cooldown_ok= s.time_since_last_adapt() > self.ADAPT_COOLDOWN

        instructions = {
            'pace':           s.pace,
            'pace_name':      s.pace_name(),
            'dominant_state': dominant,
            'conf_ratio':     conf_ratio,
            'eng_ratio':      eng_ratio,
            'action':         '',
            'action_color':   (255,255,255),
        }

        # ── Rule 1: Break suggestion ───────────────────────────────
        if s.session_minutes() > self.BREAK_AFTER_MINUTES and not s.break_suggested:
            s.break_suggested = True
            s.log_event("Break suggested")
            self.push_message("⏸ You've studied for 20min — take a 5-minute break!",
                              color=(0,200,255), duration=8.0)

        # ── Rule 2: Confused → slow down + hint ───────────────────
        elif s.confused_streak >= self.CONFUSED_THRESHOLD and cooldown_ok:
            changed = s.change_pace(-1, "student confused")
            if changed:
                s.slowdowns += 1
                s.hints_shown += 1
                self.push_message("😕 Confusion detected → Slowing down + showing hint",
                                  color=(0,140,255), duration=5.0)
            instructions['action']       = 'SHOW_HINT'
            instructions['action_color'] = (0,140,255)

        # ── Rule 3: High confusion ratio → revision ───────────────
        elif conf_ratio > 0.55 and cooldown_ok:
            s.log_event("Recommending revision")
            self.push_message("📖 Recommend: Review previous section",
                              color=(200,160,0), duration=5.0)
            s.last_adapt_time = time.time()

        # ── Rule 4: Bored → speed up ──────────────────────────────
        elif s.bored_streak >= self.BORED_THRESHOLD and cooldown_ok:
            changed = s.change_pace(+1, "student bored")
            if changed:
                s.speedups += 1
                self.push_message("😴 Boredom detected → Speeding up content",
                                  color=(100,220,100), duration=4.0)
            instructions['action_color'] = (100,220,100)

        # ── Rule 5: Engaged → reward + gentle speed up ────────────
        elif s.engaged_streak >= self.ENGAGED_THRESHOLD and cooldown_ok:
            changed = s.change_pace(+1, "student highly engaged")
            if changed:
                s.speedups += 1
                self.push_message("🌟 Great focus! Advancing to next topic",
                                  color=(50,200,100), duration=4.0)
            instructions['action_color'] = (50,200,100)

        instructions['action_text'] = self.get_active_message()
        return instructions