"""
Prosthetic State Machine
Controls valid transitions only
"""

class StateMachine:
    def __init__(self):
        self.state = "REST"

    def update(self, confirmed_command):
        """
        Valid transitions only
        """
        if confirmed_command == self.state:
            return None  # no change

        if self.state == "REST" and confirmed_command == "ACTION":
            self.state = "ACTION"
            return "ACTION"

        if self.state == "ACTION" and confirmed_command == "REST":
            self.state = "REST"
            return "REST"

        return None
