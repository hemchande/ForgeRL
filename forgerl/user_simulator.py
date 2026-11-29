"""Stateful, deterministic user simulator; never exposes hidden test outputs."""
from dataclasses import dataclass, field

@dataclass
class UserSimulator:
    task: dict
    updated: bool = False
    accepted: bool = False
    feedback: list = field(default_factory=list)

    def respond(self, action, observation, step):
        tool = action.get("tool")
        message = None
        if not self.updated and (observation.get("applied") or tool == "finish" or step >= 4):
            self.updated = True
            message = "Requirement update: " + self.task["update"] + " Preserve the original solve(xs) interface."
        elif observation.get("error"):
            message = "Please recover from that failed action before continuing."
        elif tool == "finish" and not self.accepted:
            self.accepted = True
            message = "Please confirm the latest requirement is implemented and test relevant edge cases before finishing."
        if message:
            self.feedback.append({"step":step,"message":message})
        return message

    @property
    def goal(self):
        return self.task["update"] if self.updated else self.task["goal"]
