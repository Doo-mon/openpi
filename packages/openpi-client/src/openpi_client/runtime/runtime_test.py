from openpi_client.runtime import runtime


class _Environment:
    def __init__(self):
        self.observation = {"state": 1, "reset_agent": True}
        self.action = None

    def reset(self):
        pass

    def get_observation(self):
        return dict(self.observation)

    def apply_action(self, action):
        self.action = action

    def is_episode_complete(self):
        return False


class _Agent:
    def __init__(self):
        self.reset_count = 0
        self.observation = None

    def reset(self):
        self.reset_count += 1

    def get_action(self, observation):
        self.observation = observation
        return {"actions": [0]}


def test_step_resets_agent_and_removes_control_signal():
    environment = _Environment()
    agent = _Agent()
    runner = runtime.Runtime(environment=environment, agent=agent, subscribers=[])

    runner._step()

    assert agent.reset_count == 1
    assert agent.observation == {"state": 1}
    assert environment.action == {"actions": [0]}
