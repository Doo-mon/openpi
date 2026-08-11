
from openpi_client.runtime.subscriber import Subscriber
from typing_extensions import override


class FrankaRealSubscriber(Subscriber):

    def __init__(self):
        super().__init__()


    @override
    def on_episode_start(self) -> None:
        """Called when an episode starts."""


    @override
    def on_step(self, observation: dict, action: dict) -> None:
        """Append a step to the episode."""


    def on_episode_end(self) -> None:
        """Called when an episode ends."""
