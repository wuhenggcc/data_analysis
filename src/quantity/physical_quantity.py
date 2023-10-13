from abc import ABC

class abWave(ABC):
    def __init__(self) -> None:
        super().__init__()


class TemperatureWave(abWave):
    def __init__(self):
        pass