from abc import ABC, abstractmethod

class Adapter(ABC):
    """All adapters return original-resolution integer masks: 0 background, 1 cardiac, 2 thorax."""
    @abstractmethod
    def prepare(self, path): ...
    @abstractmethod
    def forward(self, prepared): ...
    @abstractmethod
    def finish(self, output, prepared): ...
    def metadata(self): return {}
