from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    model_type: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Model name is required")

        if not isinstance(self.model_type, str) or not self.model_type.strip():
            raise ValueError("Model type is required")