"""Parameter-efficient fine-tuning settings."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LoraSpec:
    """LoRA adapter settings (Hu et al., 2021), passed to PEFT."""

    r: int = field(default=16, metadata={"help": "Adapter rank."})
    lora_alpha: int = field(default=32, metadata={"help": "Scaling numerator; the update is scaled by lora_alpha / r."})
    lora_dropout: float = field(default=0.0, metadata={"help": "Dropout on the adapter input."})
    target_modules: Optional[list] = field(default=None, metadata={"help": "Module names to adapt. Empty uses PEFT's default for known architectures; custom models must list them."})
    task_type: Optional[str] = field(default=None, metadata={"help": "PEFT task type, such as CAUSAL_LM. Empty for diffusion and custom models."})

    def build(self):
        from peft import LoraConfig

        return LoraConfig(r=self.r, lora_alpha=self.lora_alpha, lora_dropout=self.lora_dropout, target_modules=self.target_modules, task_type=self.task_type)
