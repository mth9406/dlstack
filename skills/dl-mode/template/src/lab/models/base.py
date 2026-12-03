"""Model specs. A spec stores how to build a model. `build()` runs inside the recipe, after the
distributed setup, so loading happens once per process at the right time.

Add a new architecture as an nn.Module in its own file under lab/models and reference it through
`Custom`. Add a new way of loading models as a ModelSpec subclass.
"""

import re
from pathlib import Path
from typing import Optional

import torch
from torch import nn

_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def require_pinned(name_or_path: str, revision: Optional[str]) -> None:
    """A Hub id must name a commit hash so the run can be reproduced."""
    if Path(name_or_path).exists():
        return
    if revision is None or not _COMMIT.match(revision):
        raise ValueError(
            f"{name_or_path!r} is not a local path, so `revision` must be a 40-character commit hash, got {revision!r}. "
            "Pin it, or point at a local snapshot."
        )


def torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown torch dtype {name!r}")
    return dtype


def _hf_dtype_kwarg(name: str) -> dict:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype" if major >= 5 else "torch_dtype": torch_dtype(name)}


class ProcessorSpec:
    """How to build the tokenizer or processor that goes with a model."""

    def build(self):
        raise NotImplementedError


class HFProcessor(ProcessorSpec):
    """A Hugging Face tokenizer or processor.

    Args:
        name_or_path: Local directory, or a Hub id pinned with `revision`.
        revision: Commit hash. Required for Hub ids.
        processor_class: AutoTokenizer for text models, AutoProcessor for VLMs.
    """

    def __init__(self, name_or_path: str, revision: Optional[str] = None, processor_class: str = "AutoTokenizer"):
        require_pinned(name_or_path, revision)
        self.name_or_path, self.revision, self.processor_class = name_or_path, revision, processor_class

    def build(self):
        import transformers

        return getattr(transformers, self.processor_class).from_pretrained(self.name_or_path, revision=self.revision)


class ByteTokenizer(ProcessorSpec):
    """Byte-level tokenizer (ByT5) that needs no download. Vocabulary size 384. For smoke tests."""

    def build(self):
        from transformers import ByT5Tokenizer

        return ByT5Tokenizer()


class ModelSpec:
    """How to build a model and its processor."""

    def build(self) -> nn.Module:
        raise NotImplementedError

    def processor(self):
        return None


class HFPretrained(ModelSpec):
    """A Hugging Face checkpoint loaded with from_pretrained. Also loads a recipe's `final/` directory.

    Args:
        name_or_path: Local directory, or a Hub id pinned with `revision`.
        revision: Commit hash. Required for Hub ids.
        auto_class: transformers class used to load, such as AutoModelForCausalLM or AutoModelForImageTextToText.
        processor_class: AutoTokenizer for text models, AutoProcessor for VLMs. Empty for none.
        dtype: torch dtype name of the loaded weights.
        attn_implementation: sdpa, flash_attention_2, or eager. Empty for the library default.
        trust_remote_code: Run model code shipped with the checkpoint. Keep false unless the code was reviewed.
    """

    def __init__(
        self,
        name_or_path: str,
        revision: Optional[str] = None,
        auto_class: str = "AutoModelForCausalLM",
        processor_class: Optional[str] = "AutoTokenizer",
        dtype: str = "bfloat16",
        attn_implementation: Optional[str] = "sdpa",
        trust_remote_code: bool = False,
    ):
        require_pinned(name_or_path, revision)
        self.name_or_path, self.revision, self.auto_class = name_or_path, revision, auto_class
        self.processor_class, self.dtype = processor_class, dtype
        self.attn_implementation, self.trust_remote_code = attn_implementation, trust_remote_code

    def build(self) -> nn.Module:
        import transformers

        kwargs = {"revision": self.revision, "trust_remote_code": self.trust_remote_code, **_hf_dtype_kwarg(self.dtype)}
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        return getattr(transformers, self.auto_class).from_pretrained(self.name_or_path, **kwargs)

    def processor(self):
        if not self.processor_class:
            return None
        import transformers

        cls = getattr(transformers, self.processor_class)
        return cls.from_pretrained(self.name_or_path, revision=self.revision, trust_remote_code=self.trust_remote_code)


class HFFromConfig(ModelSpec):
    """A Hugging Face architecture with random initialization, for pre-training.

    Args:
        model_type: Config type registered in transformers, such as llama or qwen2.
        config: Overrides for the config, such as hidden_size, num_hidden_layers, vocab_size.
        auto_class: transformers class used to build, such as AutoModelForCausalLM.
        attn_implementation: sdpa, flash_attention_2, or eager. Empty for the library default.
        processor: Tokenizer that matches vocab_size.
    """

    def __init__(
        self,
        model_type: str,
        config: Optional[dict] = None,
        auto_class: str = "AutoModelForCausalLM",
        attn_implementation: Optional[str] = "sdpa",
        processor: Optional[ProcessorSpec] = None,
    ):
        self.model_type, self.config, self.auto_class = model_type, config or {}, auto_class
        self.attn_implementation, self._processor = attn_implementation, processor

    def build(self) -> nn.Module:
        import transformers

        config = transformers.AutoConfig.for_model(self.model_type, **self.config)
        kwargs = {"attn_implementation": self.attn_implementation} if self.attn_implementation else {}
        return getattr(transformers, self.auto_class).from_config(config, **kwargs)

    def processor(self):
        return self._processor.build() if self._processor else None


class DiffusersFromConfig(ModelSpec):
    """A diffusers model with random initialization, such as UNet2DModel or DiTTransformer2DModel.

    Args:
        class_name: Model class exported by diffusers.
        config: Constructor arguments of that class.
    """

    def __init__(self, class_name: str, config: Optional[dict] = None):
        self.class_name, self.config = class_name, config or {}

    def build(self) -> nn.Module:
        import diffusers

        return getattr(diffusers, self.class_name)(**self.config)


class DiffusersPretrained(ModelSpec):
    """A diffusers model loaded with from_pretrained.

    Args:
        class_name: Model class exported by diffusers, such as UNet2DModel or SD3Transformer2DModel.
        name_or_path: Local directory, or a Hub id pinned with `revision`.
        revision: Commit hash. Required for Hub ids.
        subfolder: Component folder inside a pipeline repository, such as unet or transformer.
    """

    def __init__(self, class_name: str, name_or_path: str, revision: Optional[str] = None, subfolder: Optional[str] = None):
        require_pinned(name_or_path, revision)
        self.class_name, self.name_or_path, self.revision, self.subfolder = class_name, name_or_path, revision, subfolder

    def build(self) -> nn.Module:
        import diffusers

        cls = getattr(diffusers, self.class_name)
        return cls.from_pretrained(self.name_or_path, subfolder=self.subfolder, revision=self.revision)


class Custom(ModelSpec):
    """An architecture defined in lab.models.

    Args:
        module: The architecture, as class_path and init_args.
        checkpoint: State dict written by a recipe (final/model.pt). Empty for random initialization.
    """

    def __init__(self, module: nn.Module, checkpoint: Optional[str] = None):
        self.module, self.checkpoint = module, checkpoint

    def build(self) -> nn.Module:
        if self.checkpoint:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            self.module.load_state_dict(state)
        return self.module
