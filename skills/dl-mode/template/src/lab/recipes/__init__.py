"""Training and evaluation procedures. Each recipe is one `python main.py <recipe>` subcommand.

Add a recipe as a function with typed arguments in its own file and register it here. Run
`make config-options` afterwards so configs/_options/ lists its options.
"""

from .diffusion import diffusion_ft, diffusion_pretrain
from .evaluate import evaluate
from .lm_pretrain import lm_pretrain
from .trl_recipes import dpo, grpo, sft

RECIPES = {
    "lm_pretrain": lm_pretrain,
    "diffusion_pretrain": diffusion_pretrain,
    "sft": sft,
    "dpo": dpo,
    "grpo": grpo,
    "diffusion_ft": diffusion_ft,
    "evaluate": evaluate,
}
