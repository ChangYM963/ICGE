"""Formal ICGE architecture with the original shared-backbone initialization."""
from types import SimpleNamespace
import torch
from .backbone import PaperConfig, VariationalEncoder, SketchDecoder
from .incremental import IncrementalDesigner
from .editor import EditorConfig


def build_icge(seed=1701):
    """Construct the 10,988-parameter formal architecture, without trained weights.

    Keep the original shared-backbone initialization order so that a seed has
    the same initial weights as the local experiment implementation.
    """
    torch.manual_seed(seed)
    config = PaperConfig(input_dim=64, hidden_dim=16, latent_dim=4,
                         rank=2, temperature=0.01, zeta=0.1)
    shared = SimpleNamespace(config=config, encoder=VariationalEncoder(config),
                             sketch_decoder=SketchDecoder(config))
    model = IncrementalDesigner(config, EditorConfig(context_dim=16, hidden_dim=24, max_edits=12))
    model.load_backbone(shared)
    return model
