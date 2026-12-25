import torch
from src.model import BrainTumorCNN

def test_output_shape():
    assert BrainTumorCNN()(torch.zeros(2, 1, 128, 128)).shape == (2, 4)
