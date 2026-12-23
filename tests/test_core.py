import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import TemporalLSTM
from src.pipeline import latent_metrics


class CoreTests(unittest.TestCase):
    def test_temporal_shapes_and_loss(self):
        model=TemporalLSTM(input_dim=8,hidden_dim=5,latent_dim=3)
        x=torch.randn(2,4,8); z=model(x)
        total,smooth,preserve=model.loss(x,z)
        self.assertEqual(tuple(z.shape),(2,4,3))
        self.assertTrue(torch.isfinite(total))

    def test_latent_metrics(self):
        z=np.array([[0.,0.],[1.,1.],[2.,2.]])
        m=latent_metrics(z)
        self.assertEqual(set(m),{"LSI","TDI","LVI"})
        self.assertGreater(m["LVI"][-1],0)


if __name__=="__main__": unittest.main()
