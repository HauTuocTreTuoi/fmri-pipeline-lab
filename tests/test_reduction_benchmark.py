import unittest
import numpy as np
from scipy.sparse import diags
from lab.reduction_benchmark import (standardize, graph_embedding, alternative, digest,
    splits_for, score_features, landmark_indices)

class ReductionTests(unittest.TestCase):
    def test_scale_orientation(self):
        x=np.arange(24,dtype=float).reshape(12,2)
        a=standardize(x)
        np.testing.assert_allclose(a.mean(0),0,atol=1e-12)
        np.testing.assert_allclose(a.std(0),1)
        np.testing.assert_allclose(a,standardize(x*np.array([2,-5])+10))
    def test_graph_embeddings_repeat(self):
        n=120
        w=diags([np.linspace(.5,1,n-1),np.linspace(.5,1,n-1)],[-1,1],shape=(n,n))
        for dm in (False,True):
            z,d=graph_embedding(w,dm)
            z2,_=graph_embedding(w,dm)
            np.testing.assert_allclose(z,z2,atol=1e-9)
            self.assertEqual(z.shape,(n,2))
            self.assertEqual(d["connected_components"],1)
    def test_disconnected(self):
        from scipy.sparse import eye
        with self.assertRaisesRegex(ValueError,"disconnected"):
            graph_embedding(eye(10))
    def test_feature_reducers_repeat(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(150,8))
        for name in ("pca","kernel_pca","isomap"):
            z,d=alternative(x,name,12,100)
            z2,_=alternative(x,name,12,100)
            self.assertEqual(z.shape,(150,2))
            np.testing.assert_allclose(z,z2,atol=1e-8)
        ix=landmark_indices(150,100)
        self.assertEqual(len(np.unique(ix)),100)
    def test_paired_classifier(self):
        rng=np.random.default_rng(7)
        y=np.tile([0,1],20).astype(np.int8)
        x=rng.normal(size=(40,2))+y[:,None]
        splits,a=splits_for(y,3,True,0)
        splits2,b=splits_for(y,3,True,0)
        self.assertEqual(a,b)
        scores,p=score_features(x,y,splits,2.5)
        scores2,p2=score_features(x,y,splits2,2.5)
        self.assertEqual(scores,scores2)
        self.assertEqual(digest(p),digest(p2))
        self.assertEqual(p.shape,(3,40))

if __name__=="__main__":
    unittest.main()
