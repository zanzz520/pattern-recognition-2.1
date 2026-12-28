import unittest
import numpy as np
from mimic_pipeline.mining import prompt_scores


class PromptScoringTests(unittest.TestCase):
    def test_assignment_formula_and_no_forced_conflicts(self):
        image=np.array([[1.,0.],[0.,1.]],dtype=np.float32)
        bank=np.tile(np.array([[1.,0.],[1.,0.],[0.,1.]],dtype=np.float32),(5,1,1))
        confidence,score,_=prompt_scores(image,bank,2.)
        np.testing.assert_allclose(score,np.tile([[2.],[-2.]],(1,5)))
        np.testing.assert_allclose(confidence,1/(1+np.exp(-score)))
        bank[:]=[1.,0.]
        confidence,score,_=prompt_scores(image,bank,2.)
        np.testing.assert_array_equal(confidence,np.full((2,5),.5))

    def test_invalid_scale_or_nonunit_prompt_fails(self):
        image=np.eye(2,dtype=np.float32)
        bank=np.tile(np.array([[1.,0.],[1.,0.],[0.,1.]],dtype=np.float32),(5,1,1))
        for scale in [0.,-1.,np.nan]:
            with self.assertRaises(ValueError):prompt_scores(image,bank,scale)
        with self.assertRaises(ValueError):prompt_scores(image,bank*2,2.)


if __name__=='__main__':unittest.main()
