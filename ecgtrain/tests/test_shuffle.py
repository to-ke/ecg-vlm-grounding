import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from ecgtrain.analysis.shuffle import frozen_donors,verify_assignment

class DonorIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.source = SimpleNamespace(sample_id='q1',image=SimpleNamespace(sha256='image1'))
        self.donor = SimpleNamespace(source=SimpleNamespace(patient_id='p2'),image=SimpleNamespace(sha256='image2'))
        self.original = dict(donor_sample_id='q2',prompt='Question?')
        self.row = dict(donor_sample_id='q2',donor_patient_id='p2',donor_image_sha256='image2',
                        original_image_sha256='image1',prompt='Question?')

    def test_verified_donor(self):
        verify_assignment(self.row,self.original,self.source,self.donor)

    def test_different_donor_with_matching_patient_and_image_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Donor or prompt mismatch'):
            verify_assignment(self.row | {'donor_sample_id': 'q3'},self.original,self.source,self.donor)

    def test_prompt_patient_and_both_image_identities(self):
        for key in ['prompt','donor_patient_id','original_image_sha256','donor_image_sha256']:
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify_assignment(self.row | {key: 'other'},self.original,self.source,self.donor)

    def test_modified_original_donor_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'donors.jsonl'
            p.write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                frozen_donors(p,{})
