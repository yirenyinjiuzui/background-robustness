import unittest

from analysis import ROOT, integrate, intervals, masking, pairs, quantile, read, study
from build import render


class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = study()

    def test_correct_counts(self):
        rows = self.data['summary']['All']
        self.assertEqual([rows['resnet'][k] for k in ('same','random','lost','recovered')],
                         [3673,3482,295,104])
        self.assertEqual([rows['convnext'][k] for k in ('same','random','lost','recovered')],
                         [3699,3446,366,113])
        self.assertAlmostEqual(rows['convnext']['drop']-rows['resnet']['drop'], 6200/4050)

    def test_class_reversal(self):
        vehicle = self.data['summary']['wheeled vehicle']
        self.assertGreater(vehicle['resnet']['drop'], vehicle['convnext']['drop'])
        for model in ('resnet','convnext'):
            self.assertEqual(sum(row[model]['n'] for k,row in self.data['summary'].items()
                                 if k != 'All'), 4050)

    def test_gains_count_against_loss(self):
        item = dict(category='demo', resnet='lost', convnext='recovered', count='2')
        stable = dict(category='demo', resnet='both_wrong', convnext='both_correct', count='3')
        summary = pairs([item, stable])['All']
        self.assertEqual(summary['resnet']['drop'], 40.)
        self.assertEqual(summary['convnext']['drop'], -40.)

    def test_malformed_pairs(self):
        row = dict(category='demo', resnet='lost', convnext='both_wrong', count=1)
        for bad in ([], [row,row], [dict(row,count=0)], [dict(row,resnet='unknown')]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pairs(bad)

    def test_paired_percentiles(self):
        self.assertEqual(quantile([1,2,3,4], .25), 1.75)
        self.assertEqual([round(x,2) for x in self.data['band']['difference']], [.47,2.62])
        records = read(ROOT/'bootstrap.csv')
        with self.assertRaises(ValueError):
            intervals(records[1:],4050)

    def test_curve_area(self):
        self.assertEqual(integrate([1]*5), 1)
        self.assertEqual(integrate([5,10,15,20,24]), 14.5)
        with self.assertRaises(ValueError):
            integrate([0,1,2,3,float('nan')])

    def test_incomplete_curves(self):
        raw = read(ROOT/'masking.csv')
        for rows in (raw[1:], raw+[raw[-1]]):
            with self.assertRaises(ValueError):
                masking(rows)

    def test_method_sensitivity(self):
        for model, expected in [('ResNet-50',['Occlusion','Grad-CAM']),
                                ('ConvNeXt-Tiny',['Grad-CAM','Occlusion'])]:
            for idx,fill in enumerate(('image_mean','blur')):
                selected = [r for r in self.data['curves'] if r['stage']=='selection'
                            and r['fill']==fill and r['model']==model and r['method']!='Random']
                self.assertEqual(max(selected,key=lambda r:r['score'])['method'],expected[idx])
                fixed = next(r for r in self.data['held'] if r['model']==model and r['fill']==fill)
                self.assertEqual(fixed['method'],expected[0])
                self.assertGreater(float(fixed['low_pp']),0.)

    def test_heldout_scores(self):
        mean = {r['model']:round(float(r['advantage_pp']),2) for r in self.data['held']
                if r['fill']=='image_mean'}
        self.assertEqual(mean,{'ResNet-50':20.24,'ConvNeXt-Tiny':22.36})

    def test_published_page(self):
        page = render()
        self.assertEqual(page,(ROOT/'explore.html').read_text(encoding='utf-8'))
        self.assertNotIn('@@STUDY@@',page)
        self.assertNotIn('foreground_id',page)


if __name__ == '__main__':
    unittest.main()
