"""HTML constraints smoke checks; these do not replace browser interaction tests."""
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
import unittest


class Inputs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inputs=[]

    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='input' and attrs.get('type')=='number':
            self.inputs.append(attrs)


class WebTests(unittest.TestCase):
    def test_numeric_defaults_satisfy_html_min_max_step_constraints(self):
        parser=Inputs()
        parser.feed((Path(__file__).resolve().parents[1]/'web'/'index.html').read_text())
        self.assertGreater(len(parser.inputs),10)
        for a in parser.inputs:
            with self.subTest(id=a['id']):
                v=Decimal(a['value'])
                if 'min' in a: self.assertGreaterEqual(v,Decimal(a['min']))
                if 'max' in a: self.assertLessEqual(v,Decimal(a['max']))
                if a.get('step','1')!='any':
                    base=Decimal(a.get('min',a.get('value','0')))
                    self.assertEqual((v-base)%Decimal(a.get('step','1')),0,
                                     'Default would be rejected by browser checkValidity()')


if __name__=='__main__': unittest.main()
