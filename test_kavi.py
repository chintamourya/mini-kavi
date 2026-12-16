import unittest
from kavi import parse,Kavi,Passage
class Tests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse('gita','CHAPTER I\nA line\nHERE ENDETH CHAPTER I')[0].text,'A line')
        self.assertEqual(parse('meditations','BOOK IV.\n3. Text here.\n4. More.')[0].id,'meditations:4:3')
        self.assertEqual(parse('dhammapada','Chapter XVII. Anger\n223. Some text.')[0].id,'dhammapada:17:223')
    def test_graph(self):
        p=[Passage('gita:2:1','Bhagavad Gita',2,'1','Do thy duty without attachment.'),Passage('meditations:4:3','Meditations',4,'3','Be content with what happens.'),Passage('dhammapada:1:5','Dhammapada',1,'5','Hatred ceases by love.')]
        k=Kavi(p,'tfidf'); self.assertTrue(k.g.has_edge('gita:2:1','c:detachment')); self.assertTrue(k.g.has_edge('c:detachment','q:anxiety')); self.assertTrue(k.g.has_edge('c:detachment','c:acceptance')); self.assertTrue(k.g.has_edge('r:focus on action','q:anxiety')); self.assertEqual(len(k.retrieve('career worry')),3); self.assertTrue(k.related([p[0]],p))
if __name__=='__main__': unittest.main()
