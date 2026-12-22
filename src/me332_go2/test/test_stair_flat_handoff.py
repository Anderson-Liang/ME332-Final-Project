import unittest
from me332_go2.recovery import MeasuredCrawl
from me332_go2.stairs import Point, Quaternion, Terrain, inverse_leg

class LandingHandoff(unittest.TestCase):
    def test_four_supported_floor_contacts_accept_the_flat_gait_without_a_jump(self):
        q=Quaternion(-.025737,-.006159,-.006014,.999632)
        terrain=Terrain((4.81,5.53),(.1,0.))
        body=Point(5.83213,.88953,.33357)
        feet=(Point(6.00189,.68884,.020),Point(5.99389,.98133,.020),
              Point(5.71077,.73171,.02093),Point(5.70949,.98292,.01973))
        g=MeasuredCrawl(terrain,.8)
        g.mode='stand'
        g.phase='settling'
        g.anchors=list(feet)
        g.local_steps=5
        g.order_index=1
        g.recovery_start=0.
        g.body=body
        command=tuple(a for i,f in enumerate(feet) for a in inverse_leg(i,q.inverse().rotate(f-body)))
        g.last_angles=command
        for t in (.00,.04,.08,.12,.16):
            last=g.update(t,body,feet,True,(31.,52.,49.,27.),q)
        self.assertEqual(g.mode,'flat')
        self.assertEqual(last,command)
        self.assertEqual(g.order_index,1)
        self.assertEqual(g.update(.16,body,feet,True,(31.,52.,49.,27.),q),command)
        self.assertEqual(g.status,'shift:RL')
if __name__=='__main__':
    unittest.main()
