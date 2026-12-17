import unittest
import numpy as np
import cv2
from pcb_plan1.traced_wire_labels import (label_views,literal_label,review_traced_wire_labels,
                                        trace_label_routes,group_literal_observations,committed_passive_terminals)


class TracedLabelTests(unittest.TestCase):
    def test_short_pixel_owned_endpoint_word_rotates_without_text_hint(self):
        rgb=np.full((100,100,3),255,np.uint8)
        rgb[50,49:71]=(0,150,0)
        for x in (30,36,42):rgb[40:48,x:x+3]=100
        path=[[x,50] for x in range(49,71)]
        for turn in range(4):
            def rotate(p):
                x,y=p
                for _ in range(turn):x,y=y,99-x
                return [x,y]
            image=np.ascontiguousarray(np.rot90(rgb,turn));before=image.copy()
            result=label_views(image,[rotate(p) for p in path],18)
            self.assertIsNotNone(result)
            self.assertEqual(len(result['views']),2)
            np.testing.assert_array_equal(image,before)
        # Two equally owned endpoint words must not pick one arbitrarily.
        for x in (74,80,86):rgb[40:48,x:x+3]=100
        self.assertIsNone(label_views(rgb,path,18))

    def test_only_current_committed_contact_geometry_yields_passive_routes(self):
        import copy
        item={'designator':'LED9','type':'led','bbox':[20,30,36,42],
              'visible_passive_pins':True,
              'pins':[{'number':'1','point':[28,55]},{'number':'2','point':[28,17]}],
              'measured_terminal_routes':{'kind':'committed_owned_contacts','reference':'LED9',
                 'bbox':[20,30,36,42],'pins':{
                    '1':{'point':[28,55],'body_point':[28,41],'contact_kind':'green_transition'},
                    '2':{'point':[28,17],'body_point':[28,30],'contact_kind':'visible_pin_contact'}}}}
        self.assertEqual([t['side'] for t in committed_passive_terminals(item)],['bottom','top'])
        for problem in ('missing','point','bbox','reference','contact','number'):
            bad=copy.deepcopy(item)
            if problem=='missing':bad.pop('measured_terminal_routes')
            if problem=='point':bad['pins'][0]['point'][1]+=1
            if problem=='bbox':bad['bbox'][0]+=1
            if problem=='reference':bad['measured_terminal_routes']['reference']='LED8'
            if problem=='contact':bad['measured_terminal_routes']['pins']['1']['contact_kind']='unreviewed'
            if problem=='number':bad['pins'][1]['number']='1'
            self.assertEqual(committed_passive_terminals(bad),[])

    def test_committed_passive_routes_use_the_same_literal_label_groups(self):
        import copy
        rgb=np.full((180,180,3),255,np.uint8);items=[]
        for index,x in enumerate((28,113),1):
            box=[x-8,30,x+8,42]
            cv2.rectangle(rgb,tuple(box[:2]),tuple(box[2:]),(170,0,0),1)
            cv2.line(rgb,(x,17),(x,55),(170,0,0),1)
            cv2.line(rgb,(x,55),(x,75),(0,150,0),1)
            for y in (79,85,91):rgb[y:y+3,x-11:x-3]=100
            name=f'LED{index}'
            items.append({'designator':name,'type':'led','bbox':box,'visible_passive_pins':True,
                'pins':[{'number':'1','point':[x,55]},{'number':'2','point':[x,17]}],
                'measured_terminal_routes':{'kind':'committed_owned_contacts','reference':name,
                    'bbox':list(box),'pins':{
                    '1':{'point':[x,55],'body_point':[x,41],'contact_kind':'green_transition'},
                    '2':{'point':[x,17],'body_point':[x,30],'contact_kind':'visible_pin_contact'}}}})
        before=copy.deepcopy(items)
        reader=lambda jobs:[{'text':'ADC_IO1','score':.99} for _ in jobs]
        report=review_traced_wire_labels(rgb,items,[],reader)
        self.assertEqual(report['groups'],{'ADC_IO1':['LED1.1','LED2.1']})
        self.assertEqual(items,before);self.assertFalse(report['network_mutated'])
        items[1]['pins'][0]['point'][1]+=1
        self.assertEqual(review_traced_wire_labels(rgb,items,[],reader)['groups'],{})

    def test_one_proven_t_branch_is_expanded_but_next_branch_is_not(self):
        from pcb_plan1.pixel_wire_trace import skeletonize
        raw=np.zeros((85,135),np.uint8);raw[50,10:125]=1;raw[10:51,90]=1;raw[15:51,40]=1
        cv2.circle(raw,(90,50),3,1,-1)
        routes=trace_label_routes(skeletonize(raw),raw,[90,9],'bottom')
        self.assertEqual(len(routes),3)
        extended=[r for r in routes if r.get('branch_proof')]
        self.assertEqual(len(extended),2)
        self.assertTrue(any(r['reason']=='unresolved_junction' for r in extended))
        for route in extended:
            self.assertEqual(route['branch_proof']['branch_depth'],1)
            for x,y in route['path']:self.assertTrue(raw[y,x])
            for a,b in zip(route['path'],route['path'][1:]):
                self.assertLessEqual(max(abs(a[i]-b[i]) for i in (0,1)),1)

    def test_no_branch_turn_at_unmarked_x_or_unresolved_filled_four_arm_node(self):
        from pcb_plan1.pixel_wire_trace import skeletonize
        raw=np.zeros((85,135),np.uint8);raw[50,10:125]=1;raw[10:80,90]=1
        for filled in (False,True):
            if filled:cv2.circle(raw,(90,50),3,1,-1)
            self.assertEqual(len(trace_label_routes(skeletonize(raw),raw,[90,9],'bottom')),1)

    def test_conflicting_labels_at_one_terminal_do_not_create_aliases(self):
        rows=[dict(member='P1.1',eligible_label='BUS+'),dict(member='P1.1',eligible_label='BUS-'),
              dict(member='P2.1',eligible_label='BUS+'),dict(member='P3.1',eligible_label='BUS-')]
        groups,conflicted=group_literal_observations(rows)
        self.assertEqual(groups,{});self.assertEqual(conflicted,['P1.1'])

    def test_measured_routes_can_propose_equal_labels_without_merging_plus_and_minus(self):
        rgb=np.full((150,220,3),255,np.uint8);items=[]
        for i,y in enumerate((50,100),1):
            box=[20,y-10,40,y+10];point=[65.,float(y)]
            cv2.rectangle(rgb,tuple(box[:2]),tuple(box[2:]),(170,0,0),1)
            cv2.line(rgb,(30,y),(65,y),(170,0,0),1)
            cv2.line(rgb,(65,y),(200,y),(0,140,0),1)
            cv2.putText(rgb,'BUS+', (90,y-3),cv2.FONT_HERSHEY_SIMPLEX,.4,(110,110,110),1)
            items.append(dict(designator=f'P{i}',type='pin',bbox=box,pins=[dict(number='1',point=point)],
                single_terminal_evidence=dict(reference=f'P{i}',bbox=box,point=point,
                    number_readings=[dict(text='1',score=.99)]*2)))
        def equal(jobs):return [dict(text='BUS+',score=.99)]*len(jobs)
        result=review_traced_wire_labels(rgb,items,[],equal)
        self.assertEqual(result['groups'],{'BUS+':['P1.1','P2.1']})
        self.assertFalse(result['network_mutated'])
        def different(jobs):return [dict(text=t,score=.99) for t in ('BUS+','BUS+','BUS-','BUS-')]
        self.assertEqual(review_traced_wire_labels(rgb,items,[],different)['groups'],{})
        self.assertEqual(review_traced_wire_labels(rgb,items,[],lambda jobs:[])['reason'],'review_failed')
        items[0].pop('single_terminal_evidence')
        self.assertEqual(review_traced_wire_labels(rgb,items,[],equal)['groups'],{})

    def test_traced_label_scope_is_explicit_before_image_read(self):
        from pcb_plan1.pipeline import run_case
        for settings in ({'traced_wire_labels':True},{'bare_label_links':True,'traced_wire_labels':'yes'}):
            with self.assertRaises(ValueError):run_case('not-read.png',{'topology_refinement':settings},'.',None,None)

    def test_literal_disagreements_and_invalid_confidence_are_not_repaired(self):
        self.assertEqual(literal_label([dict(text='SPI0.MISO',score=.95)]*2),'SPI0.MISO')
        self.assertIsNone(literal_label([dict(text='SPI0.MISO',score=.95),dict(text='SPIO.MISO',score=.95)]))
        self.assertIsNone(literal_label([dict(text='SPI0.MISO',score=float('nan'))]*2))

    def test_line_colour_removed_and_adjacent_row_excluded(self):
        rgb=np.full((60,100,3),255,np.uint8);rgb[30,10:90]=[0,160,0]
        rgb[20:25,30:40]=0;rgb[3:8,30:40]=0;before=rgb.copy()
        patch=label_views(rgb,[[x,30] for x in range(10,90)],18)
        self.assertGreater(patch['bbox'][1],8)
        self.assertEqual(patch['bbox'][3],31)
        np.testing.assert_array_equal(rgb,before)
        self.assertEqual(len(patch['views']),2)

    def test_baseline_underscore_retained_while_green_wire_removed(self):
        rgb=np.full((60,100,3),255,np.uint8);rgb[30,10:90]=[0,160,0]
        rgb[20:25,30:40]=0;rgb[29,45:50]=100
        patch=label_views(rgb,[[x,30] for x in range(10,90)],18)
        a,b,_,_=patch['bbox'];view=patch['views'][1]
        self.assertEqual(view[(29-b+4)*4,(46-a+4)*4].tolist(),[100,100,100])
        self.assertEqual(view[(30-b+4)*4,(46-a+4)*4].tolist(),[255,255,255])

    def test_short_endpoint_label_requires_high_confidence_aligned_image_hint(self):
        rgb=np.full((70,160,3),255,np.uint8);rgb[40,90:130]=[0,160,0]
        rgb[30:36,30:89]=100;path=[[x,40] for x in range(91,130)]
        hint=dict(text='USB_D+',score=.99,bbox=[29,28,91,41])
        self.assertIsNone(label_views(rgb,path,18))
        self.assertIsNotNone(label_views(rgb,path,18,label_hint=hint))
        self.assertIsNotNone(label_views(rgb,path,18,label_hint=dict(hint,bbox=[29,28,97,41])))
        for bad in (dict(hint,score=.8),dict(hint,bbox=[5,28,60,41]),
                    dict(hint,bbox=[29,5,91,18]),dict(hint,text='words with spaces')):
            self.assertIsNone(label_views(rgb,path,18,label_hint=bad))

    def test_blank_and_short_lines_have_no_label(self):
        rgb=np.full((60,100,3),255,np.uint8)
        self.assertIsNone(label_views(rgb,[[x,30] for x in range(10,90)],18))
        self.assertIsNone(label_views(rgb,[[x,30] for x in range(10,25)],18))
