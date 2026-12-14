"""c8_combine.py : the three CT tests, block by block (all the blocks of private/deviation_blocks_100.json) -> private/blocks_three_tests.json
 T1 the 12 seeds agree in the block (median spread < 1 voxel) and the face followed again from one ring pixel is the same on >= 80 % ;
 T2 ordered return: a face exists at mesh level in >= 30 % of the block, followed outwards it arrives in the ring on the neighbouring lamella of the side opposite to the shift
    (more than 5 voxels above the mesh if the followed face is below it, and conversely), and that neighbour followed from the ring arrives in the block at mesh level (within 3 voxels) ;
 T3 layer transport: carried across the border, the CT layering arrives within 3 voxels of the followed face for >= 50 % of the lines and at mesh level for <= 25 %.
 ('T3 mesh right': >= 50 % at mesh level and <= 25 % at the followed face.)"""
import json
B_='/dev/shm/pommeret_fable0358_x5b/private/'
B=json.load(open(B_+'deviation_blocks_100.json')); O={r['block']:r for r in json.load(open(B_+'ordered_blocks_100_all.json'))}; Dp={r['block']:r for r in json.load(open(B_+'dip_blocks_100_all.json'))}
rows=[]
for i,b in enumerate(B):
    o=O.get(i,{}); d=Dp.get(i,{}); h=b['h_q10_50_90'][1]; sp=b['spread_q50_90'][0]
    F=o.get('F') or {}; R=o.get('R'); nb=o.get('U') if h>0 else o.get('D')
    t1 = sp<1.0 and (F.get('same_as_consensus') or 0)>=0.8
    rev = (R is not None and (R.get('ring_reached') or 0)>0.05 and R.get('ring_arrival') is not None and ((R['ring_arrival']<-5) if h>0 else (R['ring_arrival']>5)))
    nbr = (nb is not None and (nb.get('block_reached') or 0)>=0.2 and nb.get('block_arrival_rel_mesh') is not None and abs(nb['block_arrival_rel_mesh'])<3)
    t2 = bool(rev and nbr and (o.get('mesh_level_face_in_block') or 0)>=0.3)
    ff=d.get('frac_within3_of_followed_face'); fm=d.get('frac_within3_of_mesh')
    t3 = (ff is not None and fm is not None and ff>=0.5 and fm<=0.25); t3x5 = (ff is not None and fm is not None and fm>=0.5 and ff<=0.25)
    rows.append(dict(block=i, bbox_y0_y1_x0_x1=[b['y0'],b['y1'],b['x0'],b['x1']], mm2=b['mm2'], h_median=h, in_zone=b['in_zone'], touches_signs=b['touches_signs'], in_plate_graft=b['in_plate_graft'], in_row4_graft=b['in_row4_graft'], seeds_spread_median=sp,
                     T1_seeds_agree=bool(t1), T2_ordered_return=t2, T2_mesh_level_face_in_block=o.get('mesh_level_face_in_block'), T2_reverse_arrival_in_ring=(R or {}).get('ring_arrival'), T2_neighbour_arrival_in_block_rel_mesh=(nb or {}).get('block_arrival_rel_mesh'),
                     T3_layers_within3_of_followed_face=ff, T3_layers_within3_of_mesh=fm, T3_arrival_depth_median=(d.get('arrival_depth_q25_50_75') or [None,None,None])[1], T3_control_within2p5=d.get('control_within2p5'), T3_displaced=bool(t3), T3_mesh_right=bool(t3x5), all_three=bool(t1 and t2 and t3)))
json.dump(rows, open(B_+'blocks_three_tests.json','w'), indent=1)
print('blocks', len(rows), '; all three tests agree on:', [(r['block'], r['bbox_y0_y1_x0_x1'], r['mm2'], r['h_median'], r['in_zone']) for r in rows if r['all_three']])
print('T3 says the mesh is right on:', [(r['block'], r['mm2'], 'zone' if r['in_zone']>0.3 else 'out') for r in rows if r['T3_mesh_right']])
for r in rows:
    if r['mm2']>=0.4: print(r['block'], r['bbox_y0_y1_x0_x1'], r['mm2'], 'h=%+.1f'%r['h_median'], 'zone' if r['in_zone']>0.3 else 'out ', 'T1' if r['T1_seeds_agree'] else '--', 'T2' if r['T2_ordered_return'] else '--', '(rev %s, nb %s)'%(r['T2_reverse_arrival_in_ring'], r['T2_neighbour_arrival_in_block_rel_mesh']), 'T3' if r['T3_displaced'] else ('X5' if r['T3_mesh_right'] else '--'), '%s/%s arr %s'%(r['T3_layers_within3_of_followed_face'], r['T3_layers_within3_of_mesh'], r['T3_arrival_depth_median']))
