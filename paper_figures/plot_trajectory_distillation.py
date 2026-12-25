"""Rebuild the single-column SpaceExp method figure from stored training data.
Run with --sheet to review candidates, or without arguments to reproduce all files.
Only the figures and their metadata are written. No Blender or model is launched.
"""
from pathlib import Path
import sys, json, argparse
import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch
import matplotlib.patheffects as pe
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from generate_benchmark.generate_train_trajectories_real_multi_step import DATA_ROOT,plan_actions
from scene.client import reference_camera_state
OUT=ROOT/'outputs/paper/section4'
MAN=ROOT/'outputs/benchmark_sft_train_traj_multi_step.json'
BENCH=ROOT/'outputs/benchmark_train.json'
NAVY,BLUE,GREEN,GOLD,PURPLE,GRAY='#172B3A','#1769B0','#00866A','#E58A19','#7540AD','#A8B2BC'
mpl.rcParams.update({'font.family':'Liberation Sans','mathtext.fontset':'dejavuserif',
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'spaceexp4','axes.unicode_minus':False})
def read(p):
    return json.loads(Path(p).read_text())
def unit(v):
    return np.asarray(v)/np.linalg.norm(v)
def wp(row):
    return row['route_actions'][:-1]
def framefile(row):
    return ROOT/'outputs/benchmark_train_previews'/Path(row['scene']).name/'.map/frame.json'
def images(row,i):
    return [DATA_ROOT/a['render_img_path'] for a in wp(row)[i:i+2]]
def rank(rows):
    pool=[]
    for row in rows:
        w=wp(row)
        if not 5<=len(w)<=8 or row['reference_frame_count']<18:continue
        for i in range(1,len(w)-2):
            batch=w[i+1]['arguments'].get('actions',[])
            if len(batch)!=4 or any(not a.get('render_img_path') for a in w[i:i+2]):continue
            keys=[v['key'] for v in batch]
            if set(keys[::2])!={'turn_right','turn_left'} or keys[1]!='move_forward' or keys[3] not in ['turn_up','turn_down']:continue
            y,d,z,p=[v['magnitude'] for v in batch]
            if not (25<=y<=100 and 25<=z<=100 and .6<=d<=1.8 and 8<=p<=30):continue
            up=unit(row['scene_up'])
            P=np.array([q['pose']['position'] for q in w])
            P-=P[0].copy()
            P-=np.outer(P@up,up)
            sep=np.linalg.norm(P[:,None]-P,axis=2)
            closest=np.min(sep+100*np.eye(len(P)))
            if closest<.24:continue
            bend=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()/np.linalg.norm(P[-1])
            # Encourage turns, separated projected vertices and legible angle arcs.
            score=(min(1.8,bend)+min(1,closest*1.6)+min(1,p/22)
                   -abs(y-65)/90-abs(z-66)/90+.25*(keys[0]=='turn_right'))
            pool.append((score,row,i))
    print('Geometric candidates',len(pool),flush=True)
    checked=[]
    for score,row,i in sorted(pool,key=lambda a:-a[0]):
        if not framefile(row).exists():continue
        quality=[]
        for file in images(row,i):
            with Image.open(file) as im:
                v=np.array(im.convert('RGB').resize((100,100)),float)
            mono=v.mean(2)
            quality.append(min(1,mono.std()/54)+min(1,np.std(np.diff(mono,axis=1))/28)
                       +min(.6,v.std(2).mean()/25)-3*np.mean(mono<36))
        checked.append((score+min(quality),row,i))
    seen=set()
    for score,row,i in sorted(checked,key=lambda a:-a[0]):
        if row['scene'] not in seen:
            yield row,i
            seen.add(row['scene'])
        

def source(row,task):
    root=DATA_ROOT/row['scene']
    cameras={c['image_path']:c for c in read(root/'cameras.json')}
    frames=[dict(reference_camera_state(cameras[f],root/f),reference_index=k)
            for k,f in enumerate(task['reference_route'])]
    m=read(framefile(row))
    B=np.column_stack([m['right'],m['ahead']])
    assert np.allclose(np.cross(*B.T),unit(row['scene_up']),atol=1e-5)
    xy=(np.array([f['position'] for f in frames])-m['origin'])@B
    indices=[a['reference_index'] for a in wp(row)]
    assert all(frames[j]['image_path']==a['frame_path'] for j,a in zip(indices,wp(row)))
    return frames,m,B,xy,indices

def sheet(pairs,tasks):
    fig=plt.figure(figsize=(15,10.6))
    for j,(row,i) in enumerate(pairs):
        frames,m,B,xy,k=source(row,tasks[row['pair_id']])
        a=wp(row)[i+1]['arguments']['actions']
        txt='   '.join(v['key'].split('_')[-1]+f" {v['magnitude']:.2f}"+('m' if n==1 else '°') for n,v in enumerate(a))
        x=(j%3)/3+.005
        y=1-(1+j//3)/4+.006
        fig.text(x,y+.222,f"{j+1:02}   {row['pair_id']}     {len(k)} poses    {i} → {i+1}",fontsize=10,color=NAVY,weight='bold')
        fig.text(x,y+.197,txt,fontsize=9,color=PURPLE)
        ax=fig.add_axes([x,y,.112,.19])
        ax.imshow(Image.open(m['background']),extent=m['image_extent'])
        ax.plot(*xy.T,c='white',lw=1.7)
        ax.plot(*xy.T,c='black',lw=.65)
        ax.scatter(*xy[k].T,c=BLUE,s=15,ec='white',lw=.6)
        ax.scatter(*xy[k[i:i+2]].T,s=54,ec='#ffae16',fc='none',lw=1.6)
        ax.axis('off')
        for r,file in enumerate(images(row,i)):
            ax=fig.add_axes([x+.114+r*.106,y,.104,.19])
            ax.imshow(Image.open(file))
            ax.axis('off')
    fig.savefig(OUT/'trajectory_distillation_candidates.png',dpi=155)
    plt.close(fig)
def review():
    ranked=list(rank(read(MAN)["trajectories"]))
    # Freeze the visually reviewed subset by pair ID, independent of tie order.
    selected={r['pair_id']:(r,i) for r,i in ranked}
    pairs=[selected[name] for name in SHORTLIST]
    ids={r['pair_id'] for r,i in pairs}
    tasks={t['id']:t for t in read(BENCH) if t['id'] in ids}
    sheet(pairs,tasks)
    return pairs,tasks

def angle(x,y):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y)),np.dot(x,y))))
def verify(row,i,frames,k):
    """Independently execute rotations about world up and instantaneous right."""
    up=unit(row['scene_up'])
    def flat(x):return x-np.dot(x,up)*up
    def pitch(v):return float(np.degrees(np.arctan2(v@up,np.linalg.norm(flat(v)))))
    def yaw(v,w):return float(np.degrees(np.arctan2(up@np.cross(v,w),v@w)))
    def turn(v,axis,degrees):
        t=np.radians(degrees)
        return v*np.cos(t)+np.cross(axis,v)*np.sin(t)+axis*(axis@v)*(1-np.cos(t))
    steps=wp(row)
    replanned=plan_actions([frames[idx] for idx in k],row['scene_up'])
    start,end=steps[i:i+2]
    batch=end['arguments']['actions']
    for a,b in zip(batch,replanned[i+1]['arguments']['actions'],strict=True):
        assert a['key']==b['key'] and abs(a['magnitude']-b['magnitude'])<1e-6
    actual=[]
    result=read(images(row,i)[0].parent.parent/"result.json")
    assert result["status"]=="rendered" and result["pair_id"]==row["pair_id"]
    for path,step in zip(images(row,i),[start,end]):
        saved=read(path.with_suffix('.json'))
        assert Path(saved['image']).resolve()==path.resolve()
        assert np.linalg.norm(np.subtract(saved['position'],step['pose']['position']))<.001
        assert max(angle(saved[key],step['pose'][key]) for key in ('forward','up','heading'))<.1
        actual.append(saved)
    ref0,ref1=frames[k[i]],frames[k[i+1]]
    h0,h1=[unit(flat(np.array(f['forward']))) for f in (ref0,ref1)]
    v=flat(np.subtract(ref1['position'],ref0['position']))
    phi0,phi1=[pitch(np.array(f['forward'])) for f in (ref0,ref1)]
    signed=[yaw(h0,unit(v)),float(np.linalg.norm(v)),yaw(unit(v),h1),phi1-phi0]
    pos,head,front,camup=[np.array(start['pose'][key]) for key in ('position','heading','forward','up')]
    origin=pos.copy()
    intermediate=[]
    for action,value,saved in zip(batch,signed,actual[1]['actions'],strict=True):
        key=action['key']
        delta=(-1 if key in ('turn_right','turn_down') else 1)*action['magnitude']
        assert saved['key']==key and not saved['blocked']
        assert abs(saved['applied_magnitude']-abs(delta))<1e-6 and abs(delta-value)<1e-6
        if key=='move_forward':
            assert angle(head,unit(v))<1e-5
            pos=pos+delta*head
        else:
            axis=up if key in ('turn_left','turn_right') else unit(np.cross(head,up))
            front,camup=turn(front,axis,delta),turn(camup,axis,delta)
            if axis is up:head=turn(head,axis,delta)
        intermediate.append(dict(position=pos.tolist(),heading=head.tolist(),forward=front.tolist(),up=camup.tolist()))
    err=dict(horizontal_m=float(np.linalg.norm(flat(pos-ref1['position']))),
             height_change_m=float(abs((pos-origin)@up)),heading_deg=angle(head,h1),
             pitch_deg=abs(pitch(front)-phi1),optical_axis_deg=angle(front,ref1['forward']),
             planned_up_deg=angle(camup,end['pose']['up']))
    assert max(err.values())<1e-5,err
    assert np.max(np.linalg.norm(np.array(actual[1]['action_positions'])-
            [origin,*[v['position'] for v in intermediate]],axis=1))<.001
    return dict(signed_yaw1_distance_yaw2_pitch=signed,pitches_deg=[phi0,phi1],
                intermediate_states=intermediate,errors=err,blender_records=actual)

SHORTLIST=['9d8fcc4215_0003', '44796568_0003', 'eb4bc76767_0004', '4610b2104c_0003', '45260877_0004', '3caf4324fd_0001', 'd6a77f7c22_0001', '44358630_0003', '43896545_0006', '45261158_0004', 'scene0024_00_0005', '076c822ecc_0002']
SELECTED='45260877_0004'
W,H=234,300
def pol(deg,r):
    t=np.radians(deg)
    return r*np.array([np.cos(t),-np.sin(t)])
def paint(row,i,task):
    frames,m,B,xy,k=source(row,task)
    check=verify(row,i,frames,k)
    y1,d,y2,dp=check['signed_yaw1_distance_yaw2_pitch']
    phi0,phi1=check['pitches_deg']
    print('Verified',row['pair_id'],k[i:i+2],check['errors'])
    fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0),aspect='equal')
    ax.axis('off')
    def txt(x,y,s,size=7.6,c=NAVY,align='center',bold=False,halo=False):
        obj=ax.text(x,y,s,ha=align,va='center',fontsize=size,color=c,weight='bold' if bold else 'normal',zorder=18)
        if halo:obj.set_path_effects([pe.withStroke(linewidth=1.8,foreground='white')])
    def stroke(points,c,lw=1,ls='-',z=6,white=0):
        l,=ax.plot(*np.asarray(points).T,color=c,lw=lw,ls=ls,zorder=z,solid_capstyle='round')
        if white:l.set_path_effects([pe.withStroke(linewidth=lw+white,foreground='white')])
    def arrow(points,c=PURPLE,lw=1.25,length=4,width=3.4,z=8,white=0):
        a,b=np.array(points[-2:])
        v=unit(b-a)
        side=np.array([-v[1],v[0]])*width/2
        foot=b-v*length
        path=[p for p in points[:-1] if np.dot(p-foot,v)<0]
        if path:stroke([*path,foot+.4*v],c,lw,z=z,white=white)
        ax.add_patch(Polygon([foot+side,b,foot-side],fc=c,ec='none',zorder=z+1))
    def arc(p,a,b,r):
        points=[p+pol(t,r) for t in np.linspace(a,b,85)]
        arrow(points,lw=1.1,length=3.3,width=3.25,z=10)
    def badge(x,y,n):
        ax.add_patch(Circle((x,y),4.25,fc=PURPLE,ec='white',lw=.45,zorder=16))
        txt(x,y+.15,str(n),6.9,'white',bold=True)
    def point(p,c,r,star=False):
        ax.scatter(*p,s=(2*r)**2,marker='*' if star else 'o',fc=c,ec='white',lw=.75,zorder=13)
    def title(y,s):txt(2,y,s,9.35,align='left',bold=True)
    title(6,'(a) Waypoint Sampling')
    stroke([(108,6),(119,6)],'#87949e',1)
    point((113.5,6),GRAY,1.55)
    txt(122,6,'Recorded path',7.2,align='left')
    point((181,6),BLUE,2.65)
    txt(186,6,'Waypoints',7.2,align='left')
    # Uniform crop of the registered top-down point-cloud rendering.
    img=np.asarray(Image.open(m['background']).convert('RGB'))/255.
    rgb=.47*img+.21*img.mean(axis=2,keepdims=True)+.32
    rgb[np.max(np.abs(img-img[0,0]),axis=2)<.009]=1
    center=np.array([1.12,2.23])
    def project(v):return (np.array(v)-center)*[23.5,-23.5]+[117,51]
    x0,x1,v0,v1=m['image_extent']
    l,bot=project((x0,v0));r,top=project((x1,v1))
    im=ax.imshow(rgb,extent=(l,r,bot,top),zorder=0)
    im.set_clip_path(FancyBboxPatch((2,13),230,76,boxstyle='round,pad=0,rounding_size=3',transform=ax.transData))
    pts=project(xy); wpts=pts[k]
    stroke(pts,'#828e9a',1.2,z=2,white=1.2)
    ax.scatter(*pts.T,s=4,fc='#c4cdd4',ec='#72818e',lw=.22,zorder=3)
    for j,(p,step) in enumerate(zip(wpts,wp(row))):
        heading=unit(np.array(step['pose']['heading'])@B)*[1,-1]
        c=GREEN if j==0 else GOLD if j==len(wpts)-1 else BLUE
        length=6.35 if j==5 else 7.35 if j==7 else 11.5
        arrow([p,p+heading*length],c,1.05,3.2,3.15,white=1.1)
        point(p,c,5.8 if j==len(k)-1 else 2.85,j==len(k)-1)
    symbols=[r'$P_{k_t}$',r'$P_{k_{t+1}}$']
    for j,p in enumerate(wpts[i:i+2]):
        ax.add_patch(Circle(p,5.1,fc='none',ec='white',lw=2,zorder=14))
        ax.add_patch(Circle(p,5.1,fc='none',ec=PURPLE,lw=.95,zorder=15))
        stroke([p+[-3+6*j,4],[12+118*j,91]],PURPLE,.65,(0,(2,2)),z=5,white=1)
        txt(p[0]-2+4*j,p[1]+12,symbols[j],8.5,BLUE,halo=True)
    title(100,'(b) Pose-to-Action Conversion')
    # The entire local top view uses a single rigid rotation about scene up.
    # Screen coordinates increase downward, hence the minus sign in pol().
    direction=unit(xy[k[i+1]]-xy[k[i]])
    rot=np.array([[direction[0],-direction[1]],[direction[1],direction[0]]])
    headings=[unit(np.asarray(st['pose']['heading'])@B@rot) for st in wp(row)[i:i+2]]
    angles=[np.degrees(np.arctan2(h[1],h[0])) for h in headings]
    assert np.allclose(angles,[-y1,y2],atol=1e-5)
    A=np.array([12.,158.]); C=np.array([95.,158.])
    for j,(p,deg) in enumerate(zip([A,C],angles)):
        cone=[p]+[p+pol(t,45) for t in np.linspace(deg-12,deg+12,41)]
        ax.add_patch(Polygon(cone,fc='#deedf9',ec='none'))
        arrow([p,p+pol(deg,49)],BLUE,1.25,4.4,3.8)
        point(p,BLUE,3.15)
        txt(p[0],169,symbols[j],8.5,BLUE)
    stroke([C,C+[48,0]],'#8696a6',.85,(0,(2,2)))
    arrow([A+[4,0],C-[4,0]],lw=1.55,length=5,width=4.8)
    arc(A,angles[0],0,19)
    arc(C,0,angles[1],19)
    for j,p in enumerate([A,C]):
        badge(p[0]+31,142,1+2*j)
        txt(p[0]+44,142,r'$\Delta\psi_'+str(j+1)+'$',8,PURPLE)
    badge(49,168,2);txt(58,168,'$d$',8.5,PURPLE)
    stroke([(151,111),(151,171)],'#d4dfe6',.6)
    txt(76,113,'Top view',7.4,NAVY,bold=True)
    txt(193,113,'Side view',7.4,NAVY,bold=True)
    Q=np.array([163.,140.])
    stroke([Q-[6,0],Q+[66,0]],'#8293a3',.75,(0,(2,2)))
    for phi,c in [(phi0,'#6f869c'),(phi1,BLUE)]:
        arrow([Q,Q+pol(phi,61)],c,1.2,4,3.6)
    arc(Q,phi0,phi1,37)
    point(Q,BLUE,3.05)
    badge(209,149,4);txt(222,149,r'$\Delta\phi$',8.1,PURPLE,halo=True)
    txt(193,170,'Fixed height',7.1,'#4b6679')
    # The four labels below use stored magnitudes, rounded only for display.
    actions=wp(row)[i+1]['arguments']['actions']
    names={'turn_right':'Turn right','move_forward':'Forward','turn_left':'Turn left','turn_down':'Look down','turn_up':'Look up'}
    ax.add_patch(FancyBboxPatch((2,179),230,35,boxstyle='round,pad=0,rounding_size=4',fc='#f5f1fa',ec='none'))
    for j,v in enumerate(actions):
        x=30+57.5*j
        badge(x-20.5,189,j+1)
        txt(x+5,189,names[v['key']],7.4,NAVY,bold=True)
        txt(x,204,f"{v['magnitude']:.2f} m" if j==1 else f"{v['magnitude']:.1f}°",8.6,PURPLE,bold=True)
        if j<3:arrow([np.array([x+24,202]),np.array([x+32,202])],PURPLE,.8,3,3)
    title(224,'(c) Action Replay')
    for j,f in enumerate(images(row,i)):
        data=np.asarray(Image.open(f).convert('RGB'))
        assert data.shape[0]==data.shape[1]
        x=[7,159][j]
        photo=ax.imshow(data,extent=(x,x+68,298,230))
        photo.set_clip_path(FancyBboxPatch((x,230),68,68,boxstyle='round,pad=0,rounding_size=3',transform=ax.transData))
    # Group the four primitives into the same batch as the replay arrow.
    stroke([(7,216),(7,218),(113,218),(117,221),(121,218),(227,218),(227,216)],'#a68aca',.72)
    txt(117,249,r'$a_t^*$',12,PURPLE)
    arrow([np.array([85,263]),np.array([149,263])],PURPLE,1.65,6,5.6)
    txt(88,275,r'$o_t$',10)
    txt(143,275,r'$o_{t+1}$',10)
    name=OUT/'fig_trajectory_distillation'
    for ext in ('png','pdf','svg'):
        fig.savefig(name.with_suffix('.'+ext),dpi=600)
    plt.close(fig)
    metadata=dict(scene_id=m['scene'],camera_indices_zero_based=True,contact_sheet_index_one_based=SHORTLIST.index(row['pair_id'])+1,scene=row['scene'],pair_id=row['pair_id'],manifest=str(MAN),
        source_task=str(BENCH),camera_file=str(DATA_ROOT/row['scene']/'cameras.json'),
        frame_file=str(framefile(row)),map=m,scene_up=row['scene_up'],reference_route=task['reference_route'],
        waypoint_indices=k,transition_zero_based=[i,i+1],reference_indices=k[i:i+2],
        reference_poses=[frames[j] for j in k],waypoint_records=wp(row),actions=actions,
        recorded_xy_m=xy.tolist(),map_center=center.tolist(),map_points_per_meter=23.5,
        local_rotation_row_vectors=rot.tolist(),local_heading_angles_deg=angles,
        rendered_observations=list(map(str,images(row,i))),validation=check,
        convention='OpenCV world to camera. Positive yaw left, positive pitch up. Planned positions keep initial camera height.')
    name.with_name(name.name+'_metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sheet',action='store_true',help='Scan the SFT split and create the contact sheet only')
    parser.add_argument('--figure-only',action='store_true',help='Use the reviewed pair without ranking the split again')
    opt=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if opt.figure_only and not opt.sheet:
        row=next(r for r in read(MAN)['trajectories'] if r['pair_id']==SELECTED)
        i=1
        task=next(t for t in read(BENCH) if t['id']==SELECTED)
    else:
        pairs,tasks=review()
        if opt.sheet:return
        row,i=next((r,j) for r,j in pairs if r['pair_id']==SELECTED)
        task=tasks[SELECTED]
    # The label layout was tuned for this particular, visually reviewed transition.
    assert [v['reference_index'] for v in wp(row)[i:i+2]]==[16,21]
    paint(row,i,task)
    print('Saved to',OUT)

if __name__=='__main__':
    main()
