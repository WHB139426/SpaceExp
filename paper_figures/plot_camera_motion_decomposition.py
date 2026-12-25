"""Two ICCV single-column layouts from existing SpaceExp SFT poses and Blender observations.

Run from the project root with the spatial_agent Python environment.
--sheet scans the manifest and writes only the contact sheet.
--figure-only skips the visual search and uses the reviewed transition.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch
from matplotlib.path import Path as MPath

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from generate_benchmark.generate_train_trajectories_real_multi_step import DATA_ROOT, plan_actions
from scene.client import reference_camera_state

MAN=ROOT/'outputs/benchmark_sft_train_traj_multi_step.json'
OUT=ROOT/'outputs/paper/section4'
BLUE,ORANGE,PURPLE,GRAY,INK='#2878B5','#E58A19','#7952B3','#9CA8B4','#172B3A'
mpl.rcParams.update({'font.family':'Liberation Sans','mathtext.fontset':'cm',
                    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'spaceexp_motion'})
def read(p):
    return json.loads(Path(p).read_text())
def unit(v):
    return np.asarray(v)/np.linalg.norm(v)
def wp(row):
    return row['route_actions'][:-1]
def images(row,i):
    return [DATA_ROOT/a['render_img_path'] for a in wp(row)[i:i+2]]
def pitches(row,i):
    return np.degrees(np.arcsin(np.clip([np.dot(u['pose']['forward'],unit(row['scene_up']))
                                         for u in wp(row)[i:i+2]],-1,1)))
def params(row,i):
    return [a['magnitude']*(-1 if a['key'] in ('turn_down','turn_right') else 1)
            for a in wp(row)[i+1]['arguments']['actions']]
def quality(path):
    with Image.open(path) as im:
        rgb=np.asarray(im.convert('RGB').resize((96,96)),float)
    v=rgb.mean(axis=2)
    dark=np.mean(v<46)
    tiles=v.reshape(6,16,6,16).std((1,3))
    return (np.minimum(tiles/30,1).mean()+.5*np.mean(tiles>12)
            +.65*min(1,rgb.std(2).mean()/18)-2*dark)

def shortlist(rows):
    pool=[]
    for row in rows:
        steps=wp(row)
        for i,next_step in enumerate(steps[1:]):
            acts=next_step['arguments'].get('actions',[])
            if len(acts)!=4 or not all(s.get('render_img_path') for s in steps[i:i+2]):continue
            if {a['key'] for a in acts[::2]}!={'turn_left','turn_right'}:continue
            if acts[1]['key']!='move_forward' or acts[-1]['key'] not in ('turn_up','turn_down'):continue
            y,d,z,p=map(abs,params(row,i))
            if not (30<=y<=90 and 30<=z<=90 and .7<=d<=1.8 and 10<=p<=30 and abs(y-z)>=28):continue
            ph=pitches(row,i)
            if max(abs(ph))>42:continue
            merit=abs(y-z)/55+p/40-max(abs(ph))/75+.15*(0<i<len(steps)-2)
            pool.append((merit,row,i))
    print(len(pool),'eligible transitions',flush=True)
    ranked=[]
    for merit,row,i in pool:
        qa,qb=map(quality,images(row,i))
        ranked.append((merit+1.8*min(qa,qb)+.5*max(qa,qb),row,i))
    seen=set()
    result=[]
    for score,row,i in sorted(ranked,key=lambda x:-x[0]):
        if row['scene'] in seen:continue
        seen.add(row['scene'])
        result.append((row,i))
        if len(result)==24:break
    return result

def sheet(pairs):
    fig=plt.figure(figsize=(16,15),facecolor='white')
    for j,(row,i) in enumerate(pairs):
        x=(j%4)/4+.007
        y=1-(1+j//4)/6+.005
        y1,d,y2,dp=params(row,i)
        fig.text(x,y+.146,f"{j+1:02}   {row['pair_id']}    {i} → {i+1}",color=INK,weight='bold',size=11)
        desc=f"{'L' if y1>0 else 'R'} {abs(y1):.1f}°    {d:.2f} m    {'L' if y2>0 else 'R'} {abs(y2):.1f}°    {'Up' if dp>0 else 'Down'} {abs(dp):.1f}°"
        fig.text(x,y+.13,desc,color=PURPLE,size=10)
        for a,path in enumerate(images(row,i)):
            ax=fig.add_axes([x+a*.118,y,.115,.124])
            ax.imshow(Image.open(path))
            ax.axis('off')
    fig.savefig(OUT/'camera_motion_candidates.png',dpi=140)
    plt.close(fig)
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

def geometry(row,i):
    root=DATA_ROOT/row['scene']
    cams={f['image_path']:f for f in read(root/'cameras.json')}
    frames={s['reference_index']:dict(reference_camera_state(cams[s['frame_path']],root/s['frame_path']),
                                       reference_index=s['reference_index']) for s in wp(row)}
    k=list(frames)
    check=verify(row,i,frames,k)
    up=unit(row['scene_up'])
    def horizontal(v):
        return np.asarray(v)-np.dot(v,up)*up
    source,dest=[frames[j] for j in k[i:i+2]]
    dx=horizontal(np.subtract(dest['position'],source['position']))
    heading=[unit(horizontal(r['forward'])) for r in [source,dest]]
    return dict(pair_id=row['pair_id'],scene=row['scene'],manifest=str(MAN),cameras=str(root/'cameras.json'),
                reference_indices=k[i:i+2],waypoint_slots_zero_based=[i,i+1],
                sampled_reference_indices=k,source_cameras=[source,dest],scene_up=up.tolist(),
                horizontal_displacement_m=dx.tolist(),horizontal_headings=[h.tolist() for h in heading],
                movement_direction=unit(dx).tolist(),observations=list(map(str,images(row,i))),
                route_records=wp(row)[i:i+2],actions=wp(row)[i+1]['arguments']['actions'],
                validation=check)
# Selected after visual review. Both layouts deliberately use the identical batch.
PAIR='42897587_0001'
SLOT=3
W,H=234,270
NAMES={'turn_right':'Turn right','turn_left':'Turn left','move_forward':'Forward',
       'turn_up':'Look up','turn_down':'Look down'}

def polar(theta,r=1):
    # Unit display axes in pt, with positive angles CCW and page y downwards.
    a=np.deg2rad(theta)
    return r*np.array([np.cos(a),-np.sin(a)])

def layout_geometry(data):
    dy1,d,dy2,dp=data['validation']['signed_yaw1_distance_yaw2_pitch']
    up=np.array(data['scene_up'])
    travel=np.array(data['movement_direction'])
    left=np.cross(up,travel)
    # Column basis is (travel, left); rotate all vectors by the same angle.
    alpha=27.
    basis=np.stack([polar(alpha),polar(alpha+90)],axis=1)@np.stack([travel,left])
    assert np.allclose(basis@basis.T,np.eye(2))
    h0,h1=np.array(data['horizontal_headings'])@basis.T
    a0,a1=np.rad2deg(np.arctan2(-np.array([h0[1],h1[1]]),[h0[0],h1[0]]))
    start=np.array([30.,151.])
    scale=150/d
    end=start+scale*basis@np.array(data['horizontal_displacement_m'])
    ph0,ph1=data['validation']['pitches_deg']
    actual=[alpha-a0,np.linalg.norm(end-start)/scale,a1-alpha,ph1-ph0]
    assert np.allclose(actual,[dy1,d,dy2,dp],atol=1e-7,rtol=0)
    assert np.allclose(unit(end-start),polar(alpha))
    # Symmetric schematic plan-view cones use the horizontal opening of the replay camera.
    fovs=[]
    for v in data['validation']['blender_records']:
        K=v['intrinsics']
        fovs.append(float(np.degrees(2*np.arctan(K['width']/(2*K['fx'])))))
    return dict(camera_centers_pt=[start.tolist(),end.tolist()],points_per_m=scale,
                projection=basis.tolist(),angles_deg=[a0,alpha,a1],pitch_deg=[ph0,ph1],
                horizontal_fov_deg=fovs,display_check_signed=actual)

class Figure:
    def __init__(self):
        self.fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
        self.ax=self.fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0),aspect='equal')
        self.ax.axis('off')

    def text(self,x,y,s,size=7.6,color=INK,weight='normal',ha='center'):
        return self.ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,weight=weight,zorder=15)

    def title(self,y,t):
        self.text(2,y,t,9,weight='bold',ha='left')

    def line(self,points,c=GRAY,width=.7,ls='-',layer=4):
        self.ax.plot(*np.array(points).T,color=c,lw=width,ls=ls,
                     zorder=layer,solid_capstyle='round',dash_capstyle='round')

    def fill(self,pts,c,alpha=1,layer=1):
        self.ax.add_patch(Polygon(pts,closed=True,fc=c,alpha=alpha,ec='none',zorder=layer))

    def dot(self,p,r,c,edge='white',lw=.65,layer=10):
        self.ax.add_patch(Circle(p,r,fc=c,ec=edge,lw=lw,zorder=layer))

    def badge(self,x,y,n):
        self.dot((x,y),4.3,PURPLE,edge='none')
        self.text(x,y+.08,str(n),6.9,'white','bold')

    def arrow(self,p,q,c=PURPLE,lw=1.1,head=4.2,wide=3.7):
        p,q=np.array(p),np.array(q)
        v=unit(q-p)
        base=q-head*v
        wing=wide*.5*np.array([-v[1],v[0]])
        self.line([p,base+.15*v],c,lw,layer=7)
        self.fill([q,base+wing,base-wing],c,layer=8)

    def arc(self,p,a,b,r,head=4.6,wide=4):
        # Tip ends exactly on the target ray; remove the shaft below the head.
        cut=np.sign(b-a)*np.degrees(head/r)
        assert abs(cut)<abs(b-a)
        path=lambda end:[p+polar(t,r) for t in np.linspace(a,end,100)]
        self.fill([p,*path(b)],PURPLE,.10,2)
        self.line(path(b-.92*cut),PURPLE,1.2,layer=8)
        tip=p+polar(b,r)
        base=p+polar(b-cut,r)
        wing=polar(b-cut/2,wide/2)
        self.fill([tip,base+wing,base-wing],PURPLE,layer=9)

    def camera(self,p,angle,fov,c,length,extension):
        tips=[p+polar(angle+sign*fov/2,length) for sign in (-1,1)]
        self.fill([p,*tips],c,.15)
        self.line([p,*tips,p],c,.85)
        self.line([p,p+polar(angle,extension)],c,.95,(0,(2.6,2.1)))
        self.arrow(p,p+polar(angle,length*.51),c,1,3.8,3.4)
        self.dot(p,3.05,c)

    def main(self,geo):
        self.title(6.5,'(a) Camera Motion Decomposition')
        self.text(3,23,'Top view',7.4,'#536675','bold','left')
        A,B=np.array(geo['camera_centers_pt'])
        a,travel,b=geo['angles_deg']
        f0,f1=geo['horizontal_fov_deg']
        self.camera(A,a,f0,BLUE,56,98)
        self.camera(B,b,f1,ORANGE,56,68)
        self.line([B,B+polar(travel,72)],GRAY,.88,(0,(2.5,2.2)))
        self.arrow(A,B-polar(travel,3.1),lw=1.55,head=6,wide=5.2)
        self.arc(A,a,travel,41)
        self.arc(B,travel,b,35)
        self.text(30,163,r'$P_{k_t}$',10.5,BLUE)
        self.text(180,92,r'$P_{k_{t+1}}$',10.5,'#B76208')
        self.text(50,48,r'$\mathbf{h}_t$',10.5,BLUE)
        self.text(121,22,r'$\mathbf{h}_{t+1}$',10.5,'#B76208')
        self.badge(72,104,1)
        self.text(88,104,r'$\Delta\psi_1$',9.7,PURPLE)
        mid=(A+B)/2+polar(travel-90,12)
        self.badge(mid[0]-6,mid[1],2)
        self.text(mid[0]+6,mid[1],r'$d$',10.5,PURPLE)
        self.badge(177,37,3)
        self.text(193,37,r'$\Delta\psi_2$',9.7,PURPLE)
        self.side(geo)

    def side(self,geo):
        # Both optical axes share the post-yaw heading and exactly one optical center.
        ph0,ph1=geo['pitch_deg']
        self.ax.add_patch(FancyBboxPatch((126,105),105,61,boxstyle='round,pad=0,rounding_size=4',
                         fc='#f8fafc',ec='#dae2ea',lw=.5,zorder=0))
        self.text(132,113,'Side view',7.4,'#536675','bold','left')
        p=np.array([137.,124.])
        self.line([p-[5,0],p+[87,0]],GRAY,.65,(0,(2.1,1.9)))
        self.arrow(p,p+polar(ph0,84),BLUE,1,4.2,3.6)
        self.arrow(p,p+polar(ph1,84),ORANGE,1.15,4.2,3.6)
        self.arc(p,ph0,ph1,53,3.3,3)
        self.dot(p,2.35,INK)
        self.badge(164,152,4)
        self.text(179,152,r'$\Delta\phi$',9.5,PURPLE)

    def photo(self,x,y,size,path):
        rgb=np.asarray(Image.open(path).convert('RGB'))
        assert rgb.shape[0]==rgb.shape[1]
        art=self.ax.imshow(rgb,extent=(x,x+size,y+size,y),zorder=1)
        art.set_clip_path(FancyBboxPatch((x,y),size,size,boxstyle='round,pad=0,rounding_size=2.7',
                                        transform=self.ax.transData))

    def icon(self,key,x,y):
        p=np.array([x,y])
        if key=='move_forward':
            self.arrow(p+[0,4.2],p-[0,4.2],lw=.95,head=3,wide=3)
            self.line([p+[-2.8,4.2],p+[2.8,4.2]],PURPLE,.88)
            return
        sign=-1 if key in ('turn_left','turn_up') else 1
        yaw=key in ('turn_left','turn_right')
        def tr(u,v):
            return p+np.array([sign*u,v] if yaw else [-v,sign*u])
        controls=[tr(-3,4),tr(-3,0),tr(-3,-2.5),tr(-.5,-2.5)]
        path=MPath(controls,[MPath.MOVETO,MPath.LINETO,MPath.CURVE3,MPath.CURVE3])
        self.ax.add_patch(mpl.patches.PathPatch(path,fc='none',ec=PURPLE,lw=.95,capstyle='round'))
        self.arrow(controls[-1],tr(5,-2.5),lw=.95,head=2.9,wide=3.3)

    def sequence(self,data,version):
        actions=data['actions']
        def value(act):
            m=act['magnitude']
            return f'{m:.2f} m' if act['key']=='move_forward' else f'{m:.1f}°'
        self.title(177,'(b) Executable Action Sequence')
        if version==1:
            for j,path in enumerate(data['observations']):
                x=2+163*j
                self.photo(x,186,67,path)
                self.text(x+33.5,261,[r'$o_t$',r'$o_{t+1}$'][j],10,[BLUE,'#B76208'][j])
            self.text(117,190,r'$a_t^{*}$',10.5,PURPLE)
            self.line([[77,190],[106,190]],PURPLE,.78)
            self.arrow([128,190],[157,190],lw=.78,head=3,wide=2.8)
            for j,act in enumerate(actions):
                y=204+j*14.1
                self.badge(79,y,j+1)
                self.icon(act['key'],91,y)
                self.text(100,y,NAMES[act['key']],7.25,ha='left')
                self.text(159,y,value(act),7.5,PURPLE,'bold','right')
        else:
            for j,path in enumerate(data['observations']):
                x=3+170*j
                self.photo(x,185,58,path)
                self.text([74,158][j],212,[r'$o_t$',r'$o_{t+1}$'][j],9.5,[BLUE,'#B76208'][j])
            self.arrow([85,212],[143,212],lw=1.3,head=4.6,wide=4.4)
            self.text(114,202,r'$a_t^*$',11,PURPLE)
            for j,act in enumerate(actions):
                x=30+58*j
                self.badge(x-19.75,251,j+1)
                self.text(x+5,251,NAMES[act['key']],7.3,weight='bold')
                self.text(x,263,value(act),8.3,PURPLE,'bold')
                if j<3:self.arrow([x+24,262],[x+33,262],lw=.78,head=3.2,wide=3)

    def save(self,version,geo):
        self.fig.canvas.draw()
        # Check after Matplotlib has finalized the axes dimensions.
        matrix=self.ax.transData.get_affine().get_matrix()[:2,:2]
        assert np.allclose(matrix.T@matrix,(self.fig.dpi/72)**2*np.eye(2))
        A,B=np.array(geo['camera_centers_pt'])
        assert np.allclose(unit(matrix@(B-A)),unit(matrix@polar(geo['angles_deg'][1])))
        name=OUT/f'fig_camera_motion_decomposition_v{version}'
        for suffix in ['pdf','svg','png']:
            self.fig.savefig(name.with_suffix('.'+suffix),dpi=600,facecolor='white')
        plt.close(self.fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--sheet',action='store_true')
    choice.add_argument('--figure-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    rows=read(MAN)['trajectories']
    row=next(r for r in rows if r['pair_id']==PAIR)
    if not args.figure_only:
        pairs=shortlist(rows)
        sheet(pairs)
        if args.sheet:return
        assert any(r['pair_id']==PAIR and i==SLOT for r,i in pairs)
    del rows
    data=geometry(row,SLOT)
    assert data['reference_indices']==[12,16]
    geo=layout_geometry(data)
    data.update(geometry=geo,angle_convention='Degrees, positive yaw turns left, positive pitch looks up. Display y points downward.',
                figure_size_pt=[W,H],contact_sheet='camera_motion_candidates.png',
                selection='Two recognizable views of the same sofa, distinct headings, opposite yaw signs, and an interior waypoint pair.')
    for version in (1,2):
        f=Figure()
        f.main(geo)
        f.sequence(data,version)
        f.save(version,geo)
    np.testing.assert_allclose(geo['display_check_signed'],params(row,SLOT),rtol=0,atol=1e-6)
    (OUT/'camera_motion_metadata.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print(PAIR,params(row,SLOT),data['validation']['errors'],flush=True)

if __name__=='__main__':
    main()
