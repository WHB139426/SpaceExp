"""Five non-destructive Figure 3 exports. Run from SpaceExp with python -B.
--scout: rank real SFT transitions and output exploratory maps to the scratch folder.
--proof: review only. Default: regenerate the five deliverables, sheet and measurements.
"""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib import patheffects as pe
from matplotlib.transforms import Affine2D
from matplotlib.patches import FancyBboxPatch
from plot_waypoint_motion import (Combined, source, framefile, BENCH, GREEN, GOLD, geometry,
     polar, read, MAN, OUT, BLUE, ORANGE, PURPLE, GRAY, INK, W,H,unit,wp,plt,SYMBOLS)
from plot_camera_motion_decomposition import params, pitches, angle
DEST=OUT/'figure3_variants'
TMP=Path('/data4/tmp/haibo-spaceexp/fig3')
LIGHT='#659DD0'
AMBER=ORANGE
def degrees(v):
    return float(np.degrees(np.arctan2(v[1],v[0])))
def wrap(a):
    return (a+180)%360-180
def rotation(theta):
    c,s=np.cos(np.radians(theta)),np.sin(np.radians(theta))
    return np.array([[c,-s],[s,c]])
def project(x,theta):
    return np.asarray(x)@rotation(theta).T
def scout(rows,wide=False):
    pool=[]
    for row in rows:
        w=wp(row)
        for i in range(1,len(w)-2):
            act=w[i+1]['arguments'].get('actions',[])
            if len(act)!=4 or {a['key'] for a in act[::2]}!={'turn_left','turn_right'}:continue
            y,d,z,p=map(abs,params(row,i))
            if wide and (act[0]["key"]!="turn_right" or not (27<=y<=79 and 40<=z<=110 and 27<=abs(y-z)<=61 and .65<=d<=1.9 and 12<=p<=32)):continue
            if not wide and not (30<=y<=75 and 40<=z<=110 and 30<=abs(y-z)<=60 and .7<=d<=1.8 and 15<=p<=30):continue
            pool.append((row,i))
    print('SFT interior transitions:',len(pool),flush=True)
    tasks=tasks_for({row['pair_id'] for row,i in pool})
    candidates=[]
    for row,i in pool:
        if not framefile(row).exists():continue
        frames,m,B,xy,k=source(row,tasks[row['pair_id']])
        h=np.array([q['pose']['heading'] for q in wp(row)])@B
        a=degrees(xy[k[i+1]]-xy[k[i]])
        best=None
        for angle0 in np.unique([0,23-a,*np.arange(-180,180,5)]):
            theta=wrap(angle0)
            direction=wrap(a+theta)
            if not -10<=direction<=65:continue
            data=project(xy,theta)
            scale=min(196/(np.ptp(data[:,0])+.001),50/(np.ptp(data[:,1])+.001))
            if wide: scale=min(42,scale)
            delta=np.linalg.norm(data[k,None]-data[k],axis=2)*scale+1000*np.eye(len(k))
            closest=np.min(delta)
            span=np.ptp(data[:,0])*scale
            sep=np.linalg.norm(data[k[i]]-data[k[i+1]])*scale
            central=abs(((data[k[i]]+data[k[i+1]])/2-(data.min(0)+data.max(0))/2)[0])*scale
            value=(min(16,closest)+np.minimum(delta.min(1),14).mean()+span/13
                   -abs(direction-23)/6-abs(theta)/25-central/15+min(sep,28)/6
                   +min(i,len(k)-i-2)-max(0,max(abs(pitches(row,i)))-30)/4)
            if wide:value+=min(4,np.ptp(data[:,0]))*3-abs(theta)/16-abs(direction-23)/8
            if best is None or value>best[0]:
                best=(value,theta,direction,closest)
        value,theta,direction,closest=best
        candidates.append((value,row,i,m,xy,k,h,theta,a,direction,closest))
    candidates.sort(key=lambda c:-c[0])
    if wide:candidates=candidates[:48]
    key="wide" if wide else "scout"
    shortlist=[]
    for j,(_,row,i,m,xy,k,h,theta,a,b,nearest) in enumerate(candidates):
        if j%24==0:fig=plt.figure(figsize=(16,14.4))
        x=(j%4)/4+.004
        y=1-(1+j%24//4)/6+.008
        y1,d,y2,p=params(row,i)
        fig.text(x,y+.141,f"{j+1}   {row['pair_id']} @ {i}    {a:.0f}° → {b:.0f}°   min {nearest:.0f}",fontsize=10,weight='bold')
        fig.text(x,y+.124,f"{y1:.1f}   {d:.2f}m   {y2:.1f}   {p:.1f}°   pitch {pitches(row,i).round(1)}",fontsize=10,color=PURPLE)
        ax=fig.add_axes([x,y,.241,.12])
        pts=project(xy,theta)
        cx,cy=(pts.min(0)+pts.max(0))*.5
        r=max(np.ptp(pts[:,0])*.62,np.ptp(pts[:,1])*1.67)
        if wide:r=max(r,2.95)
        img=np.array(Image.open(m['background']).convert('RGB'))
        img[(img==img[0,0]).all(2)]=255
        ax.imshow(img,extent=m['image_extent'],transform=Affine2D().rotate_deg(theta)+ax.transData,alpha=.73)
        ax.plot(*pts.T,c=INK,lw=1.4,path_effects=[pe.withStroke(linewidth=3,foreground='white')])
        for n,q in enumerate(pts[k]):
            c=GREEN if n==0 else GOLD if n==len(k)-1 else BLUE if n==i else ORANGE if n==i+1 else LIGHT
            if n in (i,i+1):ax.scatter(*q,s=146,ec=PURPLE,lw=1.3,fc='none',zorder=6)
            ax.scatter(*q,s=105 if n==len(k)-1 else 42,c=c,edgecolor='white',marker='*' if n==len(k)-1 else 'o',zorder=5)
            ax.plot(*np.stack([q,q+project(h[n],theta)*r*.115]).T,c=c,lw=2)
        ax.set(xlim=(cx-r,cx+r),ylim=(cy-r*.44,cy+r*.44))
        ax.axis('off')
        shortlist.append([row['pair_id'],i,theta,a,b])
        if j%24==23 or j+1==len(candidates):
            fig.savefig(TMP/f"{key}{j//24}.png",dpi=93)
            plt.close(fig)
    (TMP/f"{key}.json").write_text(json.dumps(shortlist))
def tasks_for(ids):
    return {t['id']:t for t in read(BENCH) if t['id'] in ids}

def load_sample(row,task,i):
    frames,m,B,xy,k=source(row,task)
    v=geometry(row,i)
    assert v['reference_indices']==k[i:i+2] and k==v['sampled_reference_indices']
    headings=np.array([s['pose']['heading'] for s in wp(row)])@B
    assert np.allclose(headings[i:i+2],np.array(v['horizontal_headings'])@B)
    v.update(scene_id=m['scene'],trajectory_id=row['pair_id'],registered_map=m,
             map_file=str(framefile(row)),benchmark=str(BENCH),
             reference_route=task['reference_route'],recorded_positions_xy_m=xy.tolist(),
             waypoint_headings_xy=headings.tolist(),displayed_images=[m['background']])
    return v

def verify_panels(v,theta,alpha):
    i,j=v['waypoint_slots_zero_based']
    P=np.array(v['recorded_positions_xy_m'])[v['sampled_reference_indices']]
    h=np.array(v['waypoint_headings_xy'])
    directions=np.array([unit(h[i]),unit(P[j]-P[i]),unit(h[j])])
    raw=np.array([degrees(q) for q in directions])
    r=wrap(alpha-raw[1])
    top=project(directions,theta)
    local=project(directions,r)
    D=rotation(r-theta)
    assert np.linalg.det(D)>0
    np.testing.assert_allclose(top@D.T,local,atol=1e-9)
    np.testing.assert_allclose(top@top.T,local@local.T,atol=1e-9)
    rec0,rec1=v['validation']['blender_records']
    u=unit(v['scene_up'])
    def horizontal(d):return d-u*np.dot(d,u)
    def pitch(rec):return np.degrees(np.arctan2(np.dot(rec['forward'],u),np.linalg.norm(horizontal(rec['forward']))))
    def yaw(a,b):return np.degrees(np.arctan2(u@np.cross(a,b),np.dot(a,b)))
    actual=np.array(rec1['action_positions'])
    delta=horizontal(actual[2]-actual[1])
    render=[yaw(horizontal(rec0['heading']),delta),np.linalg.norm(delta),
            yaw(delta,horizontal(rec1['heading'])),pitch(rec1)-pitch(rec0)]
    saved=np.array(v['validation']['signed_yaw1_distance_yaw2_pitch'])
    err=np.abs(render-saved)
    assert np.all(err<[.1,.001,.1,.1])
    assert np.max(abs((actual-actual[0])@u))<.001
    pitch0,pitch1=v['validation']['pitches_deg']
    for basis in (top,local):
        a,d,b=map(degrees,basis)
        vals=[wrap(d-a),np.linalg.norm(P[j]-P[i]),wrap(b-d),pitch1-pitch0]
        np.testing.assert_allclose(vals,saved,atol=2e-5,rtol=0)
    v['checks']=dict(raw_angles_deg=raw.tolist(),angles_order=['h_t','m_t','h_t+1'],
        panel_a_deg=list(map(degrees,top)),panel_b_deg=list(map(degrees,local)),
        map_rotation_deg=theta,a_to_b_rotation_deg=wrap(r-theta),rotation_matrix=D.tolist(),
        heading_difference_deg=float(abs(wrap(raw[2]-raw[0]))),
        signed_actions_from_blender=render,absolute_replay_errors=err.tolist(),
        max_replay_height_change_m=float(np.max(abs((actual-actual[0])@u))),
        max_dot_product_change=float(np.max(abs(top@top.T-local@local.T))),
        status='pass')

# Pair, waypoint slot, map rotation, local rotation target, map scale, center offset.
CASES={
    'A':('45260877_0004',1,0.,23.,23.5,(0,0)),
    'B':('646af5e14b_0004',2,-33.58275159255,23.,45,(-6,2)),
    'C':('42446493_0006',1,-176.731343869213,23.,33,(0,-2)),
    'D':('47204296_0003',2,107.91212984361,23.,71,(0,0)),
    'E':('41069140_0002',4,-97.79082794098,23.,33,(0,0)),
}
def load_all():
    tasks=tasks_for({v[0] for v in CASES.values()})
    rows={r['pair_id']:r for r in read(MAN)['trajectories'] if r['pair_id'] in tasks}
    samples={}
    for letter,(pair,i,theta,alpha,_,_) in CASES.items():
        v=load_sample(rows[pair],tasks[pair],i)
        v['version']=letter
        verify_panels(v,theta,alpha)
        samples[letter]=v
    return samples
def positions(v):
    version=v['version']
    _,i,theta,alpha,s,shift=CASES[version]
    pts=project(v['recorded_positions_xy_m'],theta)
    center=(pts.max(0)+pts.min(0))/2 if version!='A' else np.array([1.12,2.23])
    origin=np.array([117,51])+shift-center*[s,-s]
    coords=pts*[s,-s]+origin
    head=project(v['waypoint_headings_xy'],theta)*[1,-1]
    return coords,head,origin
# Label offsets in points; guide endpoints and arrows are tuned for the crop only.
LABEL={
'A':((-3,12),(6,13),12,154),
'B':((-3,12),(-17,-3),31,209),
'C':((0,12),(15,-10),43,137),
'D':((-2,13),(4,17),36,214),
'E':((0,12),(12,-11),62,165)}
class Variant(Combined):
    def title(self,y,t):
        self.text(2,y,t,8.45,weight='bold',ha='left')

    def sampling(self,v):
        ver=v['version']
        _,i,theta,_,s,_=CASES[ver]
        self.title(6,'(a) Waypoint Sampling')
        self.line([(106,6),(117,6)],'#87949e',1)
        self.dot((111.5,6),1.65,GRAY)
        self.text(120,6,'Recorded path',7.2,ha='left')
        self.dot((181,6),2.6,LIGHT)
        self.text(186,6,'Waypoints',7.2,ha='left')
        m=v['registered_map']
        img=np.asarray(Image.open(m['background']).convert('RGB'))/255.
        rgb=.47*img+.21*img.mean(axis=2,keepdims=True)+.32
        rgb=np.dstack((rgb,(np.max(np.abs(img-img[0,0]),axis=2)>=.009).astype(float)))
        pts,h,origin=positions(v)
        trans=Affine2D().rotate_deg(theta).scale(s,-s).translate(*origin)
        assert np.allclose(trans.transform(v['recorded_positions_xy_m']),pts)
        im=self.ax.imshow(rgb,extent=m['image_extent'],origin='upper',zorder=0,transform=trans+self.ax.transData)
        im.set_clip_path(FancyBboxPatch((2,13),230,76,boxstyle='round,pad=0,rounding_size=3',transform=self.ax.transData))
        sample=pts[v['sampled_reference_indices']]
        self.line(pts,'white',2.3,layer=1)
        self.line(pts,'#818e9b',1.2,layer=2)
        self.ax.scatter(*pts.T,s=4,fc='#c4cdd4',ec='#72818e',lw=.22,zorder=3)
        lengths={'A':{5:6.35,7:7.35},'B':{1:6,6:6.5,7:8},'E':{2:7,3:8},'C':{4:9.6},'D':{4:4.55}}.get(ver,{})
        tips=[]
        for j,(pos,vec) in enumerate(zip(sample,h,strict=True)):
            last=j==len(sample)-1
            c=GREEN if j==0 else GOLD if last else BLUE if j==i else ORANGE if j==i+1 else LIGHT
            length=lengths.get(j,12.4 if j in [i,i+1] else 9.6)
            tip=pos+length*unit(vec)
            tips.append(tip)
            self.line([pos,tip],'white',2.05,layer=5)
            short=ver=='D' and j==4
            self.arrow(pos,tip,c,.7 if short else 1.05,2.4 if short else 3.25,2.75 if short else 3.15)
            radius=5.8 if last else 2.8 if j in (0,i,i+1) else 1.85 if short else 2.5
            self.ax.scatter(*pos,s=(2*radius)**2,marker='*' if last else 'o',color=c,ec='white',lw=.72,zorder=10)
        for j,p in enumerate(sample[i:i+2]):
            self.dot(p,4.59,'none','white',1.55,11)
            self.dot(p,4.59,'none',PURPLE,.9,12)
            end=np.array([LABEL[ver][2+j],92])
            guide=[p+unit(end-p)*4.6,end]
            self.line(guide,'white',1.12,(0,(1.28,1.28)),layer=1.1)
            self.line(guide,PURPLE,.55,(0,(2.6,2.6)),layer=1.2)
            label=self.text(*(p+LABEL[ver][j]),SYMBOLS[j],9.25,[BLUE,AMBER][j])
            label.set_path_effects([pe.withStroke(linewidth=2,foreground='white')])
        v['map_layout']=dict(matrix=trans.get_matrix().tolist(),positions_pt=sample.tolist(),
                             heading_tips_pt=np.asarray(tips).tolist())
    def decomposition(self,v):
        ver=v['version']
        self.title(101,'(b) Camera Motion Decomposition')
        self.text(3,116,'Top View',7.3,'#536675','bold','left')
        a,d,b=v['checks']['panel_b_deg']
        p,q=v['validation']['pitches_deg']
        A=np.array([22.,218.]); B=A+polar(d,141)
        fov=[np.degrees(2*np.arctan(K['width']/(2*K['fx']))) for K in
             [r['intrinsics'] for r in v['validation']['blender_records']]]
        v['local_layout']=dict(centers_pt=[A.tolist(),B.tolist()],fov_deg=fov,angles_deg=[a,d,b],
                               pitch_deg=[p,q],pt_per_meter=141/v['actions'][1]['magnitude'])
        self.camera(A,a,fov[0],BLUE,46 if ver=='B' else 50,80 if ver in ('B','E') else 89)
        self.camera(B,b,fov[1],ORANGE,42 if ver in ('B','E') else 44,52)
        self.line([B,B+polar(d,80)],GRAY,.85,(0,(2.5,2.2)))
        self.arrow(A,B-polar(d,3.1),lw=1.5,head=6,wide=5)
        self.arc(A,a,d,34,4,3.65)
        self.arc(B,d,b,30,4,3.65)
        self.text(22,230,SYMBOLS[0],10.5,BLUE)
        self.text(167,173,SYMBOLS[1],10.5,AMBER)
        self.text(*({'B':(43,131),'E':(31,132)}.get(ver,A+polar(a,98))),r'$\mathbf{h}_t$',10.5,BLUE)
        self.text(*({'B':(113,116),'E':(108,115),'C':(162,111),'D':(158,111)}.get(ver,B+polar(b,53)+[13,-1])),r'$\mathbf{h}_{t+1}$',10.5,AMBER)
        x,y={'C':(68,180),'E':(57,170)}.get(ver,(63,170))
        self.badge(x,y,1)
        self.text(x+15,y,r'$\Delta\psi_1$',9.6,PURPLE)
        mid=(A+B)/2
        self.text(*(mid+polar(d,24)+polar(d+90,9)),r'$\mathbf{m}_t$',10.5,PURPLE)
        self.badge(87,203,2)
        self.text(98,203,r'$d$',10.5,PURPLE)
        x,y={'A':(193,125),'B':(171,122),'C':(176,124),'D':(175,124),'E':(171,122)}[ver]
        self.badge(x,y,3)
        self.text(x+15,y,r'$\Delta\psi_2$',9.6,PURPLE)
        self.ax.add_patch(FancyBboxPatch((127,181),104,52,boxstyle='round,pad=0,rounding_size=4',
                                         fc='#f8fafc',ec='#dae2ea',lw=.5,zorder=0))
        self.text(133,189,'Side View',7.3,'#536675','bold','left')
        x0,y0,length,r,x,y={
            'A':(137,203,67,40,190,210),'B':(137,196,56,35,196,205),
            'C':(137,196,60,37,194,210),'D':(137,197,60,37,194,210),
            'E':(140,195,42,32,182,216)}[ver]
        Q=np.array([float(x0),float(y0)])
        self.line([Q-[5,0],[223,y0]],GRAY,.65,(0,(2,2)))
        self.arrow(Q,Q+polar(p,length),BLUE,1,4,3.5)
        self.arrow(Q,Q+polar(q,length),ORANGE,1.1,4,3.5)
        self.arc(Q,p,q,r,3.6,3.4)
        self.dot(Q,2.3,INK)
        self.badge(x,y,4)
        self.text(x+14,y,r'$\Delta\phi$',9.5,PURPLE)

def measure_figure(f,v):
    f.fig.canvas.draw()
    matrix=f.ax.transData.get_affine().get_matrix()[:2,:2]
    np.testing.assert_allclose(matrix.T@matrix,(f.fig.dpi/72)**2*np.eye(2),atol=1e-9)
    pt=v['map_layout']
    P=np.asarray(pt['positions_pt'])
    tips=np.asarray(pt['heading_tips_pt'])
    i,j=v['waypoint_slots_zero_based']
    vectors=[tips[i]-P[i],P[j]-P[i],tips[j]-P[j]]
    m=np.array(pt['matrix'])[:2,:2]
    s=np.linalg.norm(m[0])
    np.testing.assert_allclose(m@m.T,np.eye(2)*s**2,atol=1e-9)
    np.testing.assert_allclose([degrees(matrix@a) for a in vectors],v['checks']['panel_a_deg'],atol=1e-7)
    assert np.all(tips[:,1]>13) and np.all(tips[:,1]<89)
    assert all(np.all((p[:,0]>2)&(p[:,0]<232)&(p[:,1]>13)&(p[:,1]<89)) for p in [np.array(v['recorded_positions_xy_m'])@m.T+np.array(pt['matrix'])[:2,2]])
    scene=v['local_layout']
    a,d,b=scene['angles_deg']
    pitch1,pitch2=scene['pitch_deg']
    A,B=np.array(scene['centers_pt'])
    signed=np.array([d-a,np.linalg.norm(B-A)/scene['pt_per_meter'],b-d,pitch2-pitch1])
    np.testing.assert_allclose(signed,v['validation']['signed_yaw1_distance_yaw2_pitch'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(unit(B-A),polar(d))
    assert abs(np.linalg.norm(P[j]-P[i])/s-signed[1])<1e-5
    for k,action in enumerate(v['actions']):
        assert action['key']==['turn_right','move_forward','turn_left','turn_up' if signed[3]>0 else 'turn_down'][k]
        assert abs(abs(signed[k])-action['magnitude'])<2e-5
    v['checks'].update(action_names=[a['key'] for a in v['actions']],drawing_signed_actions=signed.tolist(),
                       map_scale_pt_m=s,axes_equal=True)
    # Test all text boxes in physical page coordinates, including math.
    renderer=f.fig.canvas.get_renderer()
    labels=[(obj.get_text(),obj.get_window_extent(renderer)) for obj in f.ax.texts]
    issues=[(a,b) for n,(a,u) in enumerate(labels) for b,z in labels[n+1:] if u.overlaps(z)]
    assert not issues,issues
    print(v['version'],v['pair_id'],'label bbox pairs:',issues,'replay errors:',v['checks']['absolute_replay_errors'])

def comparison(samples):
    fig=plt.figure(figsize=(10.5,8.7),facecolor='#edf1f5')
    for j,(letter,v) in enumerate(samples.items()):
        x=0.12+(j%3)*3.46
        y=4.48-(j//3)*4.29
        fig.text(x/10.5,(y+3.93)/8.7,'Version '+letter,color=INK,size=11,weight='bold',va='center')
        fig.text((x+3.25)/10.5,(y+3.93)/8.7,v['pair_id'],color='#425b72',ha='right',va='center',size=8.5)
        ax=fig.add_axes([x/10.5,y/8.7,3.25/10.5,3.75/8.7])
        ax.imshow(Image.open(DEST/letter/f'figure3_{letter}.png'))
        ax.axis('off')
    ax=fig.add_axes([7.04/10.5,.19/8.7,3.25/10.5,3.75/8.7],facecolor='white')
    ax.set(xlim=(0,234),ylim=(270,0),xticks=[],yticks=[])
    for edge in ax.spines.values():edge.set_visible(False)
    def tx(x,y,t,size=8.5,c=INK,ha='center',weight='normal'):
        ax.text(x,y,t,fontsize=size,color=c,ha=ha,va='center',weight=weight)
    tx(12,20,'Motion comparison',12,ha='left',weight='bold')
    tx(12,37,'Signed angles in degrees, distance in meters',8.2,'#52697c','left')
    xs=[18,55,95,130,166,207]
    for x,lab in zip(xs,['ID',r'$\Delta\psi_1$',r'$d$',r'$\Delta\psi_2$',r'$\Delta\phi$',r'$\Delta\theta$']):
        tx(x,63,lab,10,PURPLE)
    for j,(letter,v) in enumerate(samples.items()):
        y=86+j*24
        ax.plot([10,224],[y-12]*2,color='#d6dee6',lw=.5)
        tx(18,y,letter,9.5,weight='bold')
        a,d,b,p=v['validation']['signed_yaw1_distance_yaw2_pitch']
        for x,t in zip(xs[1:],[f'{a:+.1f}',f'{d:.2f}',f'{b:+.1f}',f'{p:+.1f}',f"{v['checks']['heading_difference_deg']:.1f}"]):
            tx(x,y,t.replace('-','−'),9.2)
    ax.plot([10,224],[194]*2,color='#d6dee6',lw=.5)
    tx(12,212,'Positive yaw turns left. Positive pitch looks up.',8.0,ha='left')
    tx(12,230,r'$\Delta\theta$ measures the angle between headings.',8.0,ha='left')
    tx(12,251,'All five action batches verified against replay.',8.2,GREEN,'left',weight='bold')
    fig.savefig(DEST/'figure3_comparison.png',dpi=400)
    plt.close(fig)

def report(samples):
    columns=['version','scene_id','trajectory_id','reference_index_from','reference_index_to',
             'yaw1_action','yaw1_deg','translation_action','distance_m','yaw2_action','yaw2_deg',
             'pitch_action','pitch_deg','heading_difference_deg','raw_displacement_deg','panel_a_deg','panel_b_deg',
             'a_to_b_rotation_deg','validation']
    checks={}
    with (DEST/'actions.csv').open('w',newline='') as stream:
        rows=csv.writer(stream);rows.writerow(columns)
        for letter,v in samples.items():
            ch=v['checks']
            rows.writerow([letter,v['scene_id'],v['pair_id'],*v['reference_indices'],
                *[x for act in v['actions'] for x in (act['key'],act['magnitude'])],
                ch['heading_difference_deg'],ch['raw_angles_deg'][1],ch['panel_a_deg'][1],ch['panel_b_deg'][1],
                ch['a_to_b_rotation_deg'],ch['status']])
            checks[letter]=dict(scene_id=v['scene_id'],pair_id=v['pair_id'],reference_indices=v['reference_indices'],
                actions=v['actions'],planned_errors=v['validation']['errors'],**ch)
    (DEST/'geometry_checks.json').write_text(json.dumps(dict(
        convention='CCW from the right. Signed actions are yaw (deg, left positive), horizontal distance (m), yaw, pitch (deg, up positive).',
        tolerances=dict(blender_m=.001,blender_deg=.1,drawn_angle_deg=.00002),versions=checks),indent=2,allow_nan=False)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scout',action='store_true')
    parser.add_argument('--proof',action='store_true')
    args=parser.parse_args()
    if args.scout or args.proof:TMP.mkdir(exist_ok=True,parents=True)
    if args.scout:
        scout(read(MAN)['trajectories']);return
    samples=load_all()
    for letter,v in samples.items():
        f=Variant()
        f.sampling(v)
        f.decomposition(v)
        f.action_strip(v['actions'])
        measure_figure(f,v)
        if args.proof:
            f.fig.savefig(TMP/f'proof{letter}.png',dpi=162)
        else:
            folder=DEST/letter
            folder.mkdir(exist_ok=True,parents=True)
            for ext in ['pdf','svg','png']:
                f.fig.savefig(folder/f'figure3_{letter}.{ext}',dpi=600,facecolor='white')
            (folder/'metadata.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
        plt.close(f.fig)
    if not args.proof:
        comparison(samples)
        report(samples)
if __name__=='__main__':
    main()
