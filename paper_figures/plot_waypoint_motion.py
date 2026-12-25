"""Final two-panel SpaceExp method figure. Run python -B paper_figures/plot_waypoint_motion.py.
Reuses point-cloud registration and numerical replay validation from the earlier figures.
All geometry is reconstructed from the SFT split and the original scene cameras.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch
from plot_camera_motion_decomposition import (
    Figure, polar, geometry, read, MAN, OUT, BLUE, ORANGE, PURPLE, GRAY, INK,
    NAMES, W, H, unit, wp, plt)
from plot_trajectory_distillation import source, BENCH, GREEN, GOLD, framefile
import matplotlib as mpl
mpl.rcParams.update({'mathtext.fontset':'cm', 'svg.hashsalt':'sx-waypoint-motion',
                     'pdf.fonttype':42,'svg.fonttype':'none'})
PAIR='45260877_0004'
INDEX=1
STEM=OUT/'fig_waypoint_motion'
SYMBOLS=[r'$P_{k_t}$',r'$P_{k_{t+1}}$']

def gather():
    row=next(r for r in read(MAN)['trajectories'] if r['pair_id']==PAIR)
    task=next(t for t in read(BENCH) if t['id']==PAIR)
    frames,m,B,xy,k=source(row,task)
    v=geometry(row,INDEX)
    assert v['reference_indices']==k[INDEX:INDEX+2]==[16,21]
    assert k==v['sampled_reference_indices']
    forward=unit(np.diff(xy[k[INDEX:INDEX+2]],axis=0)[0])
    assert np.allclose(forward, np.array(v['movement_direction'])@B,atol=1e-6)
    headings=np.array([s['pose']['heading'] for s in wp(row)])@B
    assert np.allclose(headings[INDEX:INDEX+2],np.array(v['horizontal_headings'])@B)
    v.update(registered_map=m,map_file=str(framefile(row)),benchmark=str(BENCH),
             reference_route=task['reference_route'],recorded_positions_xy_m=xy.tolist(),
             waypoint_headings_xy=headings.tolist(),displayed_images=[m['background']])
    return v

def local_geometry(v):
    m=np.array(v['movement_direction'])
    left=unit(np.cross(v['scene_up'],m))
    # Common rigid in-plane rotation. The page y coordinate increases downwards.
    alpha=23.
    R=np.column_stack([polar(alpha),polar(alpha+90)])@np.stack([m,left])
    assert np.allclose(R@R.T,np.eye(2))
    A=np.array([22.,218.])
    scale=141/np.linalg.norm(v['horizontal_displacement_m'])
    B=A+scale*R@np.array(v['horizontal_displacement_m'])
    vectors=np.array([v['horizontal_headings'][0],m,v['horizontal_headings'][1]])@R.T
    a,d,b=np.degrees(np.arctan2(-vectors[:,1],vectors[:,0]))
    assert np.allclose(unit(B-A),polar(d))
    p,q=v['validation']['pitches_deg']
    signed=[d-a,np.linalg.norm(B-A)/scale,b-d,q-p]
    np.testing.assert_allclose(signed,v['validation']['signed_yaw1_distance_yaw2_pitch'],atol=1e-7,rtol=0)
    fovs=[]
    for rec in v['validation']['blender_records']:
        K=rec['intrinsics']
        fovs.append(np.degrees(2*np.arctan(K['width']/(2*K['fx']))))
    v['drawing']=dict(page_pt=[W,H],local_axes=R.tolist(),pt_per_meter=scale,
                      centers_pt=[A.tolist(),B.tolist()],angles_deg=[a,d,b],
                      horizontal_fov_deg=fovs,signed_actions_from_drawing=signed)
    return A,B,a,d,b,p,q,fovs

class Combined(Figure):
    def sampling(self,v):
        self.title(6,'(a) Waypoint Sampling')
        self.line([(108,6),(119,6)],'#87949e',1)
        self.dot((113.5,6),1.65,GRAY)
        self.text(122,6,'Recorded path',7.2,ha='left')
        self.dot((181,6),2.6,BLUE)
        self.text(186,6,'Waypoints',7.2,ha='left')
        m=v['registered_map']
        img=np.asarray(Image.open(m['background']).convert('RGB'))/255.
        rgb=.47*img+.21*img.mean(axis=2,keepdims=True)+.32
        rgb[np.max(np.abs(img-img[0,0]),axis=2)<.009]=1
        def project(x):return (np.array(x)-[1.12,2.23])*[23.5,-23.5]+[117,51]
        x0,x1,y0,y1=m['image_extent']
        l,b=project((x0,y0));r,t=project((x1,y1))
        im=self.ax.imshow(rgb,extent=(l,r,b,t),zorder=0)
        im.set_clip_path(FancyBboxPatch((2,13),230,76,boxstyle='round,pad=0,rounding_size=3',
                                        transform=self.ax.transData))
        pts=project(v['recorded_positions_xy_m'])
        sampled=pts[v['sampled_reference_indices']]
        self.line(pts,'white',2.3,layer=1)
        self.line(pts,'#818e9b',1.2,layer=2)
        self.ax.scatter(*pts.T,s=4,fc='#c4cdd4',ec='#72818e',lw=.22,zorder=3)
        for j,(pos,h) in enumerate(zip(sampled,v['waypoint_headings_xy'],strict=True)):
            last=j==len(sampled)-1
            c=GREEN if j==0 else GOLD if last else BLUE
            length=6.35 if j==5 else 7.35 if last else 11.5
            tip=pos+length*unit(h)*[1,-1]
            self.line([pos,tip],'white',2.05,layer=5)
            self.arrow(pos,tip,c,1.05,3.2,3.15)
            self.ax.scatter(*pos,s=11.6**2 if last else 5.7**2,marker='*' if last else 'o',
                            color=c,ec='white',lw=.75,zorder=10)
        for j,p in enumerate(sampled[INDEX:INDEX+2]):
            self.dot(p,5.1,'none','white',2,11)
            self.dot(p,5.1,'none',PURPLE,.95,12)
            guide=[p+[-3+6*j,4],[12+132*j,92]]
            self.line(guide,'white',1.7,(0,(.9,.9)),layer=4)
            self.line(guide,PURPLE,.7,(0,(2.2,2.2)),layer=5)
            label=self.text(p[0]-2+4*j,p[1]+12,SYMBOLS[j],9,BLUE)
            label.set_path_effects([pe.withStroke(linewidth=1.8,foreground='white')])

    def decomposition(self,v):
        self.title(101,'(b) Camera Motion Decomposition')
        A,B,a,d,b,p,q,fovs=local_geometry(v)
        self.text(3,116,'Top view',7.3,'#536675','bold','left')
        self.camera(A,a,fovs[0],BLUE,50,91)
        self.camera(B,b,fovs[1],ORANGE,44,52)
        self.line([B,B+polar(d,80)],GRAY,.85,(0,(2.5,2.2)))
        self.arrow(A,B-polar(d,3.1),lw=1.5,head=6,wide=5)
        self.arc(A,a,d,33,4,3.65)
        self.arc(B,d,b,30,4,3.65)
        self.text(22,230,SYMBOLS[0],10.5,BLUE)
        self.text(167,173,SYMBOLS[1],10.5,'#ad5d0b')
        self.text(60,128,r'$\mathbf{h}_t$',10.5,BLUE)
        self.text(172,111,r'$\mathbf{h}_{t+1}$',10.5,'#ad5d0b')
        self.badge(61,168,1)
        self.text(76,168,r'$\Delta\psi_1$',9.6,PURPLE)
        mid=(A+B)/2
        self.text(*(mid+polar(d,24)+polar(d+90,9)),r'$\mathbf{m}_t$',10.5,PURPLE)
        self.badge(87,203,2)
        self.text(98,203,r'$d$',10.5,PURPLE)
        self.badge(193,125,3)
        self.text(208,125,r'$\Delta\psi_2$',9.6,PURPLE)
        self.ax.add_patch(FancyBboxPatch((127,181),104,52,boxstyle='round,pad=0,rounding_size=4',
                                         fc='#f8fafc',ec='#dae2ea',lw=.5,zorder=0))
        self.text(133,189,'Side view',7.3,'#536675','bold','left')
        Q=np.array([137.,203.])
        self.line([Q-[5,0],Q+[86,0]],GRAY,.65,(0,(2,2)))
        self.arrow(Q,Q+polar(p,67),BLUE,1,4,3.5)
        self.arrow(Q,Q+polar(q,67),ORANGE,1.1,4,3.5)
        self.arc(Q,p,q,40,3.6,3.4)
        self.dot(Q,2.3,INK)
        self.badge(190,210,4)
        self.text(204,210,r'$\Delta\phi$',9.5,PURPLE)

    def action_strip(self,actions):
        self.ax.add_patch(FancyBboxPatch((2,238),230,30,boxstyle='round,pad=0,rounding_size=4',
                                         fc='#f4f0fa',ec='none'))
        for j,act in enumerate(actions):
            x=30.4+57.5*j
            self.badge(x-19.5,246.5,j+1)
            self.text(x+5,246.5,NAMES[act['key']],7.3,weight='bold')
            m=act['magnitude']
            self.text(x,259.5,f'{m:.2f} m' if j==1 else f'{m:.1f}°',8.3,PURPLE,'bold')
            if j<3:self.arrow([x+23,259],[x+33,259],lw=.8,head=3.1,wide=3)

def main():
    v=gather()
    f=Combined()
    f.sampling(v)
    f.decomposition(v)
    f.action_strip(v['actions'])
    f.fig.canvas.draw()
    T=f.ax.transData.get_affine().get_matrix()[:2,:2]
    np.testing.assert_allclose(T@T.T,(f.fig.dpi/72)**2*np.eye(2),atol=1e-8)
    OUT.mkdir(exist_ok=True,parents=True)
    for ext in ('pdf','png','svg'):
        f.fig.savefig(STEM.with_suffix('.'+ext),dpi=600,facecolor='white')
    plt.close(f.fig)
    STEM.with_name(STEM.name+'_metadata.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(v['pair_id'],v['reference_indices'],v['drawing']['signed_actions_from_drawing'])
if __name__=='__main__':
    main()
