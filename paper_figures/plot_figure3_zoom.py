"""Continuous zoom from the registered Version E map to its actual camera pair.
Run python -B paper_figures/plot_figure3_zoom.py from the SpaceExp checkout.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.transforms import Affine2D
from plot_figure3_final import Final
from plot_figure3_variants import (read, OUT, CASES, SYMBOLS, verify_panels, BLUE, ORANGE, PURPLE,
                                    GRAY, INK, polar, unit, plt)

ORIGINAL=OUT/'figure3_final'
DIR=OUT/'figure3_zoom'
PROOF=Path('/data4/tmp/haibo-spaceexp/fig3')
W,H=234,246
COLORS=[BLUE,ORANGE]
def cubic(p,c1,c2,q):
    t=np.linspace(0,1,501)[:,None]
    return (1-t)**3*p+3*(1-t)**2*t*np.array(c1)+3*(1-t)*t*t*np.array(c2)+t**3*q

class Zoom(Final):
    def __init__(self):
        self.fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
        self.ax=self.fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0),aspect='equal')
        self.ax.axis("off")
        self.routes=[]
        self.exclusions=[]

    def title(self,*args,**kwargs):
        pass

    def top(self,v,mode):
        # Reuse the exact scene, background treatment, registered poses and heading arrows.
        super().sampling(v)
        for l in list(self.ax.lines):
            if l.get_zorder() in [1.1,1.2]:l.remove()
            elif l.get_color()=='#596b7b' and len(l.get_xdata())==2:
                l.set_xdata([60,72])
        for c in self.ax.patches:
            if not isinstance(c,Circle):continue
            if np.allclose(c.center,(111.5,6)):c.center=(66,6)
            if np.allclose(c.center,(181,6)):c.center=(135,6)
        pts=np.array(v['map_layout']['positions_pt'])[v['waypoint_slots_zero_based']]
        for j,pt in enumerate(pts):
            for c in self.ax.patches:
                if isinstance(c,Circle) and np.allclose(c.center,pt):
                    if c.get_zorder()==11:c.set_linewidth(2.15)
                    if c.get_zorder()==12:c.set_edgecolor(COLORS[j]);c.set_linewidth(1.02)
        for obj in list(self.ax.texts):
            txt=obj.get_text()
            if txt=='Recorded path':obj.set_x(76)
            if txt=='Waypoints':obj.set_x(140)
            if txt in SYMBOLS:
                if mode=='E2':obj.remove()
                else:
                    j=SYMBOLS.index(txt)
                    obj.set_position(pts[j]+([10,12] if j==0 else [-19,-12]))
        return pts

    def camera(self,p,a,fov,c,length,extension):
        self.exclusions.append(np.array([p,p+polar(a-fov/2,length),p+polar(a+fov/2,length),p]))
        self.exclusions.append(np.array([p,p+polar(a,extension)]))
        super().camera(p,a,fov,c,length,extension)

    def arc(self,p,a,b,r,head=4,wide=3.65):
        self.exclusions.append(np.array([p+polar(t,r) for t in np.linspace(a,b,121)]))
        super().arc(p,a,b,r,head,wide)

    def action_key(self,number,anchor,outward,offset,label,gap,elbow=0):
        # Short unheaded leaders touch the actual arc/shaft, without obscuring it.
        tip=anchor+offset*outward
        center=tip+[elbow,0]
        self.line([anchor,tip,center] if elbow else [anchor,center],PURPLE,.64,layer=9)
        self.badge(*center,number)
        self.text(center[0]+gap,center[1],label,10.5 if number==2 else 9.6,PURPLE)

    def lower(self,v,linked=False,inline=False,expand_pitch=False):
        geo=v['local_layout']
        a,d,b=geo['angles_deg']
        p,q=geo['pitch_deg']
        f0,f1=geo['fov_deg']
        old=np.array(geo['centers_pt'])
        A=np.array([39.,193.])
        B=A+(old[1]-old[0])*.95
        assert np.allclose(unit(B-A),polar(d))
        self.camera(A,a,f0,BLUE,49,76)
        self.camera(B,b,f1,ORANGE,40,50)
        self.line([B,B+polar(d,48)],GRAY,.85,(0,(2.5,2.2)))
        self.arrow(A,B-polar(d,3.1),lw=1.5,head=6,wide=5)
        self.arc(A,a,d,34)
        self.arc(B,d,b,30)
        self.text(39,205,SYMBOLS[0],10.5,BLUE)
        self.text(173,150,SYMBOLS[1],10.5,ORANGE)
        self.text(55,116,r'$\mathbf{h}_t$',10.5,BLUE)
        self.text(120,97,r'$\mathbf{h}_{t+1}$',10.5,ORANGE)
        mid=(A+B)/2
        self.text(*(mid+polar(d,21)+polar(d+90,9)),r'$\mathbf{m}_t$',10.5,PURPLE)
        if inline:
            # Place each disk on its shaft, leaving space before the arrowhead.
            one=A+polar(a+.60*(d-a),34)
            two=mid
            three=B+polar((d+b)/2,30)
            self.badge(*one,1)
            self.text(*(one+[15,-6]),r'$\Delta\psi_1$',9.6,PURPLE)
            self.badge(*two,2)
            self.text(*(two+polar(d-90,10.5)),r'$d$',10.5,PURPLE)
            self.badge(*three,3)
            self.text(*(three+[15,-6]),r'$\Delta\psi_2$',9.6,PURPLE)
        elif linked:
            yaw1=polar(a+.6*(d-a))
            yaw2=polar((d+b)/2)
            self.action_key(1,A+34*yaw1,yaw1,8.6,r'$\Delta\psi_1$',15)
            self.action_key(2,A+.48*(B-A),polar(d-90),8.6,r'$d$',10)
            self.action_key(3,B+30*yaw2,yaw2,8.6,r'$\Delta\psi_2$',15)
        else:
            self.badge(74,145,1)
            self.text(89,145,r'$\Delta\psi_1$',9.6,PURPLE)
            self.badge(99,178,2)
            self.text(110,178,r'$d$',10.5,PURPLE)
            self.badge(176,96,3)
            self.text(191,96,r'$\Delta\psi_2$',9.6,PURPLE)
        self.ax.add_patch(FancyBboxPatch((127,157),104,52,boxstyle='round,pad=0,rounding_size=4',
                                         fc='#f8fafc',ec='#dae2ea',lw=.5,zorder=0))
        if inline:
            # Optional schematic magnification about the bisector only in the inset.
            # The action strip always uses measured values from the original metadata.
            self.text(224,165,'Side View',7.3,'#536675','bold','right')
            Q=np.array([139.,162.])
            self.line([Q-[5,0],[184,162]],GRAY,.65,(0,(2,2)))
            ray,r,head,width=56,51,2.65,2.85
            if expand_pitch:
                center,half=(p+q)/2,(q-p)*1.7/2
                p,q=center-half,center+half
                ray,r,head,width=51,45,3.6,3.4
            self.arrow(Q,Q+polar(p,ray),BLUE,1,4,3.5)
            self.arrow(Q,Q+polar(q,ray),ORANGE,1.1,4,3.5)
            self.arc(Q,p,q,r,head,width)
            self.dot(Q,2.3,INK)
            four=Q+polar((p+q-np.degrees(head/r))/2,r)
            self.badge(*four,4)
            self.text(*(four+[16,1]),r'$\Delta\phi$',9.6,PURPLE)
            return [A,B]
        self.text(133,165,'Side View',7.3,'#536675','bold','left')
        Q=np.array([140.,171.])
        self.line([Q-[5,0],[223,171]],GRAY,.65,(0,(2,2)))
        self.arrow(Q,Q+polar(p,42),BLUE,1,4,3.5)
        self.arrow(Q,Q+polar(q,42),ORANGE,1.1,4,3.5)
        self.arc(Q,p,q,32,3.6,3.4)
        self.dot(Q,2.3,INK)
        if linked:
            # Exit the narrow pitch sector between the two ray tips before placing the badge.
            pitch=polar((p+q)/2)
            self.action_key(4,Q+32*pitch,pitch,10,r'$\Delta\phi$',14,elbow=10)
        else:
            self.badge(182,192,4)
            self.text(196,192,r'$\Delta\phi$',9.5,PURPLE)
        return [A,B]

    def guide(self,start,end,j):
        # Construct center-to-center, then trim by the true radii in page points.
        if j==0:
            bend=np.array([86.,90.])
            full=np.vstack([cubic(start,[127,77],[107,81],bend),
                            cubic(bend,[23,117],[-19,144],end)[1:]])
        else:
            bend=np.array([198.,84.])
            full=np.vstack([cubic(start,[161,69],[181,73],bend),
                            cubic(bend,[241,112],[232,133],end)[1:]])
        def cut(x,center,r):
            d=np.linalg.norm(x-center,axis=1)
            i=np.flatnonzero(d>=r)[0]
            v=x[i]-x[i-1]
            b=x[i-1]-center
            t=(-v@b+np.sqrt((v@b)**2-(v@v)*(b@b-r*r)))/(v@v)
            return np.vstack((x[i-1]+t*v,x[i:]))
        path=cut(cut(full,start,4.59)[::-1],end,3.05)[::-1]
        length=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        lw=.86
        # Fit an integer number of dashes so both ends make visible contact.
        n=round(length/4.7)
        step=length/(n+.56)
        ls=(0,(step*.56/lw,step*.44/lw))
        self.ax.plot(*path.T,c='white',lw=1.55,alpha=.62,zorder=.25)
        self.ax.plot(*path.T,c=COLORS[j],alpha=.58,lw=lw,ls=ls,dash_capstyle='butt',zorder=.35)
        self.routes.append(path)

    def strip(self,v):
        # Reuse the original strip, translated by exactly 24 pt.
        before=set(self.ax.get_children())
        self.action_strip(v['actions'])
        for item in set(self.ax.get_children())-before:
            item.set_transform(Affine2D().translate(0,-24)+self.ax.transData)

    def check(self,top,lower):
        self.fig.canvas.draw()
        T=self.ax.transData
        mat=T.get_affine().get_matrix()[:2,:2]
        assert np.allclose(mat.T@mat,(self.fig.dpi/72)**2*np.eye(2))
        assert self.routes[0][:,0].max()<self.routes[1][:,0].min()
        for j,path in enumerate(self.routes):
            assert np.isclose(np.linalg.norm(path[0]-top[j]),4.59)
            assert np.isclose(np.linalg.norm(path[-1]-lower[j]),3.05)
            assert path[:,0].min()>1 and path[:,0].max()<W-1
            for obj in self.ax.texts:
                box=obj.get_window_extent(self.fig.canvas.get_renderer()).transformed(T.inverted())
                if np.any(np.all((path>=box.min-1)&(path<=box.max+1),axis=1)):
                    print('Guide near text:',j,obj.get_text())
            for obj in self.exclusions:
                seg=np.diff(obj,axis=0)
                u=path[:,None,:]-obj[None,:-1,:]
                t=np.clip((u*seg).sum(2)/(seg*seg).sum(1),0,1)
                dist=np.linalg.norm(u-t[:,:,None]*seg,axis=2).min()
                if dist<1.5:print('Guide near geometry:',j,obj[0],dist)
            print(j,'bounds',path.min(0),path.max(0))

def make(mode,proof):
    v=read(ORIGINAL/'metadata.json')
    assert v['pair_id']=='41069140_0002'
    verify_panels(v,*CASES['E'][2:4])
    f=Zoom()
    top=f.top(v,mode)
    lower=f.lower(v,linked=mode=='E1_linked',inline=mode.startswith('E1_inline'),
                  expand_pitch=mode=='E1_inline')
    for j in (0,1): f.guide(top[j],lower[j],j)
    f.strip(v)
    f.check(top,lower)
    if proof:
        f.fig.savefig(PROOF/f'zoom{mode}.png',dpi=216)
    else:
        DIR.mkdir(parents=True,exist_ok=True)
        for ext in ['pdf','svg','png']:
            f.fig.savefig(DIR/f'Figure3_{mode}.{ext}',dpi=600,facecolor='white')
    plt.close(f.fig)

def compare(linked=False,inline=False):
    # Use the 600 dpi exports at native size. Headers are outside the artwork.
    dpi=600
    w,h=1950,2050
    gap,pad,header=74,60,172
    width,height=w*2+gap+2*pad,h+header+pad
    sheet=plt.figure(figsize=(width/dpi,height/dpi),dpi=dpi,facecolor='#ecf1f6')
    versions=([('E1_inline_true','True pitch angle'),('E1_inline','Pitch angle ×1.7')] if inline else
              [('E1','Original'),('E1_linked','Linked actions')] if linked else
              [('E1','Labels at both scales'),('E2','Labels in zoom only')])
    for j,(key,label) in enumerate(versions):
        x=pad+(w+gap)*j
        with Image.open(DIR/f'Figure3_{key}.png') as im:
            assert im.size==(w,h)
            sheet.figimage(np.asarray(im.convert('RGB')),xo=x,yo=pad)
        sheet.text((x+w/2)/width,1-header/2/height,f'{key[:2]}   ·   {label}',
                   ha='center',va='center',fontsize=10,weight='bold',color=INK)
    sheet.savefig(DIR/('Figure3_E1_inline_comparison.png' if inline else
                       'Figure3_E1_linked_comparison.png' if linked else 'Figure3_E1_E2_comparison.png'),dpi=dpi)
    plt.close(sheet)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proof',action='store_true')
    styles=parser.add_mutually_exclusive_group()
    styles.add_argument('--linked',action='store_true',help='Render only E1 with action markers attached to their arrows.')
    styles.add_argument('--inline',action='store_true',help='Render E1 with action numbers centered on the strokes.')
    args=parser.parse_args()
    modes=('E1_inline_true','E1_inline') if args.inline else ('E1_linked',) if args.linked else ('E1','E2')
    for mode in modes:make(mode,args.proof)
    if not args.proof:compare(args.linked,args.inline)
