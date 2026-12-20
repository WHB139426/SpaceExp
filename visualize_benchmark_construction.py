"""Draw SpaceExp construction examples from frozen test tasks and their registered maps.
From the project root: python -B visualize_benchmark_construction.py
Only outputs/paper/benchmark_construction is written.
"""
import sys
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from generate_benchmark import generate_benchmark as gb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/paper/benchmark_construction"
TEST = ROOT / "outputs/benchmark_test.json"
cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_text())


def load(name):
    tasks = [t for t in read(TEST) if t["scene"].split("/")[-1] == name
             and t["goal_type"] == "first_person"]
    folder = gb.DATA_ROOT / tasks[0]["scene"]
    maps = TEST.parent / Path(tasks[0]["preview"]).parent / ".map"
    frame = read(maps / "frame.json")
    cams = sorted(read(folder / "cameras.json"), key=lambda c: c["video_frame_index"])
    poses = np.linalg.inv([c["extrinsic"] for c in cams])
    up = np.asarray(frame["up"], float)
    up /= np.linalg.norm(up)
    basis = np.column_stack((frame["right"], frame["ahead"]))
    xy = (poses[:, :3, 3] - frame["origin"]) @ basis
    return tasks, folder, frame, cams, poses, up, basis, xy


def dedup(data):
    tasks, folder, frame, cams, poses, up, basis, xy = data
    # Observe the generator's original quality decisions, without patching it.
    eligible = {}
    def capture(call, event, value):
        if event == "return" and call.f_code is gb.analyze_view.__code__ and value:
            if value[0]["decision"] == "keep":
                eligible[call.f_locals["path"]] = value[0]["sharpness"]
    old = sys.getprofile()
    stats = Counter()
    try:
        sys.setprofile(capture)
        keep, _, heading, _, h, coords = gb.candidates(
            folder, cams, poses, up, frame, filter_stats=stats)
    finally:
        sys.setprofile(old)
    np.testing.assert_allclose(coords, xy)
    sharp = {i: eligible[p] for i,c in enumerate(cams)
             if (p := (folder / c["image_path"]).resolve()) in eligible}
    assert len(sharp) == stats["keep"]
    yaw = np.degrees(np.arctan2(heading @ basis[:,0], heading @ basis[:,1])) % 360
    pitch = np.degrees(np.arcsin(np.clip(poses[:, :3, 2] @ up, -1, 1)))
    keys = np.column_stack((np.floor(xy / gb.POSITION_BIN), np.floor(h / gb.HEIGHT_BIN),
                            yaw // gb.HEADING_BIN_DEGREES,
                            (pitch+90) // gb.PITCH_BIN_DEGREES)).astype(int)
    groups = defaultdict(list)
    for i in sharp:
        groups[tuple(keys[i])].append(i)
    assert sorted(max(g, key=sharp.get) for g in groups.values()) == keep
    return list(sharp), keep, keys, yaw, pitch, sharp
BLUE, ORANGE, INK, MUTED = "#075AC4", "#E26513", "#132A40", "#41586B"
GREEN, GOLD, DASH = "#008965", "#F89916", "#8B2852"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "text.color": INK, "pdf.fonttype": 42, "svg.fonttype":"none"})


def canvas(width, height):
    fig = plt.figure(figsize=(width,height),facecolor="white")
    def axes(x,y,w,h):
        return fig.add_axes([x/width,y/height,w/width,h/height])
    def label(x,y,text,fs=9,color=INK,bold=False,**kwargs):
        return fig.text(x/width,y/height,text,size=fs,color=color,ha="center",va="center",
                        weight="bold" if bold else "normal",**kwargs)
    return fig,axes,label


def map_axes(ax, frame, limits, grid=False):
    # Use the registered preview's native projection, with a muted backdrop.
    img = plt.imread(frame["background"])[...,:3]
    rgb = img*.70 + img.mean(axis=2,keepdims=True)*.30
    rgb = rgb*.75+.25
    rgb[np.max(np.abs(img-img[0,0]),axis=2)<.009]=[.963,.972,.98]
    ax.imshow(rgb,extent=frame["image_extent"],origin="upper",interpolation="antialiased")
    x0,x1,y0,y1=limits
    ax.set(xlim=(x0,x1),ylim=(y0,y1),aspect="equal",xticks=[],yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if grid:
        step=gb.POSITION_BIN
        for draw,lo,hi in [(ax.axvline,x0,x1),(ax.axhline,y0,y1)]:
            for tick in np.arange(np.ceil(lo/step)*step,hi,step):
                draw(tick,color="white",lw=1.05,alpha=.7)
                draw(tick,color=INK,lw=.41,alpha=.42)
    return ax


def scatter(ax,xy,keep,removed=(),scale=1):
    if len(removed):
        pts=xy[list(removed)]
        for col,lw in [("white",2.3),(ORANGE,1.1)]:
            ax.scatter(*pts.T,s=27*scale,facecolors="none",edgecolors=col,linewidths=lw,zorder=4)
    pts=xy[list(keep)]
    ax.scatter(*pts.T,s=13*scale,c=BLUE,edgecolors="white",linewidths=.55,zorder=5)


def dot(name,c,shape="o",solid=True,size=6):
    return Line2D([],[],marker=shape,ls="",label=name,ms=size,mec=c,mfc=c if solid else "none",mew=1.2)


def legend(ax,items):
    ax.axis("off")
    ax.legend(handles=items,ncol=len(items),loc="center",frameon=False,fontsize=8.5,
              columnspacing=1.4,handlelength=1.6,handletextpad=.45,labelcolor=INK)


def save(fig,stem,meta):
    for ext in ["pdf","png","svg"]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=450,facecolor="white")
    (OUT/f"{stem}.json").write_text(json.dumps(meta,indent=2)+"\n")
    plt.close(fig)


def viewpoint():
    data=load("scene0550_00")
    tasks,folder,frame,cams,poses,up,basis,xy=data
    ids,k,keys,yaw,pitch,sharp=dedup(data)
    removed=sorted(set(ids)-set(k))
    cell=(-1,0)
    inside=[i for i in ids if tuple(keys[i,:2])==cell]
    retained=[i for i in inside if i in k]
    rejected=[i for i in inside if i not in k]
    assert len({tuple(keys[i,[2,4]]) for i in retained})==1
    assert len(set(keys[retained,3]))==len(retained)==3
    assert len(ids)==122 and len(k)==54
    fig,axes,label=canvas(9.3,4.12)
    limits=frame["image_extent"]
    fig_axes=[]
    for x,title,summary in [(.06,"(a) Before Viewpoint Deduplication",f"{len(ids)} candidates"),
                            (3.75,"(b) After Viewpoint Deduplication",f"{len(k)} retained   ·   {len(removed)} removed")]:
        ax=map_axes(axes(x,.34,3.53,3.53),frame,limits,True)
        fig_axes.append(ax)
        label(x+1.765,3.995,title,10.6,bold=True)
        label(x+1.765,.155,summary,9.8,BLUE,True)
    scatter(fig_axes[0],xy,ids)
    ax=fig_axes[1]
    scatter(ax,xy,k,removed)
    corner=np.array(cell)*gb.POSITION_BIN
    for color,lw in [("white",2.8),(INK,1.35)]:
        ax.add_patch(Rectangle(corner,.5,.5,fill=False,ec=color,lw=lw,zorder=3))
    cx=8.30
    label(cx,3.72,"One XY cell",10.1,bold=True)
    label(cx,3.48,"0.5 m × 0.5 m",8.8,MUTED)
    zoom=axes(7.46,1.67,1.68,1.68)
    zoom.set(xlim=(-.67,.17),ylim=(-.14,.70),aspect="equal",xticks=[],yticks=[],facecolor="#F5F8FC")
    for sp in zoom.spines.values():
        sp.set_visible(False)
    zoom.add_patch(Rectangle(corner,.5,.5,ec=INK,fc="white",lw=1,ls="--"))
    scatter(zoom,xy,retained,rejected,1.8)
    for i in retained:
        angle=np.deg2rad(yaw[i])
        v=np.array([np.sin(angle),np.cos(angle)])
        zoom.annotate("",xy[i]+.136*v,xy[i],arrowprops=dict(arrowstyle="-|>",color=BLUE,
                     mutation_scale=9,lw=1.3,shrinkA=0,shrinkB=0),zorder=4)
        offset={188:(-.09,.163),250:(-.17,.164),257:(-.159,-.169)}[i]
        zoom.text(*(xy[i]+offset),f"{yaw[i]:.0f}°",ha="center",va="center",fontsize=8,color=BLUE,weight="bold",path_effects=[pe.withStroke(linewidth=2,foreground="#F5F8FC")])
    for y in (0,.5):
        line=ConnectionPatch((0,y),(-.5,y),coordsA=ax.transData,coordsB=zoom.transData,
                             color=INK,ls=(0,(3,3)),lw=.55,zorder=2)
        line.set_path_effects([pe.withStroke(linewidth=1.7,foreground="white")])
        fig.add_artist(line)
    label(cx,1.46,"3 heading bins",9.3,BLUE,True)
    label(cx,1.16,"Same height and\npitch bins",8.4,MUTED,linespacing=1.22)
    for y,solid,txt,c in [(.69,True,"Retained viewpoints",BLUE),(.4,False,"Removed duplicates",ORANGE)]:
        a=axes(7.48,y-.12,1.8,.24)
        a.axis("off")
        a.plot(.05,.5,"o",ms=6,mec=c,mfc=c if solid else "none",mew=1.25,transform=a.transAxes)
        a.text(.135,.5,txt,fontsize=8.3,va="center",transform=a.transAxes)
    meta=dict(scene=tasks[0]["scene"],manifest=str(TEST),map=frame,counts=dict(before=len(ids),after=len(k),removed=len(removed)),
              cell=cell,heading_degrees_clockwise_from="map ahead",bins=["x","y","height","heading","pitch"],
              viewpoints=[dict(image=cams[i]["image_path"],index=i,xy=xy[i].tolist(),key=keys[i].tolist(),
                               yaw=yaw[i],pitch=pitch[i],sharpness=sharp[i],retained=i in k) for i in ids])
    save(fig,"viewpoint_deduplication",meta)


def trajectories():
    tasks,folder,frame,cams,poses,up,basis,xy=load("c4c04e6d6c")
    lookup={t["id"]:t for t in tasks}
    indices={c["image_path"]:i for i,c in enumerate(cams)}
    fig,axes,label=canvas(9.3,3.46)
    meta=dict(scene=tasks[0]["scene"],map=frame,manifest=str(TEST),examples=[])
    limits=frame["image_extent"][:2]+frame["ylim"]
    for j,(suffix,group) in enumerate([("0003","near"),("0001","medium"),("0002","far")]):
        task=lookup["c4c04e6d6c_"+suffix]
        assert task["distance_group"]==group
        route=task["reference_route"]
        assert route[0]==task["initial_view"] and route[-1]==task["target_view"]
        idx=[indices[p] for p in route]
        assert idx==list(range(idx[0],idx[-1]+1))
        pts=xy[idx]
        d=np.linalg.norm(pts[-1]-pts[0])
        length=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
        assert abs(d-task["ground_distance_m"])<.000051
        assert abs(length-task["reference_path_length_m"])<.000051
        left=.045+j*3.11
        ax=map_axes(axes(left,.68,2.99,2.47),frame,limits)
        label(left+1.495,3.30,f"({chr(97+j)}) {group.title()}",12,bold=True)
        for arr,col,ls,lw in [(pts,BLUE,"-",1.75),(pts[[0,-1]],DASH,(0,(3,2)),1.35)]:
            ln,=ax.plot(*arr.T,color=col,ls=ls,lw=lw,solid_capstyle="round")
            ln.set_path_effects([pe.withStroke(linewidth=lw+1.5,foreground="white")])
        for pt,m,col,size in [(pts[0],"o",GREEN,64),(pts[-1],"*",GOLD,158)]:
            ax.scatter(*pt,marker=m,s=size,c=col,edgecolors="white",linewidths=.85,zorder=5)
        label(left+.76,.49,f"Distance  {d:.2f} m",8.75,DASH,True)
        label(left+2.265,.49,f"Route  {length:.2f} m",8.75,BLUE,True)
        meta["examples"].append(dict(task=task,xy_m=pts.tolist(),computed_ground_m=d,computed_route_m=length))
    legend(axes(0,.015,9.3,.31),[dot("Start",GREEN),dot("Goal",GOLD,"*",size=9),
           Line2D([],[],lw=1.8,color=BLUE,label="Reference trajectory"),
           Line2D([],[],lw=1.4,color=DASH,ls="--",label="Straight-line distance")])
    save(fig,"trajectory_pair_selection",meta)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    trajectories()
    viewpoint()

