"""Registered scene underlays for E1_inline. Run from the SpaceExp root with python -B."""
import argparse
import json
import shutil
import numpy as np
from PIL import Image
from matplotlib.transforms import Affine2D
from plot_figure3_zoom import (Zoom, DIR, ORIGINAL, PROOF, CASES, read, verify_panels,
                               W, polar, plt, INK)

OUT = DIR / 'backgrounds'
BASE = DIR / 'Figure3_E1_inline'
ALPHAS = (0., .08, .12, .18)
CHROMA = .55


def register(v, top, lower):
    # Both panels use page coordinates (y down). Compose the overview's
    # metric projection with one orientation-preserving planar similarity.
    src = top[1] - top[0]
    dst = lower[1] - lower[0]
    a, b = np.array([src @ dst, src[0]*dst[1]-src[1]*dst[0]]) / (src @ src)
    zoom = Affine2D().translate(*-top[0]).scale(np.hypot(a,b)).rotate(
        np.arctan2(b,a)).translate(*lower[0])
    trans = Affine2D(np.asarray(v['map_layout']['matrix'])) + zoom
    matrix = trans.get_matrix()
    linear = matrix[:2,:2]
    scale = np.linalg.norm(linear[:,0])
    np.testing.assert_allclose(linear.T @ linear, scale**2*np.eye(2), atol=1e-8)
    xy = np.asarray(v['recorded_positions_xy_m'])[v['reference_indices']]
    error = np.linalg.norm(trans.transform(xy)-lower, axis=1)
    assert error.max() < 1e-7
    directions = np.asarray(v['waypoint_headings_xy'])[v['waypoint_slots_zero_based']] @ linear.T
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    h0, _, h1 = v['local_layout']['angles_deg']
    np.testing.assert_allclose(directions, [polar(h0),polar(h1)], atol=1e-9)
    return trans, dict(pair_id=v['pair_id'],source=v['registered_map']['background'],
                       extent_m=v['registered_map']['image_extent'],scene_to_page=matrix.tolist(),
                       centers_pt=lower.tolist(),center_residual_pt=error.tolist(),
                       pt_per_meter=scale,zoom_factor=float(np.hypot(a,b)),
                       heading_check='pass',chroma=CHROMA,opacity=ALPHAS)


def ramp(x):
    t = np.clip(x,0,1)
    return t*t*(3-2*t)


def underlay(ax, m, trans):
    # Use the original orthographic point-cloud raster, without trajectory overlays.
    with Image.open(m['background']) as im:
        data = np.asarray(im.convert('RGB'),dtype=float)/255.
    h,w = data.shape[:2]
    left,right,bottom,top = m['image_extent']
    dx,dy = (right-left)/w,(top-bottom)/h
    # Limit the registered image to the region behind the plan view.
    box = trans.inverted().transform([[0,90],[W,90],[0,213],[W,213]])
    x0,x1 = np.clip([int((box[:,0].min()-left)/dx)-3,int((box[:,0].max()-left)/dx)+4],0,w)
    y0,y1 = np.clip([int((top-box[:,1].max())/dy)-3,int((top-box[:,1].min())/dy)+4],0,h)
    extent = [left+x0*dx,left+x1*dx,top-y1*dy,top-y0*dy]
    rgb = data[y0:y1,x0:x1]
    valid = np.max(np.abs(rgb-data[0,0]),axis=-1)>=.009
    gray = rgb @ np.array([.2126,.7152,.0722])
    color = CHROMA*rgb+(1-CHROMA)*gray[...,None]
    u,v = np.meshgrid(left+(np.arange(x0,x1)+.5)*dx,top-(np.arange(y0,y1)+.5)*dy)
    x,y = trans.transform(np.column_stack([u.ravel(),v.ravel()])).T.reshape(2,*u.shape)
    # Smoothly feather the exterior in printed points, independently of the map DPI.
    envelope = ramp((1-((x-W/2)/115)**4-((y-151.5)/59)**4)/.86)
    mask = envelope*valid
    layer = ax.imshow(np.dstack([color,mask]),extent=extent,origin='upper',
                      transform=trans+ax.transData,interpolation='bilinear',
                      interpolation_stage='rgba',zorder=-2)
    return layer


def build(proof):
    v = read(ORIGINAL/'metadata.json')
    assert v['pair_id']=='41069140_0002'
    verify_panels(v,*CASES['E'][2:4])
    f = Zoom()
    top = f.top(v,'E1')
    lower = np.asarray(f.lower(v,inline=True,expand_pitch=True))
    for j in (0,1):
        f.guide(top[j],lower[j],j)
    f.strip(v)
    trans, validation = register(v,top,lower)
    print(validation,flush=True)
    layer = underlay(f.ax,v['registered_map'],trans)
    f.check(top,lower)
    if not proof:
        OUT.mkdir(exist_ok=True)
        (OUT/'registration.json').write_text(json.dumps(validation,indent=2)+'\n')
    for n,alpha in enumerate(ALPHAS,1):
        layer.set_alpha(alpha)
        if proof:
            f.fig.savefig(PROOF/f'underlay{n}.png',dpi=216)
            continue
        print('Exporting V',n,flush=True)
        for ext in ('pdf','svg','png'):
            dest = OUT/f'Figure3_V{n}.{ext}'
            if not alpha:
                shutil.copyfile(BASE.with_suffix('.'+ext),dest)
            else:
                f.fig.savefig(dest,dpi=600,facecolor='white')
    plt.close(f.fig)


def sheets(proof):
    dpi = 216 if proof else 600
    px = lambda pt: round(pt*dpi/72)
    dest = PROOF if proof else OUT
    images = []
    for n in range(1,5):
        name = f'underlay{n}.png' if proof else f'Figure3_V{n}.png'
        with Image.open(dest/name) as im:
            images.append(np.asarray(im.convert('RGB')))
    # Verify the whole overview, action strip and inside of the inset.
    for arr in images[1:]:
        assert np.array_equal(arr[:px(90)],images[0][:px(90)])
        assert np.array_equal(arr[px(213):],images[0][px(213):])
        inset = np.s_[px(159):px(207),px(129):px(229)]
        assert np.array_equal(arr[inset],images[0][inset])
    for detail in (False,True):
        cols = 2 if detail else 4
        rows = 4//cols
        y0,y1 = (px(90),px(213)) if detail else (0,images[0].shape[0])
        w,h = images[0].shape[1], y1-y0
        pad,header = px(8),px(20)
        width,height = cols*(w+pad)+pad, rows*(h+header)+pad
        fig = plt.figure(figsize=(width/dpi,height/dpi),dpi=dpi,facecolor='#edf1f5')
        for j,alpha in enumerate(ALPHAS):
            x = pad+(j%cols)*(w+pad)
            y = height-(j//cols+1)*(h+header)
            fig.figimage(images[j][y0:y1],xo=x,yo=y)
            label = f'Opacity {alpha:.2f}' if alpha else 'White'
            fig.text((x+w/2)/width,(y+h+header/2)/height,f'V{j+1}    ·    {label}',
                     ha='center',va='center',color=INK,weight='bold',size=9.3)
        name = 'Figure3_detail' if detail else 'Figure3_comparison'
        fig.savefig(dest/(name+'.png'),dpi=dpi)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--proof',action='store_true')
    args=parser.parse_args()
    build(args.proof)
    sheets(args.proof)
