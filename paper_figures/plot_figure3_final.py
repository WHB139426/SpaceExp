"""Publication export of Version E. Run python -B paper_figures/plot_figure3_final.py."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from plot_figure3_variants import (Variant, DEST, OUT, CASES, SYMBOLS, read,
    verify_panels, measure_figure, plt)

class Final(Variant):
    def sampling(self, v):
        super().sampling(v)
        # Reduce only map chroma. Preserve gray level, alpha, and all overlays.
        image=self.ax.images[0]
        rgba=np.array(image.get_array(),copy=True)
        rgb=rgba[:,:,:3]
        neutral=rgb.mean(axis=2,keepdims=True)
        rgb[:]=neutral+.79*(rgb-neutral)
        image.set_data(rgba)
        # Adjust the stroke and its legend key, leaving the original samples fixed.
        for line in self.ax.lines:
            if line.get_color() in ('#818e9b','#87949e'):
                line.set_color('#596b7b')
                line.set_linewidth(line.get_linewidth()+.10)
        pos=np.array(v['map_layout']['positions_pt'][v['waypoint_slots_zero_based'][1]])
        label=next(o for o in self.ax.texts if o.get_text()==SYMBOLS[1])
        label.set_position(pos+[-19,-12])
        v['final_style']=dict(map_chroma_factor=.79,recorded_path='#596b7b',
                              target_label_offset_pt=[-19,-12])

def main():
    orig=DEST/'E'
    v=read(orig/'metadata.json')
    assert v['pair_id']=='41069140_0002'
    verify_panels(v,*CASES['E'][2:4])
    f=Final()
    f.sampling(v)
    f.decomposition(v)
    f.action_strip(v['actions'])
    measure_figure(f,v)
    path=OUT/'figure3_final'
    path.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:
        f.fig.savefig(path/f'Figure3.{ext}',dpi=600,facecolor='white')
    plt.close(f.fig)
    (path/'metadata.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    before=np.asarray(Image.open(orig/'figure3_E.png'))
    after=np.asarray(Image.open(path/'Figure3.png'))
    assert np.array_equal(before[790:],after[790:])
    print('Panel b unchanged',after.shape)
if __name__=='__main__':
    main()
