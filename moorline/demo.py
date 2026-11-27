"""Repeat drone-style views of a fictional coastal survey strip."""

from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from .frame import Frame, Scene


TRAINING_LABEL="Gannet Reach · synthetic field strip"
TRAINING_SOURCE="moorline_gannet_reach_v1"

SET=[
    ("GR-01 · Low spring",0,.35,(0,0)),
    ("GR-02 · Rising",27,.65,(1,-2)),
    ("GR-03 · Mid tide",52,.93,(-3,0)),
    ("GR-04 · High water",83,1.31,(2,1)),
    ("GR-05 · Overcast return",157,.78,(-2,1)),
]


def _p(x,y,a,b,r):
    return np.exp(-((x-a)/(r[0]+1e-5))**2/2-((y-b)/(r[1]+1e-5))**2/2)


def _terrain(shape,tide):
    y,x=np.indices(shape,dtype=float)
    boundary=137 + 22*np.cos((x-21)/51) - 0.2*x
    tidal=boundary-24*(tide-.5)
    ydist=y-tidal
    creek=(x-(145 + 16*np.cos((y-35)/24) + .13*y))**2
    creek_region=np.exp(-creek/(2*(4+0.019*y)**2))
    terrace=np.tanh(ydist/5)
    wet=((ydist>=-9)&(ydist<1))&(y>65)
    offshore=ydist>1
    meander=(creek_region>.64)&(y>35)&(y<tidal+8)
    pools=(np.maximum(_p(x,y,202,77,(12,7)),_p(x,y,220,95,(9,3)))>.64)&~offshore
    marsh=np.clip(((_p(x,y,98,62,(36,23))-.33)*2.3),0,.91)
    dune=np.maximum(_p(x,y,225,23,(70,12)),_p(x,y,25,19,(45,10)))
    return y,x,ydist,terrace,wet,offshore,meander,pools,marsh,dune


def _reflective_ripples(y,x,rng):
    shadow=0.5+0.5*np.tanh((np.sin((y+x*.15)/9)+0.3)*2)
    thin=0.5+0.5*np.sin(y*1.23+0.35*np.sin(x/28)+x/5.8)
    texture=gaussian_filter(rng.normal(0,1,y.shape),.6)
    return 0.9+5*shadow+4*thin+2.5*texture


def _mix(a,b,ratio):
    return a*(1-ratio[...,None])+b*ratio[...,None]


def _render(shape,tide,rng,minutes):
    y,x,distance,terrace,wet,offshore,meander,pools,marsh,dune=_terrain(shape,tide)
    ground=np.tile([174.0,147.0,103.0],(*shape,1))
    texture=_reflective_ripples(y,x,rng)
    ground+=texture[...,None]*[1.1,0.76,0.48]
    ground=_mix(ground,[197,178,135],dune*.45)
    ground=_mix(ground,[120,100,73],np.clip(np.exp(-np.abs(distance)/26)*.58+wet*.28,0,1))
    clustered=np.clip(marsh+gaussian_filter(rng.uniform(-.55,.65,shape),1.8),0,1)
    marsh_colour=np.stack([80+3*texture,91+4*texture,57+texture],axis=-1)
    ground=_mix(ground,marsh_colour,clustered)
    water=np.clip((distance+2.4)/5,0,1)
    water=np.maximum(water,np.where(meander,.80,0))
    water=np.maximum(water,np.where(pools,.85,0))
    water_lift=_reflective_ripples(y+minutes*.12,x+minutes*.2,rng)
    sea=np.stack([55+water_lift*.4,96+water_lift*.64,110+water_lift*.75],axis=-1)
    soft_sea=np.clip(distance/41,0,1)
    sea=_mix(sea,[50,72,108],soft_sea*.35)
    image=_mix(ground,sea,water)
    glints=(rng.random(shape)<.065)*water
    shine=gaussian_filter(glints.astype(float),.7)*120.0
    image+=shine[...,None]*[1.0,1.15,1.2]
    if minutes>=157:
        cloud=(.38*_p(x,y,55,y.shape[0]-.47*y.shape[0],(42,58)))
        image=_mix(image,[77,82,91],cloud)
    paths=(np.abs(y-(37+3*np.sin(x/31)))<1.1)&(x>135)&(x<250)
    image[paths]=[172,162,135]
    return np.rint(np.clip(image,0,255)).astype(np.uint8)


def survey_frames():
    start=datetime(2026,3,8,11,20,tzinfo=timezone.utc)
    shape=(232,320)
    for index,(label,minute,tide,offset) in enumerate(SET):
        rng=np.random.default_rng(1400+index)
        image=_render(shape,tide,rng,minute)
        dx,dy=offset
        source=np.stack([shift(image[...,ch],shift=(dy,dx),order=0,mode="nearest") for ch in range(3)],axis=-1)
        valid=np.ones(shape,dtype=bool)
        valid[:2,:]=False
        valid[-2:,:]=False
        valid[:,0:2]=False
        valid[:,-2:]=False
        valid[113:134,254:260]=False
        valid[88:97,20:27]=False
        if index in (2,4):
            valid[150:160,138:165]=False
        notes=f"Procedural fictional coastline, not a field survey. Nominal shift {dx:+d}, {dy:+d} pixels."
        metadata=Scene.read(
            {"captured_at":(start+timedelta(minutes=minute)).isoformat(),"instrument":"Simulated orthophoto",
             "orientation":"north-up","sky":"overcast" if index==4 else "sun","tide_m":tide,
             "mm_per_pixel":65.0,"notes":notes},name=label,synthetic=True,
        )
        yield Frame(source,valid,metadata)
