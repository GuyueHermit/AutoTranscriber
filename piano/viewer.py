"""Offline, synchronized inspection of a piano transcription and its fit."""

import base64
from html import escape
import json
from pathlib import Path

import numpy as np


# Bound the embedded raster data to ~12 MB even for a whole recital. MIDI
# events retain their original resolution at every zoom level.
_MAX_TIMES = 6144
_MAX_BINS = 448


def _centres(values, limit):
    starts = np.arange(min(limit, len(values)), dtype=np.intp)
    if len(values) > limit:
        starts = starts * len(values) // limit
    ends = np.r_[starts[1:], len(values)] if len(starts) else starts
    return starts, ((values[starts] + values[ends - 1]) * 0.5).tolist()


def _spectral_data(result):
    times = np.asarray(result["times"], dtype=float)
    freq = np.asarray(result["frequencies"], dtype=float)
    src, fit, keys = (np.asarray(result[k]) for k in
                      ("spectrum", "reconstruction", "activation"))
    if (times.ndim != 1 or freq.ndim != 1 or src.shape != (len(freq), len(times))
            or fit.shape != src.shape or keys.shape != (88, len(times))):
        raise ValueError("Expected spectrum and reconstruction (F,T), activation (88,T)")
    if (not np.isfinite(times).all() or not np.isfinite(freq).all()
            or np.any(np.diff(times) < 0) or np.any(np.diff(freq) <= 0)):
        raise ValueError("Viewer axes must be finite and ordered")

    cols, seconds = _centres(times, _MAX_TIMES)
    rows, hz = _centres(freq, _MAX_BINS)
    shape = (len(rows), len(cols))
    obs, rec, err = (np.zeros(shape, dtype=np.float32) for _ in range(3))
    act = np.zeros((88, len(cols)), dtype=np.float32)

    # Pool in chunks so there is no extra full-sized copy of a long recording.
    # Subtract before pooling. The largest absolute residual keeps its sign.
    step = max(1, int(1_000_000 / max(88, len(freq)) * len(cols) / max(1, len(times))))
    for i in range(0, len(cols), step):
        j = min(i + step, len(cols))
        cut = slice(cols[i], cols[j] if j < len(cols) else len(times))
        rel = cols[i:j] - cols[i]

        def clean(matrix):
            part = np.array(matrix[:, cut], dtype=np.float32, copy=True)
            np.nan_to_num(part, copy=False, posinf=0, neginf=0)
            return np.maximum(part, 0, out=part)

        def peak(part, op=np.maximum):
            if len(rows) < len(freq):
                part = op.reduceat(part, rows, axis=0)
            return op.reduceat(part, rel, axis=1) if len(cols) < len(times) else part

        a, b = clean(src), clean(fit)
        obs[:, i:j], rec[:, i:j] = peak(a), peak(b)
        a -= b
        lo, hi = peak(a, np.minimum), peak(a)
        err[:, i:j] = np.where(hi >= -lo, hi, lo)
        act[:, i:j] = np.maximum.reduceat(clean(keys), rel, axis=1)

    ref = max(obs.max(initial=0), rec.max(initial=0)) or 1

    def level(x):
        # -60 to 0 dB, common reference for all three spectral panels.
        return 1 + np.log10(np.maximum(np.abs(x) / ref, 0.001)) / 3

    def encode(x):
        return base64.b64encode(np.rint(x).astype(np.uint8)).decode("ascii")

    return dict(times=seconds, hz=hz, frames=len(times), bins=len(freq),
                spectrum=encode(255 * level(obs)),
                reconstruction=encode(255 * level(rec)),
                residual=encode(128 + 127 * np.sign(err) * level(err)),
                activation=encode(255 * np.sqrt(act / (act.max(initial=0) or 1))),
                silent=not obs.any())


def write_viewer(result, path, title="Piano"):
    """Write a self-contained UTF-8 report. No sound or external assets are embedded."""
    data = _spectral_data(result)
    data["duration"] = max(0.0, float(result["duration"]))
    data["notes"] = sorted(
        ([float(n["start"]), float(n["end"]), int(n["pitch"]), int(n["velocity"]),
          float(n["confidence"])] for n in result["notes"])
    )
    data["pedals"] = sorted([float(p["start"]), float(p["end"])] for p in result["pedals"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        out.write(_HTML.replace("__TITLE__", escape(str(title))))
        # Only numeric values, fixed keys and base64 strings reach this block.
        json.dump(data, out, allow_nan=False, separators=(",", ":"))
        out.write(_SCRIPT)
    return path


_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>__TITLE__ · 钢琴转录分析</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--bg:#0b111a;--line:#273140;--text:#eef4ff;--muted:#a0b1c6;
 --a:#68e4cd;--axis:58px;--mono:Consolas,ui-monospace,monospace}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1630px;margin:auto;padding:0 3vw 30px}
header,.flex,.legend,nav,.brand{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.flex{justify-content:space-between}
header{padding:24px 0 15px}header>div{min-width:0}
.brand{color:var(--a);font-size:12px;letter-spacing:1.7px;font-weight:650;gap:9px}
.mark{display:flex;gap:3px;align-items:center}.mark i{width:3px;background:currentColor;border-radius:4px;height:10px}
.mark i:nth-child(2){height:20px}.mark i:nth-child(3){height:15px}
h1{font-size:clamp(20px,2vw,28px);line-height:1.3;overflow-wrap:anywhere;margin:8px 0 0}
small,footer,.legend,.stats{font-size:12px;color:var(--muted)}
.stats{display:flex;gap:22px}.stats b{display:block;font:20px var(--mono);color:var(--text)}
nav{position:sticky;top:0;z-index:3;padding:10px 0;background:var(--bg);border-block:1px solid var(--line)}
button{font:inherit;background:#1b2839;border:1px solid #344258;color:var(--text);border-radius:6px;min-width:34px;
 min-height:32px;cursor:pointer;padding:4px 10px}button:hover,button:focus-visible{color:var(--a);border-color:var(--a)}
nav div{display:flex;gap:5px}output{color:var(--a);font:13px var(--mono);white-space:nowrap}
input{min-width:85px;flex:1;accent-color:var(--a);cursor:pointer}
#charts{position:relative;margin-top:14px}
section{border:1px solid var(--line);border-radius:11px;background:#111b29;margin-bottom:14px;padding:0 14px 8px 0}
.flex{margin:11px 0 8px 14px;gap:4px}
h2{margin:0;font-weight:600;font-size:14px}h2 em{font:12px var(--mono);color:var(--a);margin-right:9px}
.legend{gap:6px}.legend i{width:68px;height:7px;border-radius:2px}.legend span{margin-left:9px}
canvas{width:100%;display:block;touch-action:pan-y;cursor:crosshair;user-select:none}
canvas+canvas{margin-top:4px}
#spectrum,#reconstruction,#residual{height:clamp(96px,13vh,190px)}
#activation{height:clamp(130px,16vh,195px)}#roll{height:clamp(220px,29vh,390px)}
#velocity{height:58px}#pedal{height:26px}.axis{height:21px}
#cursor{position:absolute;top:0;bottom:0;pointer-events:none;background:#fcffffa6;width:1px}
#tip{position:fixed;z-index:5;pointer-events:none;white-space:pre-line;font-size:12px;background:#152234f7;
 border:1px solid #4b607b;padding:9px 13px;border-radius:7px;line-height:1.75;box-shadow:0 4px 22px #0007}
footer{line-height:1.9}#empty{color:#ffca91;padding-top:12px}
@media(max-width:670px){
 :root{--axis:45px}main{padding-inline:10px}header{padding:16px 2px 10px}
 .stats{gap:14px}.stats b{font-size:16px;display:inline;margin-right:5px}
 nav{gap:7px;justify-content:space-between}nav input{flex-basis:100%;order:3;margin:0}
 output{font-size:12px}button{padding-inline:7px}section{padding-right:6px}
 .flex{margin-left:9px}.legend{font-size:11px}.legend i{width:43px}.legend span{margin-left:4px}
}
</style></head><body>
<main>
<header><div><div class="brand"><span class="mark"><i></i><i></i><i></i><i></i></span>
AUTOTRANSCRIBER 2.0　/　钢琴转录</div><h1>__TITLE__</h1></div>
<div class="stats"><div><b id="duration"></b>时长</div><div><b id="count"></b>音符</div>
<div><b id="holds"></b>延音踏板区间</div></div></header>
<nav aria-label="时间范围">
<output id="window"></output><input id="pan" type="range" min="0" max="10000" value="0" aria-label="平移时间窗口">
<div><button id="out" aria-label="缩小">−</button><button id="in" aria-label="放大">＋</button>
<button id="detail">10 秒</button><button id="fit">全曲</button></div></nav>
<div id="empty" hidden></div>
<div id="charts">
<section>
<div class="flex"><h2><em>01</em>原始频谱</h2><div class="legend">−60 <i id="power"></i> 0 dB　原始与重建共用色阶</div></div>
<canvas id="spectrum" aria-label="原始对数频谱"></canvas>
<div class="flex"><h2><em>02</em>重建频谱</h2><small>频率 · Hz</small></div>
<canvas id="reconstruction" aria-label="模型重建频谱"></canvas>
<div class="flex"><h2><em>03</em>残差 <small>原始 − 重建</small></h2>
<div class="legend">重建过强 − <i id="diff"></i> ＋ 重建不足</div></div>
<canvas id="residual" aria-label="带正负号的残差谱"></canvas><canvas id="axis1" class="axis" aria-label="时间"></canvas>
</section>
<section>
<div class="flex"><h2><em>04</em>琴键激活</h2><div class="legend">0 <i id="key"></i> 100%　相对峰值</div></div>
<canvas id="activation" aria-label="88 键激活矩阵"></canvas>
<div class="flex"><h2><em>05</em>钢琴卷帘</h2><div class="legend">置信度　低 <i id="conf"></i> 高</div></div>
<canvas id="roll" aria-label="钢琴卷帘图"></canvas>
<canvas id="velocity" aria-label="音符力度"></canvas><canvas id="pedal" aria-label="延音踏板"></canvas>
<canvas id="axis2" class="axis" aria-label="时间"></canvas>
</section>
<div id="cursor" hidden></div><div id="tip" hidden></div></div>
<footer>悬停或轻触查看数值，横向拖动平移。按住 Shift 滚动可围绕指针缩放，双击恢复全曲。<br>
频谱以原始和重建的共同峰值为 0 dB。残差颜色表示方向，亮度表示差值的绝对大小。缩小时每列显示峰值，悬停数值取最近一帧。
踏板亮条表示踩下，力度范围为 1–127。<br><span id="sampling"></span></footer>
<noscript>请启用 JavaScript 以在本地查看图表。</noscript></main>
<script type="application/json" id="data">"""


_SCRIPT = r"""</script><script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('data').textContent);
$('data').remove();
const {times,hz,notes,pedals,duration}=d, T=times.length;
const panels=['spectrum','reconstruction','residual','axis1','activation','roll','velocity','pedal','axis2'];
const heat=['spectrum','reconstruction','residual','activation'];
for(const id of heat) d[id]=Uint8Array.from(atob(d[id]),c=>c.charCodeAt(0));
const clamp=(n,a,b)=>Math.min(Math.max(n,a),b);
function clock(s,precision=2){
  const units=10**precision, ticks=Math.round(Math.max(0,s)*units);
  return Math.floor(ticks/units/60)+':'+((ticks%(60*units))/units).toFixed(precision).padStart(precision?3+precision:2,'0');
}
const pitch=n=>['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][n%12]+(Math.floor(n/12)-1);
$('duration').textContent=clock(duration,1);
$('count').textContent=notes.length.toLocaleString();
$('holds').textContent=pedals.length.toLocaleString();
if(!notes.length){
  $('empty').hidden=false;
  $('empty').textContent=d.silent?'未检测到有效频谱，暂无音符。':'未检测到音符，可检查原始频谱与残差。';
}
$('sampling').textContent='分析帧 '+d.frames+' · 频率点 '+d.bins+
  (T<d.frames||hz.length<d.bins?'　热图已按峰值汇总至 '+T+' 帧、'+hz.length+' 个频带，音符与踏板保留原始时间。':'');

const dark='#0a111d', mint='#68e4cd';
function palette(id,stops){
  $(id).style.background='linear-gradient(90deg,'+stops.join(',')+')';
  const rgb=stops.map(h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)));
  return Array.from({length:256},(_,i)=>{
    const x=i/255*(rgb.length-1), n=Math.min(Math.floor(x),rgb.length-2);
    return rgb[n].map((v,j)=>Math.round(v+(rgb[n+1][j]-v)*(x-n)));
  });
}
const power=palette('power',[dark,'#243367','#4866bc','#4ec8cf','#fff1b6']);
const diff=palette('diff',['#82cdff','#365cb0',dark,'#b35537','#ffdb8a']);
diff[128]=power[0];
const colors={spectrum:power,reconstruction:power,residual:diff,
  activation:palette('key',[dark,'#194060','#219488','#abffcd'])};
const conf=palette('conf',['#ff9466','#c9c7ef',mint]).map(v=>'rgb('+v.join(',')+')');
const end=duration||1;
if(!duration)for(const id of ['in','out','detail','fit'])$(id).disabled=true;
let start=0,span=end,margin,width,scheduled=false;
const toX=t=>margin+(t-start)/span*width;
const timeAt=x=>start+clamp((x-margin)/width,0,1)*span;
function lower(t){
  let a=0,b=T;
  while(a<b){ const m=(a+b)>>1; if(times[m]<t)a=m+1;else b=m; }
  return a;
}
function nearest(t){
  const i=lower(t);
  return i===T||(i>0 && t-times[i-1]<times[i]-t)?i-1:i;
}
// Each visible pixel collects the strongest frame in its interval. At high
// zoom, sample the closest analysis frame using its actual timestamp.
function columns(){
  const ranges=[];
  for(let i=0;i<width;i++){
    const a=lower(timeAt(margin+i)), b=lower(timeAt(margin+i+1));
    const k=nearest(timeAt(margin+i+.5));
    ranges.push(b>a?[a,b]:[k,k+1]);
  }
  if(T && start+span>=end)ranges[width-1][1]=T;
  return ranges;
}
const raster=document.createElement('canvas');
const magnitude=Uint8Array.from({length:256},(_,i)=>Math.abs(i-128));
function image(ctx,id,h,ranges){
  const rows=id==='activation'?88:hz.length;
  if(!T||!rows)return;
  raster.width=width;raster.height=rows;
  const g=raster.getContext('2d'), img=g.createImageData(width,rows);
  const a=d[id], mid=id==='residual'?128:0, lut=colors[id];
  let p=0;
  for(let y=rows-1;y>=0;y--){
    const row=y*T;
    for(let x=0;x<width;x++){
      const range=ranges[x];
      let value=a[row+range[0]];
      for(let j=range[0]+1;j<range[1];j++){
        const v=a[row+j];
        if(mid ? magnitude[v]>magnitude[value] : v>value)value=v;
      }
      const rgb=lut[value];
      img.data[p++]=rgb[0]; img.data[p++]=rgb[1]; img.data[p++]=rgb[2]; img.data[p++]=255;
    }
  }
  g.putImageData(img,0,0);
  ctx.drawImage(raster,margin,0,width,h);
}
function ticks(){
  if(!duration)return [[margin,'0:00']];
  const raw=span*90/width, base=10**Math.floor(Math.log10(raw));
  const step=base*[1,2,5,10].find(x=>x*base>=raw);
  const result=[];
  for(let i=Math.ceil(start/step);i*step<=start+span;i++){
    result.push([Math.floor(toX(i*step)),clock(i*step,step>=1?0:step>=.1?1:2)]);
  }
  return result;
}
function draw(id,ranges,grid,visible){
  const c=$(id), h=c.clientHeight, ratio=Math.min(2,window.devicePixelRatio||1);
  c.width=Math.round(c.clientWidth*ratio); c.height=Math.round(h*ratio);
  const g=c.getContext('2d');
  g.scale(ratio,ratio); g.font='11px Consolas,monospace'; g.textBaseline='middle';
  g.fillStyle='#a0b1c6'; g.textAlign='right';
  function label(s,y){g.fillText(s,margin-8,clamp(y,7,h-7))}
  if(id.startsWith('axis')){
    label('时间',h/2);
    g.textAlign='left';
    for(const [x,t] of grid)g.fillText(t,Math.min(x,margin+width-g.measureText(t).width),h/2);
    return;
  }
  const keyH=h/88;
  if(id==='roll'||id==='activation'){
    for(let m=24;m<=108;m+=12)label(pitch(m),(108.5-m)*keyH);
  }else if(id==='pedal')label('踏板',h/2);
  else if(id==='velocity')label('力度',h/2);
  else if(hz.length){
    const n=Math.min(4,hz.length);
    for(let i=0;i<n;i++){
      const k=Math.round(i*(hz.length-1)/Math.max(1,n-1));
      label(hz[k]>=1000?+(hz[k]/1000).toFixed(1)+'k':Math.round(hz[k]),h*(1-(k+.5)/hz.length));
    }
  }
  g.beginPath();g.rect(margin,0,width,h);g.clip();
  g.fillStyle=dark;g.fillRect(margin,0,width,h);
  if(heat.includes(id))image(g,id,h,ranges);
  if(id==='roll'||id==='activation'){
    for(let m=21;m<=108;m++){
      const y=(108-m)*keyH;
      if(id==='roll'&&![1,3,6,8,10].includes(m%12)){
        g.fillStyle='#131f30';g.fillRect(margin,y,width,keyH);
      }
      if(m%12===0){g.fillStyle='#cadfff22';g.fillRect(margin,y+keyH-1,width,1)}
    }
  }
  g.fillStyle='#d0e5ff20';
  for(const [x] of grid)g.fillRect(x,0,1,h);
  if(id==='roll'||id==='velocity'){
    for(const [a,b,m,v,q] of visible){
      const x=toX(a);
      if(id==='roll'){
        g.fillStyle=conf[clamp(Math.round(q*255),0,255)];
        g.fillRect(x,(108-m)*keyH,Math.max(1,toX(b)-x-.6),Math.max(1.5,keyH-.4));
      }else{
        g.fillStyle='#ffc07acc';
        g.fillRect(x,h,clamp(width/span*.012,1.3,5),-h*v/127);
      }
    }
  }
  if(id==='pedal'){
    g.fillStyle='#9a99ee';
    for(const [a,b] of pedals)if(b>=start&&a<=start+span)g.fillRect(toX(a),6,Math.max(1,toX(b)-toX(a)),h-12);
  }
}
function redraw(){
  scheduled=false;
  margin=parseInt(getComputedStyle(document.documentElement).getPropertyValue('--axis'));
  width=Math.max(1,$('roll').clientWidth-margin);
  const ranges=columns(), grid=ticks(), visible=notes.filter(n=>n[1]>=start&&n[0]<=start+span);
  panels.forEach(id=>draw(id,ranges,grid,visible));
  $('window').textContent=clock(start)+' – '+clock(Math.min(duration,start+span));
  $('pan').disabled=span>=end;
  $('pan').value=span<end?start/(end-span)*10000:0;
}
const tip=$('tip'),cursor=$('cursor');
function hide(){tip.hidden=cursor.hidden=true}
function move(t,size=span){
  hide();
  span=duration?clamp(size,Math.min(end,.2),end):end;
  start=clamp(t,0,end-span);
  if(!scheduled){scheduled=true;requestAnimationFrame(redraw)}
}
function zoom(size,ratio=.5){
  const next=clamp(size,Math.min(end,.2),end);
  move(start+(span-next)*ratio,next);
}
$('in').onclick=()=>zoom(span/2);
$('out').onclick=()=>zoom(span*2);
$('detail').onclick=()=>zoom(10);
$('fit').onclick=()=>move(0,end);
$('pan').oninput=e=>move((end-span)*e.target.value/10000);
function inspect(e){
  const box=e.currentTarget.getBoundingClientRect(), x=e.clientX-box.left;
  if(x<margin||!duration){ hide();return }
  const t=timeAt(x), j=nearest(t), id=e.currentTarget.id;
  const y=clamp(1-(e.clientY-box.top)/box.height,0,.999999);
  let lines=[clock(t,3)];
  if(T && hz.length && heat.slice(0,3).includes(id)){
    const row=Math.floor(y*hz.length), k=row*T+j;
    const db=v=>v?(60*(v-1)).toFixed(1)+' dB':'≤ −60 dB';
    const r=d.residual[k]-128;
    lines.push('约 '+hz[row].toFixed(1)+' Hz · '+clock(times[j],3),
      '原始 '+db(d.spectrum[k]/255)+'　重建 '+db(d.reconstruction[k]/255),
      '残差 '+(r?(r>0?'重建不足':'重建过强')+' · '+db(Math.abs(r)/127):'接近 0'));
  }
  if(id==='roll'||id==='activation'||id==='velocity'){
    const m=21+Math.floor(y*88), vel=id==='velocity';
    if(!vel)lines.push(pitch(m)+' · MIDI '+m+(T?'　激活 '+Math.round(100*(d.activation[(m-21)*T+j]/255)**2)+'%':''));
    let nearby=notes.filter(n=>vel?Math.abs(n[0]-t)<span*5/width:n[2]===m&&n[0]<=t&&t<=n[1]);
    if(vel)nearby.sort((a,b)=>Math.abs(a[0]-t)-Math.abs(b[0]-t));
    for(const [a,b,key,v,q] of nearby.slice(0,4)){
      lines.push(pitch(key)+'　力度 '+v+'　置信度 '+Math.round(q*100)+'%',clock(a,3)+' – '+clock(b,3));
    }
  }
  const hold=pedals.find(p=>p[0]<=t&&t<p[1]);
  lines.push(hold?'踏板踩下　'+clock(hold[0])+' – '+clock(hold[1]):'踏板抬起');
  tip.textContent=lines.join('\n');
  tip.hidden=cursor.hidden=false;
  cursor.style.left=(e.clientX-$('charts').getBoundingClientRect().left)+'px';
  tip.style.left=Math.max(4,e.clientX+tip.offsetWidth+20>innerWidth?e.clientX-tip.offsetWidth-12:e.clientX+12)+'px';
  tip.style.top=clamp(e.clientY+14,5,innerHeight-tip.offsetHeight-5)+'px';
}
let drag=null;
for(const id of panels){
  const c=$(id);
  c.ondblclick=()=>move(0,end);
  c.onpointerdown=e=>{
    drag=[e.clientX,start];c.setPointerCapture(e.pointerId);inspect(e);
  };
  c.onpointermove=e=>{
    if(drag&&Math.abs(e.clientX-drag[0])>2)move(drag[1]+(drag[0]-e.clientX)*span/width);
    else inspect(e);
  };
  c.onpointerup=()=>{drag=null};
  c.onpointercancel=()=>{drag=null;hide()};
  c.onpointerleave=e=>{if(e.pointerType!=='touch')hide()};
  c.addEventListener('wheel',e=>{
    if(!e.shiftKey)return;
    e.preventDefault();
    zoom(span*((e.deltaY||e.deltaX)>0?1.25:.8),clamp((e.offsetX-margin)/width,0,1));
  },{passive:false});
}
window.addEventListener('scroll',hide);
window.addEventListener('resize',()=>move(start));
redraw();
</script></body></html>
"""
