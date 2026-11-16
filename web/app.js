'use strict';
const $ = id => document.getElementById(id);
const physics = ['width','height','thickness','young','poisson','density','gravity','fx','fy','fz','nx','ny','nz'];
let result = null, busy = false, revision = 0, source = {type:'none'}, corners = [];
let image = null, selectedImage = null, mediaURL = null, mediaGeneration = 0, imageSelection = 0;
let yaw = -.55, pitch = .22, zoom = 1, drag = null;
const scene = $('scene'), ctx = scene.getContext('2d'), photo = $('photo'), pc = photo.getContext('2d');
const fmt = (n, digits=4) => Number(n).toLocaleString('tr-TR',{maximumSignificantDigits:digits});
const exportsIds = ['exportJSON','exportCSV','exportPNG','report'];

function status(text, error=false) { $('status').textContent=text; $('status').classList.toggle('error',error); }
function invalidate() {
  revision++; result=null;
  for(const id of exportsIds) $(id).disabled=true;
  $('maxU').textContent=$('maxS').textContent=$('meshCount').textContent='—';
  $('checks').textContent='Girdiler değişti. Güncel sonuç için analizi çalıştırın.';
  $('viewTitle').textContent='Geometri ön izlemesi';
  $('legendMin').textContent='0'; $('legendMax').textContent='Analiz bekleniyor';
  status('Girdiler hazır · sonuç için analizi çalıştırın.'); draw();
}
function params() {
  for(const id of physics.filter(x=>x!=='gravity')) {
    if(!$(id).value.trim() || !$(id).checkValidity()) throw Error(`${id}: geçerli bir değer girin.`);
  }
  return {width:+$('width').value,height:+$('height').value,thickness:+$('thickness').value,
    young:+$('young').value*1e6,poisson:+$('poisson').value,density:+$('density').value,
    force:[$('fx'),$('fy'),$('fz')].map(e=>+e.value*1000),gravity:$('gravity').checked,
    nx:+$('nx').value,ny:+$('ny').value,nz:+$('nz').value};
}
function setImage(url, metadata={}) {
  const generation=mediaGeneration, selection=++imageSelection, im=new Image();
  im.onload=()=> {
    if(generation!==mediaGeneration || selection!==imageSelection) return;
    image=im; selectedImage=url; corners=[]; source={...metadata}; invalidate(); drawPhoto();
  };
  im.onerror=()=>{if(generation===mediaGeneration && selection===imageSelection)status('Görüntü açılamadı.',true);}; im.src=url;
}
function drawPhoto() {
  const w=photo.width,h=photo.height;
  pc.fillStyle='#10191c'; pc.fillRect(0,0,w,h);
  if(image) {
    const s=Math.min(w/image.width,h/image.height);
    pc.drawImage(image,(w-image.width*s)/2,(h-image.height*s)/2,image.width*s,image.height*s);
  } else {
    pc.fillStyle='#9bb0b3'; pc.textAlign='center';pc.font='20px system-ui';
    pc.fillText('Bir video / fotoğraf seçin',w/2,h/2-10);
    pc.font='15px system-ui';pc.fillText('veya örnek duvarı yükleyin',w/2,h/2+22);
  }
  if(corners.length) {
    pc.beginPath();pc.moveTo(corners[0][0]*w,corners[0][1]*h);
    for(const p of corners.slice(1))pc.lineTo(p[0]*w,p[1]*h);
    if(corners.length===4)pc.closePath();
    pc.strokeStyle='#bcf179';pc.lineWidth=3;pc.stroke();
    corners.forEach((p,i)=>{pc.beginPath();pc.arc(p[0]*w,p[1]*h,9,0,2*Math.PI);pc.fillStyle='#bcf179';pc.fill();pc.fillStyle='#101719';pc.font='bold 12px system-ui';pc.textAlign='center';pc.fillText(i+1,p[0]*w,p[1]*h+4);});
  }
  $('photoStatus').textContent=image ? `${corners.length}/4 köşe · Sol üstten başlayıp çevre boyunca tıklayın. Ölçüleri ayrıca girin.` : 'Görüntü olmadan da ölçülü örnek modelle analiz yapabilirsiniz.';
}
photo.addEventListener('click',e=>{
  if(!image)return;
  if(corners.length===4)corners=[];
  const r=photo.getBoundingClientRect();corners.push([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]);
  invalidate();drawPhoto();
});
$('clearCorners').onclick=()=>{corners=[];invalidate();drawPhoto();};

function once(target, event, timeout=15000) {
  return new Promise((resolve,reject)=>{
    let timer;
    const done=()=>{clean();resolve();}, fail=()=>{clean();reject(Error('Medya okunamadı; MP4 (H.264) veya WebM deneyin.'));};
    const clean=()=>{clearTimeout(timer);target.removeEventListener(event,done);target.removeEventListener('error',fail);};
    target.addEventListener(event,done,{once:true});target.addEventListener('error',fail,{once:true});
    timer=setTimeout(()=>{clean();reject(Error('Medya işlemi zaman aşımına uğradı.'));},timeout);
  });
}
function videoFrame(video) {
  if(video.readyState<2 || !video.videoWidth)throw Error('Video karesi henüz hazır değil.');
  const c=document.createElement('canvas'),s=Math.min(1,960/video.videoWidth,540/video.videoHeight);
  c.width=Math.round(video.videoWidth*s);c.height=Math.round(video.videoHeight*s);
  c.getContext('2d').drawImage(video,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.82);
}
$('media').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  const generation=++mediaGeneration;
  $('frames').disabled=false;$('thumbs').replaceChildren();
  $('video').pause();$('video').removeAttribute('src');$('video').load();
  if(mediaURL)URL.revokeObjectURL(mediaURL);
  image=null;selectedImage=null;corners=[];source={type:'none'};invalidate();drawPhoto();
  $('video').hidden=true;$('videoTools').hidden=true;
  if(file.size>500*1024*1024){status('Dosya sınırı 500 MB.',true);return;}
  mediaURL=URL.createObjectURL(file);
  try {
    if(file.type.startsWith('image/')) {
      const img=new Image(),ready=once(img,'load');img.src=mediaURL;await ready;
      if(generation!==mediaGeneration)return;
      const c=document.createElement('canvas'),scale=Math.min(1,1280/img.width,960/img.height);
      c.width=Math.round(img.width*scale);c.height=Math.round(img.height*scale);
      c.getContext('2d').drawImage(img,0,0,c.width,c.height);
      setImage(c.toDataURL('image/jpeg',.85),{type:'image',name:file.name});
    } else if(file.type.startsWith('video/')) {
      const v=$('video'),ready=once(v,'loadeddata');v.src=mediaURL;v.load();await ready;
      if(generation!==mediaGeneration)return;
      if(!Number.isFinite(v.duration)||v.duration>120)throw Error('En fazla 120 saniyelik video seçin.');
      v.hidden=false;$('videoTools').hidden=false;
      source={type:'video',name:file.name,duration:v.duration};
      setImage(videoFrame(v),{...source,time:v.currentTime});
    } else throw Error('Video veya fotoğraf seçin.');
  }catch(err){if(generation===mediaGeneration)status(err.message,true);}
};
$('capture').onclick=()=>{
  try{setImage(videoFrame($('video')),{...source,type:'video',time:$('video').currentTime});}
  catch(err){status(err.message,true);}
};
$('frames').onclick=async()=>{
  if(!mediaURL)return;
  const generation=mediaGeneration,v=document.createElement('video');v.muted=true;v.preload='auto';
  $('frames').disabled=true;$('thumbs').replaceChildren();
  try{
    const ready=once(v,'loadeddata');v.src=mediaURL;v.load();await ready;
    for(let i=0;i<12;i++){
      if(generation!==mediaGeneration)return;
      const t=(i+.25)/12*v.duration;
      if(Math.abs(v.currentTime-t)>.001){const seek=once(v,'seeked');v.currentTime=t;await seek;}
      if(generation!==mediaGeneration)return;
      const url=videoFrame(v),btn=document.createElement('button'),img=document.createElement('img');
      img.src=url;img.alt=`${t.toFixed(1)} saniye`;btn.title=img.alt;btn.append(img);
      btn.onclick=()=>{document.querySelectorAll('.thumbs button').forEach(b=>b.classList.remove('selected'));btn.classList.add('selected');setImage(url,{...source,type:'video',time:t});};
      $('thumbs').append(btn);status(`Kareler çıkarılıyor · ${i+1}/12`);
    }
    status('12 kare hazır · bir kare seçin ve köşeleri işaretleyin.');
  }catch(err){if(generation===mediaGeneration)status(err.message,true);}
  finally{v.removeAttribute('src');v.load();if(generation===mediaGeneration)$('frames').disabled=false;}
};

function demo() {
  ++mediaGeneration;
  $('video').pause();$('video').hidden=true;$('videoTools').hidden=true;$('thumbs').replaceChildren();
  if(mediaURL){URL.revokeObjectURL(mediaURL);mediaURL=null;}
  const vals={width:3,height:3,thickness:.2,young:30000,poisson:.2,density:2400,fx:10,fy:0,fz:0,nx:8,ny:12,nz:2};
  for(const [k,v]of Object.entries(vals))$(k).value=v;
  $('gravity').checked=false;$('material').value='concrete';
  const c=document.createElement('canvas');c.width=960;c.height=600;const g=c.getContext('2d');
  g.fillStyle='#9aa4a0';g.fillRect(0,0,960,600);g.fillStyle='#c3c6b9';g.fillRect(160,70,640,460);
  g.strokeStyle='#a6ae9f';g.lineWidth=2;
  for(let y=70;y<530;y+=46){g.beginPath();g.moveTo(160,y);g.lineTo(800,y);g.stroke();}
  g.fillStyle='#34443d';g.font='20px system-ui';g.fillText('ÖRNEK DUVAR · TEMSİLİ ÇİZİM',275,310);
  g.font='15px system-ui';g.fillText('Gerçek bina fotoğrafı değildir · 3 m × 3 m',305,340);
  setImage(c.toDataURL('image/png'),{type:'demo',name:'Temsili duvar çizimi'});
}
$('demo').onclick=demo;
$('material').onchange=()=>{
  const p={concrete:[30000,.2,2400],steel:[200000,.3,7850]}[$('material').value];
  if(p)['young','poisson','density'].forEach((id,i)=>$(id).value=p[i]);invalidate();
};
physics.forEach(id=>$(id).addEventListener('input',()=>{if(['young','poisson','density'].includes(id))$('material').value='custom';invalidate();}));

$('solve').onclick=async()=>{
  if(busy)return;
  let p;try{p=params();}catch(err){status(err.message,true);return;}
  invalidate();const ticket=revision;busy=true;$('solve').disabled=true;
  status('3B tetra ağ oluşturuluyor ve Ku=f çözülüyor…');
  try{
    const response=await fetch('/api/solve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});
    const r=await response.json();if(!response.ok)throw Error(r.error||'Analiz başarısız.');
    if(ticket!==revision){status('Hesap sırasında girdiler değişti; sonucu güncel girdilerle tekrar hesaplayın.');return;}
    result=r;
    $('viewTitle').textContent='Doğrusal elastik analiz';
    $('maxU').textContent=fmt(r.max_displacement_m*1000)+' mm';
    $('maxS').textContent=fmt(r.max_von_mises_Pa/1e6)+' MPa';
    $('meshCount').textContent=`${r.node_count} / ${r.element_count}`;
    const info=[['Çözüm süresi',fmt(r.elapsed_seconds)+' s'],['Hacim',fmt(r.volume_m3)+' m³'],
      ['Uygulanan kuvvet · N',r.applied_force.map(v=>fmt(v)).join(' / ')],
      ['Mesnet tepkisi · N',r.reaction_force.map(v=>fmt(v)).join(' / ')],
      ['Bağıl kuvvet dengesi',r.force_balance_relative.toExponential(2)],
      ['Serbest DOF artık',r.free_residual_relative.toExponential(2)],
      ['Moment dengesi · N·m',r.moment_balance_absolute_Nm.toExponential(2)]];
    const dl=document.createElement('dl');info.forEach(([a,b])=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=a;dd.textContent=b;dl.append(dt,dd);});$('checks').replaceChildren(dl);
    $('warnings').textContent=r.notes.join(' ');
    for(const id of exportsIds)$(id).disabled=false;
    $('amplify').value=r.max_displacement_m>0 ? Math.min(1e8,Math.round(.08*Math.max(p.width,p.height)/r.max_displacement_m)) : 0;
    status('Analiz tamamlandı · girdiler ve sonuçlar dışa aktarılabilir.');draw();
  }catch(err){status(err.message,true);}
  finally{busy=false;$('solve').disabled=false;}
};

function preview() {
  const w=Math.max(.001,+$('width').value||3),h=Math.max(.001,+$('height').value||3),t=Math.max(.001,+$('thickness').value||.2);
  return {nodes:[[0,0,0],[w,0,0],[w,h,0],[0,h,0],[0,0,t],[w,0,t],[w,h,t],[0,h,t]],
    surface_triangles:[[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,2,6],[3,6,7],[0,3,7],[0,7,4],[1,2,6],[1,6,5]],inputs:{width:w,height:h,thickness:t}};
}
function color(t) {
  const stops=[[62,102,245],[40,203,222],[129,227,109],[255,227,99],[243,84,80]];
  const f=Math.max(0,Math.min(1,t))*4,i=Math.min(3,Math.floor(f)),a=f-i;
  return `rgb(${stops[i].map((v,j)=>Math.round(v*(1-a)+stops[i+1][j]*a)).join(',')})`;
}
function draw() {
  const bounds=scene.getBoundingClientRect(),w=bounds.width,h=bounds.height,dpr=window.devicePixelRatio||1;
  if(!w||!h)return;
  if(scene.width!==Math.round(w*dpr)||scene.height!==Math.round(h*dpr)){scene.width=Math.round(w*dpr);scene.height=Math.round(h*dpr);}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const r=result||preview(),p=r.inputs,scale=Math.min(w,h)*.65/Math.max(p.width,p.height,p.thickness)*zoom;
  const project=point=>{
    const [x,y,z]=point.map((v,i)=>v-[p.width/2,p.height/2,p.thickness/2][i]);
    const xx=x*Math.cos(yaw)+z*Math.sin(yaw),zz=-x*Math.sin(yaw)+z*Math.cos(yaw);
    const yy=y*Math.cos(pitch)-zz*Math.sin(pitch),depth=y*Math.sin(pitch)+zz*Math.cos(pitch);
    return [w/2+xx*scale,h*.51-yy*scale,depth];
  };
  const amp=Math.max(0,Math.min(1e8,+$('amplify').value||0));
  const points=r.nodes.map((v,i)=>project(v.map((x,j)=>x+(result?result.displacement[i][j]*amp:0))));
  const stress=$('field').value==='stress',values=result?(stress?r.von_mises_nodal:r.displacement_magnitude):null;
  let max=0;if(values)for(const v of values)max=Math.max(max,v);
  if(result){$('legendMin').textContent='0';$('legendMax').textContent=fmt(max/(stress?1e6:.001))+(stress?' MPa':' mm');}
  const faces=r.surface_triangles.map(f=>({f,z:f.reduce((a,i)=>a+points[i][2],0)/3})).sort((a,b)=>a.z-b.z);
  for(const {f}of faces){
    const pts=f.map(i=>points[i]);ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);ctx.lineTo(pts[1][0],pts[1][1]);ctx.lineTo(pts[2][0],pts[2][1]);ctx.closePath();
    ctx.fillStyle=values?color(max?f.reduce((a,i)=>a+values[i],0)/(3*max):0):'#718d79';ctx.fill();
    if($('wire').checked){ctx.strokeStyle=result?'rgba(10,22,29,.34)':'#b6ceaa';ctx.lineWidth=.5;ctx.stroke();}
  }
  ctx.font='11px system-ui';ctx.textAlign='left';ctx.fillStyle='#9bb0b3';
  ctx.fillText(result?`${r.element_count} tetra4 · deformasyon ×${amp}`:'Ölçülerden oluşturulan dikdörtgen katı',14,25);
  ctx.fillText(result?'Alt yüzey sabit · yük üst yüzeyde':'Analiz henüz çalıştırılmadı',14,h-18);
  const origin=project([0,0,0]);
  for(const [axis,pos,c]of [['X',[p.width*.3,0,0],'#ffb478'],['Y',[0,p.height*.3,0],'#bcf179'],['Z',[0,0,Math.max(p.thickness,p.width*.18)],'#8eb2ff']]){
    const end=project(pos);ctx.beginPath();ctx.moveTo(origin[0],origin[1]);ctx.lineTo(end[0],end[1]);ctx.strokeStyle=c;ctx.lineWidth=2;ctx.stroke();ctx.fillStyle=c;ctx.fillText(axis,end[0]+5,end[1]-5);
  }
}
scene.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];scene.setPointerCapture(e.pointerId);});
scene.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw();});
for(const event of ['pointerup','pointercancel','lostpointercapture'])scene.addEventListener(event,()=>drag=null);
scene.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.3,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
$('resetView').onclick=()=>{yaw=-.55;pitch=.22;zoom=1;draw();};
for(const id of ['wire','field','amplify'])$(id).addEventListener('input',draw);
new ResizeObserver(draw).observe(scene);

function download(name, content, type) {
  const url=URL.createObjectURL(new Blob([content],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function projectData(){return {application:'VideoFEM 0.1',source:{...source,corners_normalized:corners,image_data_url:selectedImage},result};}
$('exportJSON').onclick=()=>{if(result)download('videofem-project.json',JSON.stringify(projectData(),null,2),'application/json');};
$('exportCSV').onclick=()=>{
  if(!result)return;
  const rows=['node,x_m,y_m,z_m,ux_m,uy_m,uz_m,u_m,von_mises_averaged_Pa'];
  result.nodes.forEach((n,i)=>rows.push([i,...n,...result.displacement[i],result.displacement_magnitude[i],result.von_mises_nodal[i]].join(',')));
  download('videofem-nodes.csv',rows.join('\n'),'text/csv;charset=utf-8');
};
$('exportPNG').onclick=()=>{
  if(!result)return;
  // Export with opaque background, numerical legend and inputs; not an unlabelled color image.
  const c=document.createElement('canvas');c.width=1200;c.height=900;const g=c.getContext('2d');
  g.fillStyle='#192225';g.fillRect(0,0,c.width,c.height);g.fillStyle='#edf4ef';g.font='26px system-ui';g.fillText('VideoFEM · Lineer elastik 3B analiz',35,45);
  const fit=Math.min(1100/scene.width,670/scene.height),dw=scene.width*fit,dh=scene.height*fit;
  g.drawImage(scene,50+(1100-dw)/2,65+(670-dh)/2,dw,dh);g.font='18px system-ui';
  const stress=$('field').value==='stress';g.fillText(`${stress?'von Mises (düğüm ort.)':'Yer değiştirme'}: 0 – ${$('legendMax').textContent} · deformasyon ×${$('amplify').value}`,35,770);
  const gradient=g.createLinearGradient(35,0,650,0);[0,.25,.5,.75,1].forEach(t=>gradient.addColorStop(t,color(t)));g.fillStyle=gradient;g.fillRect(35,790,615,12);
  g.fillStyle='#edf4ef';g.font='16px system-ui';const p=result.inputs;
  g.fillText(`${p.width} × ${p.height} × ${p.thickness} m · E=${p.young/1e6} MPa · ν=${p.poisson} · F=${p.force.join(' / ')} N`,35,835);
  g.font='14px system-ui';
  g.fillText(`Öz ağırlık: ${p.gravity?'açık, −Y 9.81 m/s²':'kapalı'} · ρ=${p.density} kg/m³`,35,856);
  g.fillText('Alt yüzey sabit. Güvenlik/hasar kararı değildir. Ağ yakınsaması ayrıca incelenmelidir.',35,880);
  c.toBlob(blob=>{if(blob)download('videofem-result.png',blob,'image/png');},'image/png');
};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
$('report').onclick=()=>{
  if(!result)return;const r=result,p=r.inputs;
  const rows=[['Model',`${p.width} × ${p.height} × ${p.thickness} m`],['E / ν / ρ',`${p.young} Pa / ${p.poisson} / ${p.density} kg/m³`],['Üst yüzey toplam kuvveti',p.force.join(' / ')+' N'],['Öz ağırlık',p.gravity?'Açık, −Y':'Kapalı'],['Mesnet','Alt yüzey ux=uy=uz=0'],['Düğüm / eleman',`${r.node_count} / ${r.element_count}`],['Maksimum deplasman',fmt(r.max_displacement_m*1000)+' mm'],['Maksimum eleman von Mises',fmt(r.max_von_mises_Pa/1e6)+' MPa'],['Kuvvet dengesi',r.force_balance_relative.toExponential(3)],['Kaynak',source.name||'Görüntüsüz parametrik model'],['Köşe kaydı',JSON.stringify(corners)],['Girdi SHA256',r.input_sha256]];
  const html=`<!doctype html><html lang="tr"><meta charset="utf-8"><title>VideoFEM raporu</title><body style="font:15px/1.6 system-ui;max-width:960px;margin:40px auto;padding:20px"><h1>VideoFEM · Analiz raporu</h1><p>${esc(r.created_at)} · ${esc(r.solver)}</p><table>${rows.map(([a,b])=>`<tr><th style="text-align:left;padding:8px;border-bottom:1px solid #ddd">${esc(a)}</th><td style="padding:8px;border-bottom:1px solid #ddd;overflow-wrap:anywhere">${esc(b)}</td></tr>`).join('')}</table><h2>Model görünümü</h2><img alt="FEM görünümü" style="background:#192225;width:100%" src="${scene.toDataURL()}"><p>${esc($('field').selectedOptions[0].text)} · 0–${esc($('legendMax').textContent)} · Deformasyon ×${esc($('amplify').value)}</p><p>Renk sırası: mavi → turkuaz → yeşil → sarı → kırmızı. Görsel gerilme değerleri düğüm ortalamasıdır.</p>${selectedImage?`<h2>Seçili kaynak kare</h2><img alt="Kaynak kare" style="max-width:100%" src="${selectedImage}">`:''}<h2>Varsayımlar ve sınırlar</h2><ul>${r.notes.map(n=>`<li>${esc(n)}</li>`).join('')}</ul><p>Dört fotoğraf köşesi yalnız görsel kayıttır. Model girilen fiziksel ölçülerden üretilir. Otomatik fotogrametri/çatlak analizi yoktur. Fiziksel deney veya bağımsız çözücüyle doğrulama yapılmamıştır.</p><p>Tarayıcıdan Yazdır → PDF olarak kaydet ile PDF alınabilir. Ayrıntılı sayısal sonuçlar JSON/CSV dışa aktarımındadır.</p></body></html>`;
  download('videofem-report.html',html,'text/html;charset=utf-8');
};
fetch('/api/health').then(r=>{if(!r.ok)throw Error();return r.json();}).then(()=>{$('health').textContent='● Yerel çözücü bağlı';}).catch(()=>{$('health').textContent='Sunucuya bağlanılamadı';});
drawPhoto();draw();
