// Controlled image decoding order; executes the real app script with minimal DOM doubles.
// This verifies the selection race, not browser codecs, rendering or video seeking.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const images=[];
const downloads=[];
const blobs=new Map();
const drawImages=[];
const texts=[];
let generated=0;
const noop=()=>{};
const context2d=new Proxy({}, {get:(_,key)=>key==='createLinearGradient'?()=>({addColorStop:noop}):
  key==='drawImage'?((...args)=>drawImages.push(args)):
  key==='fillText'?((...args)=>texts.push(args[0])):noop,set:()=>true});
const defaults={width:'3',height:'3',thickness:'.2',young:'30000',poisson:'.2',density:'2400',fx:'10',fy:'0',fz:'0',nx:'8',ny:'12',nz:'2',amplify:'0',field:'displacement'};
const elements=new Map();
function element(id){
  if(!elements.has(id))elements.set(id,{value:defaults[id]||'',width:720,height:420,
    textContent:'',checked:false,listeners:{},classList:{toggle:noop,remove:noop,add:noop},
    addEventListener(event,callback){this.listeners[event]=callback;},
    getContext:()=>context2d,getBoundingClientRect:()=>({width:720,height:420}),
    checkValidity:()=>true,replaceChildren:noop,append:noop,
    click(){downloads.push({name:this.download,blob:blobs.get(this.href)});},
    toDataURL:()=> 'data:image/png;base64,AA==',
    toBlob:callback=>callback(new Blob(['PNG test double'])),
    selectedOptions:[{text:'Yer değiştirme · mm'}]});
  return elements.get(id);
}
class ImageDouble {
  constructor(){this.width=960;this.height=600;images.push(this);}
}
const sandbox={document:{getElementById:element,createElement:tag=>element(`generated-${tag}-${++generated}`)},Image:ImageDouble,
  ResizeObserver:class{observe(){}},window:{devicePixelRatio:1},console,
  fetch:process.env.VIDEOFEM_BASE_URL?((url,options)=>fetch(process.env.VIDEOFEM_BASE_URL+url,options)):
    async()=>({ok:true,json:async()=>({status:'ok'})}),setTimeout,clearTimeout,Blob,
  URL:{createObjectURL:blob=>{const url=`blob:${blobs.size}`;blobs.set(url,blob);return url;},revokeObjectURL:noop}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname,'../web/app.js'),'utf8'),sandbox);
vm.runInContext("setImage('a',{name:'A'});setImage('b',{name:'B'});",sandbox);
images[1].onload();
images[0].onload();
assert.equal(vm.runInContext('source.name',sandbox),'B','Earlier image decode must not overwrite newest selection');
console.log('PASS: latest image selection survives out-of-order decoding');
if(process.env.VIDEOFEM_BASE_URL)(async()=>{
  await element('solve').onclick();
  assert.ok(vm.runInContext('result !== null',sandbox),element('status').textContent);
  const first=vm.runInContext('result.max_displacement_m',sandbox);
  assert.ok(first>0);
  assert.equal(element('exportJSON').disabled,false);
  element('exportJSON').onclick();
  const saved=JSON.parse(await downloads.at(-1).blob.text());
  assert.equal(saved.result.inputs.force[0],10000);
  assert.equal(saved.source.name,'B');
  element('exportCSV').onclick();
  const csv=await downloads.at(-1).blob.text();
  assert.equal(csv.split('\n').length,saved.result.node_count+1);
  element('exportPNG').onclick();
  const view=drawImages.findLast(args=>args[0]===element('scene'));
  assert.ok(Math.abs(view[3]/view[4]-element('scene').width/element('scene').height)<1e-10,
    'PNG must preserve source geometry aspect ratio');
  assert.ok(texts.some(t=>t.includes('Öz ağırlık: kapalı')),'PNG must record gravity state');
  element('report').onclick();
  assert.ok((await downloads.at(-1).blob.text()).includes('VideoFEM · Analiz raporu'));
  element('fx').value='20';element('fx').listeners.input();
  assert.equal(vm.runInContext('result',sandbox),null);
  assert.equal(element('exportJSON').disabled,true);
  await element('solve').onclick();
  assert.ok(Math.abs(vm.runInContext('result.max_displacement_m',sandbox)/first-2)<1e-8);
  console.log('PASS: real UI handlers → live HTTP/FEM → JSON/CSV/HTML export → invalidate → recompute');
})().catch(e=>{console.error(e);process.exitCode=1;});
