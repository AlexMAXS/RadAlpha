// The production GUI has no client framework. This test runs its actual templates and
// action dispatcher inside a minimal DOM adapter, talking to a real loopback service.
// It is not a Chromium/visual rendering test. A separate optional browser smoke may be run locally.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const base=process.argv[2];
if(!base||!/^http:\/\/127\.0\.0\.1:\d+$/.test(base))throw Error('Provide the running local test GUI URL');
const initial=await(await fetch(base+'/')).text();
const token=initial.match(/<meta name="app-token" content="([^"]+)"/)[1];
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const makeNode=()=>({innerHTML:'',textContent:'',open:false,dataset:{},style:{},children:[],setAttribute(){},classList:{toggle(){},remove(){}},addEventListener(){},append(){},appendChild(n){this.children.push(n);},remove(){},showModal(){this.open=true;},close(){this.open=false;},focus(){}});
const ids=['#navigation','#breadcrumb','#top-job','#footer-status','#page','#sidebar','#detail-dialog','#dialog-title','#dialog-body','#toasts','#settings-upload','#top-clock'];
const nodes=new Map(ids.map(id=>[id,makeNode()]));nodes.set('meta[name=app-token]',{content:token});
const document={querySelector:q=>nodes.get(q)||null,getElementById:q=>nodes.get('#'+q)||null,querySelectorAll:()=>[],addEventListener(){},createElement:makeNode,body:makeNode()};
const window={scrollTo(){},location:{protocol:'http:',hostname:'127.0.0.1',reload(){}},addEventListener(){}};
const context=vm.createContext({document,window,fetch:(url,opts)=>fetch(new URL(url,base),opts),setTimeout:(fn,ms)=>{const t=setTimeout(fn,ms);t.unref();return t;},clearTimeout,setInterval(){},clearInterval(){},console,confirm:()=>true,Blob,URL,AbortController});
const run=code=>vm.runInContext(code,context);
run(fs.readFileSync(path.join(root,'redalpha/gui_static/boot.js'),'utf8'));
run(fs.readFileSync(path.join(root,'redalpha/gui_static/app.js'),'utf8'));
let deadline=Date.now()+15000;
while(!nodes.get('#page').innerHTML.includes('AI 进化指挥中心')&&Date.now()<deadline)await delay(30);
assert(nodes.get('#page').innerHTML.includes('AI 进化指挥中心'),nodes.get('#page').innerHTML);
assert.equal(window.RedAlphaBoot.state.phase,'ready');
assert.equal(run('app.state.runs.length'),0);
const dashboard=nodes.get('#page').innerHTML;
const nav=nodes.get('#navigation').innerHTML;
assert(dashboard.includes('等待原版游戏资源'));
assert(dashboard.includes('1,000,000'));
assert(dashboard.includes('等待真实训练数据'));

const render=(page,mode='formal')=>{run(`app.page=${JSON.stringify(page)};app.mode=${JSON.stringify(mode)};render()`);const html=nodes.get('#page').innerHTML;assert(!html.includes('>undefined<'),page);assert(!html.includes('>NaN<'),page);return html;};
const checkFields=(html,section)=>{
  for(const key of JSON.parse(run(`JSON.stringify(Object.keys(app.settings.${section}))`)))assert(html.includes(`data-sec="${section}" data-key="${key}"`),`missing ${section}.${key}`);
};
const requiredActions=(html,actions)=>actions.forEach(a=>assert(html.includes(`data-action="${a}"`),`missing action ${a}`));
let h=render('resources');checkFields(h,'resource');requiredActions(h,['pick-directory','maps','preflight','save']);
const formal=render('training');checkFields(formal,'formal_game');checkFields(formal,'evolution');requiredActions(formal,['plan','preflight','start-formal','save']);
h=render('training','standard');checkFields(h,'training');checkFields(h,'game');requiredActions(h,['start-train','save']);
h=render('league');checkFields(h,'evaluation');requiredActions(h,['benchmark','match','tournament','demo']);
h=render('models');requiredActions(h,['import-model','verify-model','use-model','seed-model','export-onnx','bundle-model']);
h=render('reports');requiredActions(h,['refresh-artifacts','open-data']);
h=render('system');requiredActions(h,['diagnostics','install-training','build-bridge','install-onnx','save','import-config','export-config','shutdown']);
h=render('monitor');assert(h.includes('尚未创建任何训练运行'));
console.log('PASS: all 8 page templates, field coverage for all training/game/evaluation parameters, no fake formal data');

// A static document generated from the actual dashboard templates; explicitly read-only.
// This is a layout preview, not synthetic training and not a replacement for the GUI.
if(process.argv[3]){
  let out=initial.replace(/<meta name="app-token"[^>]*>/,'').replace(/<script src="\.\/(?:boot|app)\.js" defer><\/script>/g,'')
    .replace(/<link rel="stylesheet" href="\.\/app.css">/,'<style>'+fs.readFileSync(path.join(root,'redalpha/gui_static/app.css'),'utf8')+'.preview-banner{margin:0 0 14px;padding:9px 14px;background:#23415b;border:1px solid #4a789a;font-size:12px;color:#d1e9ff}.preview-mode button{cursor:default;pointer-events:none}</style>')
    .replace(/<link rel="icon"[^>]*>/,'')
    .replace('src="./logo.svg"',`src="data:image/svg+xml;base64,${fs.readFileSync(path.join(root,'redalpha/gui_static/logo.svg')).toString('base64')}"`)
    .replace('<body>','<body class="preview-mode">')
    .replace('<nav id="navigation" aria-label="主菜单"></nav>',`<nav id="navigation" aria-label="主菜单">${nav}</nav>`)
    .replace(/<main class="main" id="page"[\s\S]*?<\/main>/,`<main class="main" id="page"><div class="preview-banner">界面布局预览 · 正式训练进度为 0 · 此文件不执行任务，实际操作请启动完整程序。</div>${dashboard}</main>`)
    .replace('连接中</span></footer>','只读预览</span></footer>').replace('<title>赤潮 RED-ALPHA · AI 进化指挥中心</title>','<title>赤潮 V1.2 · 界面布局预览</title>');
  fs.writeFileSync(process.argv[3],out,'utf8');
  console.log('Created actual-template read-only dashboard layout preview.');
}

// Verify the actual action code uses the server gate. No pretend game assets.
render('training');
let blocked=false;
try{await run("onAction('start-formal',{dataset:{}})");}catch(e){blocked=String(e).includes('资源门禁');}
assert(blocked,'Missing resources must block GUI formal start');
async function waitTask(kind){const end=Date.now()+60000;while(Date.now()<end){await run('refresh()');const row=JSON.parse(run(`JSON.stringify(app.state.jobs.find(j=>j.kind===${JSON.stringify(kind)}))`)||'null');if(row&&!['queued','running','pausing'].includes(row.status)){assert.equal(row.status,'completed',row.message);while(run('busy()')){await delay(50);await run('refresh()');}return row;}await delay(150);}throw Error('Task wait timeout '+kind);}
await run("onAction('plan',{dataset:{}})");await waitTask('formal_plan');
await run("onAction('demo',{dataset:{}})");await waitTask('demo');
console.log('PASS: actual frontend actions -> HTTP -> formal plan, blocked formal start, complete TOY demonstration');
