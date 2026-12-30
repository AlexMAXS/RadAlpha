// Regression tests for direct-file opening, unavailable service, expired session,
// and missing main script. No browser executable is required; real HTTP is covered separately.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const guard=fs.readFileSync(path.join(root,'redalpha/gui_static/boot.js'),'utf8');
const main=fs.readFileSync(path.join(root,'redalpha/gui_static/app.js'),'utf8');
const delay=ms=>new Promise(r=>setTimeout(r,ms));
function scenario(protocol,fetcher,withApp=true){
  const mk=()=>({innerHTML:'',textContent:'',children:[],style:{},dataset:{},open:false,classList:{toggle(){},remove(){}},setAttribute(){},appendChild(n){this.children.push(n);},append(){},remove(){},addEventListener(){},showModal(){this.open=true;},close(){this.open=false;}});
  const nodes=new Map(['page','footer-status','detail-dialog','navigation','breadcrumb','top-job','top-clock','toasts','sidebar'].map(x=>[x,mk()]));
  const meta={content:protocol==='file:'?'__REDALPHA_TOKEN__':'test-session-token'};
  const document={getElementById:id=>nodes.get(id)||null,querySelector:q=>q==='meta[name=app-token]'?meta:nodes.get(q.slice(1))||null,querySelectorAll:()=>[],createElement:mk,addEventListener(){},body:mk()};
  const window={location:{protocol,hostname:protocol==='file:'?'':'127.0.0.1',reload(){}},addEventListener(){},scrollTo(){}};
  const timers=new Set();let calls=0;
  const ctx=vm.createContext({document,window,fetch:(...args)=>{calls++;return fetcher(...args);},AbortController,
    setTimeout:(fn,ms)=>{const t=setTimeout(fn,Math.max(1,Math.round(ms/200)));timers.add(t);return t;},clearTimeout:(t)=>{clearTimeout(t);timers.delete(t);},setInterval(){},clearInterval(){},confirm:()=>true,console,Blob,URL});
  vm.runInContext(guard,ctx);if(withApp)vm.runInContext(main,ctx);
  return {phase:()=>window.RedAlphaBoot.state.phase,calls:()=>calls,get:(code)=>vm.runInContext(code,ctx),
    text:()=>{function walk(n){return (n.textContent||'')+' '+(n.children||[]).map(walk).join(' ');}return walk(nodes.get('page'));},close:()=>{for(const t of timers)clearTimeout(t);}};
}
let s=scenario('file:',()=>{throw Error('Direct HTML must not request training service');});
assert.equal(s.phase(),'failed');assert.equal(s.calls(),0);assert.match(s.text(),/启动器/);s.close();
s=scenario('http:',(_url,opts)=>new Promise((_resolve,reject)=>{opts.signal.addEventListener('abort',()=>reject(Object.assign(new Error('aborted'),{name:'AbortError'})));}));
await delay(350);assert.equal(s.phase(),'failed');assert.equal(s.calls(),2);assert.equal(s.get('bootAttempts'),2);assert.match(s.text(),/超时/);s.close();
s=scenario('http:',async()=>({ok:false,status:403,json:async()=>({error:'旧会话'})}));
await delay(80);assert.equal(s.phase(),'failed');assert.equal(s.calls(),1);assert.match(s.text(),/会话已失效/);s.close();
s=scenario('http:',()=>{throw Error('No app script');},false);
await delay(150);assert.equal(s.phase(),'failed');assert.equal(s.calls(),0);assert.match(s.text(),/等待超时/);s.close();
console.log('PASS: direct-file guard, finite timeout and retry, stale-session recovery, independent missing-script watchdog');
