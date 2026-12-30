'use strict';
const $=s=>document.querySelector(s);
const E=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const N=v=>typeof v==='number'&&Number.isFinite(v)?v.toLocaleString('en-US'):'—';
const P=(v,d=1)=>typeof v==='number'&&Number.isFinite(v)?(v*100).toFixed(d)+'%':'—';
const ratio=(x,y)=>y>0?Math.max(0,Math.min(1,x/y)):0;
const clone=x=>JSON.parse(JSON.stringify(x));
const token=$('meta[name=app-token]')?.content||'';
const ICONS={
  dashboard:'<rect x="3" y="3" width="8" height="8"/><rect x="14" y="3" width="7" height="5"/><rect x="3" y="14" width="8" height="7"/><rect x="14" y="11" width="7" height="10"/>',
  map:'<path d="m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3zM9 3v15M15 6v15"/>',
  cpu:'<rect x="6" y="6" width="12" height="12" rx="1"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4"/>',
  chart:'<path d="M3 3v18h18M6 16l4-5 4 2 6-8"/><path d="M17 5h3v3"/>',
  league:'<path d="M7 4h10v7a5 5 0 0 1-10 0zM7 6H3v3a4 4 0 0 0 4 4M17 6h4v3a4 4 0 0 1-4 4M12 16v4m-5 0h10"/>',
  cube:'<path d="M12 3 3 8v8l9 5 9-5V8zM3 8l9 5 9-5m-9 5v8M7.5 5.5l9 5"/>',
  file:'<path d="M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6"/>',
  settings:'<circle cx="12" cy="12" r="4"/><path d="m10 3 4 0 1 3 3 1 3-1 2 4-2 2 0 2 2 2-2 4-3-1-3 1-1 3h-4l-1-3-3-1-3 1-2-4 2-2v-2l-2-2 2-4 3 1 3-1z" transform="translate(1 1) scale(.92)"/>',
  play:'<path d="m8 4 13 8-13 8z"/>',
  pause:'<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  refresh:'<path d="M20 10a8 8 0 1 0-2 8M20 4v6h-6"/>',
  shield:'<path d="M12 3 3 7v5c0 5 5 8 9 10 4-2 9-5 9-10V7zM8 12l3 3 6-6"/>',
  warn:'<path d="m12 3 10 18H2zM12 9v5m0 3v1"/>',
  link:'<path d="M10 13l4-4m-6 7-2 2-4-4 6-6 4 4m4-4 2-2 4 4-6 6-4-4"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 3"/>',
  terminal:'<rect x="3" y="5" width="18" height="14"/><path d="m6 9 4 3-4 3m6 0h5"/>',
  folder:'<path d="M3 5h7l3 3h8v12H3z"/>',
  download:'<path d="M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4"/>',
  plus:'<path d="M12 4v16M4 12h16"/>',
  check:'<path d="m4 12 5 5L20 6"/>',
  grid:'<path d="M3 3h18v18H3zM3 9h18M3 15h18M9 3v18m6-18v18"/>',
  bolt:'<path d="M13 2 4 14h7l-1 8 10-13h-7z"/>',
};
const ico=(name,cls='')=>`<svg class="icon ${E(cls)}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">${ICONS[name]||ICONS.grid}</svg>`;
const button=(label,action,style='secondary',icon='',atts='')=>`<button class="button ${style}" data-action="${E(action)}" ${atts}>${icon?ico(icon):''}${E(label)}</button>`;
const tag=(label,color='')=>`<span class="tag ${E(color)}">${E(label)}</span>`;
const notice=(text,type='')=>`<div class="notice ${type}">${ico(type==='green'?'shield':'warn')}<div>${text}</div></div>`;
const empty=(title,sub='',icon='grid')=>`<div class="empty">${ico(icon)}<b>${E(title)}</b>${sub?`<small>${E(sub)}</small>`:''}</div>`;
const panelTitle=(title,icon,subtitle='',right='')=>`<div class="panel-title"><div><h2>${ico(icon)}${E(title)}</h2>${subtitle?`<small>${E(subtitle)}</small>`:''}</div>${right}</div>`;
const panel=(title,icon,body,subtitle='',right='')=>`<section class="panel">${panelTitle(title,icon,subtitle,right)}${body}</section>`;
const head=(over,title,desc,actions='')=>`<div class="page-head"><div><div class="eyebrow">${E(over)}</div><h1>${E(title)}</h1><p>${E(desc)}</p></div><div class="head-actions">${actions}</div></div>`;
const stateLabels={queued:'等待启动',running:'运行中',pausing:'正在安全暂停',completed:'已完成',paused:'已暂停',cancelled:'已取消',failed:'失败',interrupted:'异常中断',unknown:'未确认',preparing:'准备中'};
const stateTag=(s)=>tag(stateLabels[s]||s||'未启动',({completed:'green',running:'green',pausing:'amber',paused:'amber',failed:'red',interrupted:'red',queued:'blue'})[s]||'');
const modeTag=b=>b==='chrono'?tag('CHRONO / 红警2','green'):tag('TOY / 教学','amber');
const rules=[['rule:balanced','均衡型'],['rule:rush','快速推进型'],['rule:economy','经济发展型'],['rule:defense','基地防守型'],['rule:tech','科技发展型'],['rule:random','随机测试'],['rule:idle','静止测试']];
const stages=[['S1','适应新地图',0,0,[.30,.40,.15,.10,.05]],['S2','对手多样化',.10,.40,[.15,.35,.20,.15,.15]],['S3','历史模型联赛',.35,.47,[.05,.30,.20,.20,.25]],['S4','冠军强化',.70,.53,[0,.20,.25,.25,.30]]];
const weightNames=['弱对手','规则AI','近期权重','历史权重','冠军'];
const weightColors=['#70849b','#65adff','#75d9a4','#f6c64f','#ef555d'];
const navGroups=[['COMMAND / 指挥',[['dashboard','总控台','dashboard'],['resources','资源与地图','map']]],['EVOLUTION / 进化',[['training','训练中心','cpu'],['monitor','实时监控','chart'],['league','联赛与评估','league']]],['LAB / 实验室',[['models','模型仓库','cube'],['reports','报告与录像','file'],['system','系统与设置','settings']]]];
const names=Object.fromEntries(navGroups.flatMap(g=>g[1].map(a=>[a[0],a[1]])));
const app={settings:null,base:null,state:null,models:[],artifacts:[],page:'dashboard',mode:'formal',runRef:'',runDetail:null,formalDetail:null,dialogJob:null,runName:'',resumeModel:'',modelSearch:'',modelBackend:'all',reportSearch:'',reportKind:'all',reportRef:'',mapFilter:'',mapSelected:[],modelPath:'',modelTrusted:false,pollBusy:false,connected:true};

async function api(path,body,timeoutMs=path==='pick'?135000:12000){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeoutMs);
  const options={headers:{'X-RedAlpha-Token':token},signal:controller.signal,cache:'no-store'};
  if(body!==undefined){options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
  try{
    const r=await fetch('/api/'+path,options);let data;
    try{data=await r.json();}catch(err){if(err.name==='AbortError')throw err;const e=new Error('本机服务返回了无法识别的响应（HTTP '+r.status+'）');e.status=r.status;throw e;}
    if(!r.ok){const e=new Error(data.error||'本地接口失败（HTTP '+r.status+'）');e.status=r.status;throw e;}
    return data;
  }catch(e){if(e.name==='AbortError')throw new Error('本机请求超时，请核对启动器窗口和连接地址');throw e;}
  finally{clearTimeout(timer);}
}
function toast(text,type=''){
  const d=document.createElement('div');d.className='toast '+type;d.textContent=text;$('#toasts').append(d);setTimeout(()=>d.remove(),type==='error'?8000:4200);
}
const busy=()=>Boolean(app.pending||app.state?.active||app.state?.busy);
const dis=()=>busy()?'disabled':'';
function activateButtons(){
  document.querySelectorAll('[data-task]').forEach(b=>{b.disabled=busy()||!app.connected;});
}
function nav(){
  $('#navigation').innerHTML=navGroups.map(([g,items])=>`<div class="nav-group"><div class="nav-label">${E(g)}</div>${items.map(([id,label,icon])=>`<button class="nav-button ${app.page===id?'active':''}" data-action="nav" data-value="${id}">${ico(icon)}<span>${label}</span></button>`).join('')}</div>`).join('');
  $('#breadcrumb').textContent=names[app.page]||'总控台';
}
function setPage(page){if(!names[page])return;collect(false);app.page=page;$('#sidebar').classList.remove('open');nav();render();window.scrollTo({top:0});if(page==='monitor')refreshRun();if(page==='models')refreshModels();if(page==='reports')refreshArtifacts();}
function topBar(){
  const j=app.state?.active,b=$('#top-job');b.classList.toggle('active',!!j&&app.connected);b.dataset.action=app.connected?'active-job':'reload-console';b.innerHTML=`<i class="status-dot ${!app.connected?'red':j?'green pulse':''}"></i><span>${E(!app.connected?'连接中断 · 点击重连':j?j.title+' · '+(stateLabels[j.status]||'执行中'):busy()?'后台忙碌':'后台空闲')}</span>`;
  $('#footer-status').textContent=app.connected?'本地服务已连接':'连接中断 · 可点击重连（训练状态不受此提示影响）';
}
function resourceNotice(){
  const r=app.state.resource;
  return `<div id="resource-gate-notice">${r.state==='candidate'?notice('基础资源文件已就绪。<b>实际地图与引擎兼容性仍须预检。</b>','green'):
    notice(`${E(r.message)}。正式真实游戏操作被阻止；教学演示可独立运行。`)}</div>`;
}
function progressBar(done,goal,mem=done){return `<div class="progress-track"><div class="memory" style="width:${ratio(mem,goal)*100}%"></div><div class="fill" style="width:${ratio(done,goal)*100}%"></div></div>`;}
function table(headers,rows){return rows.length?`<div class="table-wrap"><table><thead><tr>${headers.map(h=>`<th>${E(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`:empty('暂无真实记录','完成相关任务后这里将自动显示');}
function summary(items){return `<div class="summary-list">${items.map(([label,value])=>`<div class="summary-item"><span>${E(label)}</span><b>${E(value??'—')}</b></div>`).join('')}</div>`;}
function stageList(active,goal,started){
  const index=stages.findIndex(x=>x[0]===active);
  return `<div class="stage-list">${stages.map(([id,title,at,score],i)=>`<div class="stage ${i===index?'active':i<index?'done':''}"><div class="stage-code">${id}</div><div><b>${title}</b><small>${N(Math.round(at*goal))} 步 · 门槛 ${i===0?'无':P(score,0)}</small></div><span class="stage-status">${i===index?(started?'当前阶段':'待启动'):i<index?'已通过':'未解锁'}</span></div>`).join('')}</div>`;
}
function weightBar(active,actual){
  const values=actual?Object.values(actual):stages.find(x=>x[0]===active)?.[4]||stages[0][4];
  return `<div class="distribution">${values.map((v,i)=>`<span style="width:${ratio(v,1)*100}%;background:${weightColors[i]}" title="${weightNames[i]} ${P(v,0)}"></span>`).join('')}</div><div class="legend">${values.map((v,i)=>`<span><i style="color:${weightColors[i]}"></i>${weightNames[i]} ${P(v,0)}</span>`).join('')}</div>`;
}
function timeDuration(s){if(!Number.isFinite(s)||s<0)return '—';if(s<60)return `${Math.round(s)}秒`;if(s<3600)return `${Math.round(s/60)}分钟`;return `${(s/3600).toFixed(1)}小时`;}
function chart(detail,kind='score',tall=false){
  const rows=(detail?.episodes||[]).filter(r=>Number.isFinite(r.formal_new_step??r.training_step));
  const vals=(detail?.validation||[]).filter(r=>Number.isFinite(r.new_steps)&&Number.isFinite(r.score));
  const xOf=r=>r.formal_new_step??r.training_step;
  const avg=(arr,fn)=>arr.map((r,i)=>({x:xOf(r),y:arr.slice(Math.max(0,i-19),i+1).reduce((s,v)=>s+fn(v),0)/Math.min(i+1,20)}));
  let series=kind==='score'?[{color:'#f6c64f',points:avg(rows,r=>r.outcome==='win'?100:r.outcome==='draw'?50:0)},{color:'#75d9a4',points:avg(rows,r=>r.outcome==='win'?100:0)}]:kind==='reward'?[{color:'#65adff',points:avg(rows,r=>Number(r.reward)||0)}]:[{color:'#ef555d',points:avg(rows,r=>100*(Number(r.invalid_actions)||0)/Math.max(1,r.episode_steps||1))}];
  const dots=kind==='score'?vals.map(r=>({x:r.new_steps,y:r.score*100})):[];
  const all=[...series.flatMap(s=>s.points),...dots];let xmin=all.length?Math.min(...all.map(p=>p.x)):0,xmax=all.length?Math.max(...all.map(p=>p.x)):1;
  if(xmin===xmax){xmin=Math.max(0,xmin-1);xmax+=1;}
  let ymin=kind==='reward'?Math.min(0,...all.map(p=>p.y)):0,ymax=kind==='score'?100:kind==='reward'?Math.max(.01,...all.map(p=>p.y)):Math.max(1,...all.map(p=>p.y));if(ymin===ymax)ymax=ymin+1;
  const W=660,H=200,left=42,top=16,bottom=171,right=645,px=x=>left+(x-xmin)/(xmax-xmin)*(right-left),py=y=>bottom-(y-ymin)/(ymax-ymin)*(bottom-top);
  const grid=[0,1,2,3,4].map(i=>{const y=ymin+(ymax-ymin)*i/4,l=kind==='reward'?y.toFixed(2):y.toFixed(kind==='invalid'?1:0)+'%';return `<line x1="${left}" x2="${right}" y1="${py(y)}" y2="${py(y)}" stroke="#2b3d50" stroke-dasharray="3 5"/><text x="${left-7}" y="${py(y)+3}" text-anchor="end">${l}</text>`;}).join('');
  const xgrid=[0,1,2,3,4].map(i=>{const x=left+(right-left)*i/4;return `<line x1="${x}" x2="${x}" y1="${top}" y2="${bottom}" stroke="#233649" stroke-dasharray="3 5"/>${all.length?`<text x="${x}" y="190" text-anchor="${i===0?'start':i===4?'end':'middle'}">${N(Math.round(xmin+(xmax-xmin)*i/4))}</text>`:''}`;}).join('');
  const lines=series.map(s=>s.points.length?`<polyline points="${s.points.map(p=>`${px(p.x).toFixed(2)},${py(p.y).toFixed(2)}`).join(' ')}" stroke="${s.color}" stroke-width="2.2" fill="none" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>${s.points.length===1?`<circle cx="${px(s.points[0].x)}" cy="${py(s.points[0].y)}" r="3" fill="${s.color}"/>`:''}`:'').join('');
  const diamonds=dots.map(p=>`<rect x="${px(p.x)-3.5}" y="${py(p.y)-3.5}" width="7" height="7" fill="#65adff" transform="rotate(45 ${px(p.x)} ${py(p.y)})"><title>${N(p.x)} 步 · ${p.y.toFixed(1)}%</title></rect>`).join('');
  return `<div class="chart ${tall?'tall':''}"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="实际训练曲线" preserveAspectRatio="xMidYMid meet"><g fill="#8497ac" font-size="10" font-family="monospace">${grid}${xgrid}</g>${lines}${diamonds}</svg>${all.length?'':`<div class="chart-empty">${ico('chart')}<b>等待真实训练数据</b><small>完成的对局和验证结果将自动绘制</small></div>`}</div>`;
}
function scoreLegend(){return `<div class="legend"><span><i class="text-amber"></i>近 20 局滚动得分</span><span><i class="text-green"></i>近 20 局滚动胜率</span><span><i class="text-blue"></i>独立验证得分</span></div>`;}
function jobsList(count=4){const jobs=app.state.jobs.slice(0,count);return jobs.length?`<div class="action-list">${jobs.map(j=>`<div class="job-row"><div><b>${E(j.title)}</b><small>${E(j.phase)} · ${E(j.created?.slice(0,19).replace('T',' '))}</small></div>${stateTag(j.status)}${button('查看','job','small ghost','',`data-id="${E(j.id)}"`)}</div>`).join('')}</div>`:empty('未执行后台任务','通过任意功能启动后可在此查看','terminal');}
function statCard(label,value,sub,color,icon){return `<div class="card stat-card" style="--accent:${color}"><div class="stat-top">${E(label)}${ico(icon)}</div><strong>${E(value)}</strong><small>${E(sub)}</small></div>`;}
function formalRun(){return app.state.runs.find(r=>r.kind==='formal'&&r.active)||app.state.runs.find(r=>r.kind==='formal');}
function actionCard(icon,color,title,sub,label,action,attrs=''){return `<div class="card action-card"><div class="action-icon ${color}">${ico(icon)}</div><div><strong>${E(title)}</strong><small>${E(sub)}</small></div>${button(label,action,'small secondary','',attrs)}</div>`;}
function dashboardHTML(){
  const r=formalRun(),goal=r?.goal||app.settings.evolution.target_new_steps,done=r?.committed||0,mem=r?.current||0,ready=app.state.resource.state==='candidate';
  const status=r?(r.active?'正式训练进行中':r.status==='completed'?'正式进化已完成':'已有正式运行存档'):(ready?'等待真实地图预检':'等待原版游戏资源');
  return `${head('COMMAND OVERVIEW / 00','AI 进化指挥中心','强化学习 · 多地图课程联赛 · 自我对战 · 模型进化',button('刷新状态','refresh','secondary','refresh')+button('训练中心','nav','primary','play','data-value="training"'))}
  <div id="dash-body">
  <section class="panel hero"><div><div class="hero-line"><i class="status-dot ${r?.active?'green pulse':'amber'}"></i> EVOLUTION PROGRAM <span class="tag amber">${E(status)}</span></div><h2>${r?.active?'百万步进化任务运行中':'百 万 步 · 进 化 联 赛'}</h2><p>${r?`正式运行 ${E(r.name)} · 以已提交完整 PPO 批次作为真实进度，历史冠军独立保存。`:'跨越三组独立地图，建立可检验的红警2学习策略。先核验合法原版资源，再开始完整百万决策。'}</p><div class="button-row">${r?.active?button('实时监控','nav','primary','chart','data-value="monitor"')+button('安全暂停','cancel-active','secondary','pause'):button(ready?'编辑进化计划':'配置游戏资源',ready?'nav-training':'nav-resources','primary',ready?'cpu':'folder')+button('体验教学演示','demo','secondary','play','data-task')}</div></div><div class="hero-stat"><div class="eyebrow">DURABLE DECISIONS / 已提交</div><div class="stat-n">${N(done)} <small>/ ${N(goal)}</small></div>${progressBar(done,goal,mem)}<div class="progress-scale"><span>${P(ratio(done,goal),2)} COMPLETE</span><span>${r?.active?'LIVE':'STANDBY'}</span></div><p>初始种子 ${N(r?.seed_steps??app.models.find(m=>m.ref===app.settings.evolution.seed_model)?.steps)} 步不计入正式增量。</p></div></section>
  <div class="stat-grid">${statCard('冠军验证得分',P(r?.score),'独立固定矩阵评估','#f6c64f','league')}${statCard('正式完整对局',N(r?(r.counts.wins+r.counts.losses+r.counts.draws):0),'实际胜负平记录','#75d9a4','grid')}${statCard('联赛冻结快照',N(r?.snapshots||0),'正式运行内冻结权重','#65adff','cube')}${statCard('并行环境',N(app.settings.evolution.workers),'计划配置 · CPU / GPU 可选','#ef7379','cpu')}</div>
  <div class="grid-two"><section class="panel">${panelTitle('进化成绩趋势','chart','仅展示实际完成对局与独立验证',tag(r?.active?'LIVE':'NO SIMULATED DATA',r?.active?'green':''))}${chart(app.formalDetail,'score')}${scoreLegend()}<div class="kpi-row"><span>胜 <b class="text-green">${N(r?.counts.wins||0)}</b></span><span>负 <b class="text-red">${N(r?.counts.losses||0)}</b></span><span>平 <b class="text-amber">${N(r?.counts.draws||0)}</b></span><span>吞吐 <b>${r?.speed==null?'—':r.speed.toFixed(1)+' 步/s'}</b></span></div></section><section class="panel">${panelTitle('课程联赛阶段','league','进度与冠军分数双门槛',tag(r?.stage||'S1','amber'))}${stageList(r?.stage||'S1',goal,!!r)}<div class="small-note section-gap">${r?'当前课程对手占比':'S1 计划对手占比'}</div>${weightBar(r?.stage||'S1',app.formalDetail?.curriculum?.weights)}</section></div>
  <div class="grid-three">${actionCard('map','amber','真实资源与地图',ready?'基础文件已具备，待预检':'4 / 2 / 2 地图候选待验证','配置','nav-resources')}${actionCard('shield','green','独立模型检验','规则评估 · 同局公平比较','进入','nav-league')}${actionCard('cube','','模型仓库',`${app.state.models_count} 个本地权重 · 含开发种子`,'管理','nav-models')}</div>
  <div class="section-gap">${panel('最近后台任务','terminal',jobsList(4),'任务与训练结果分别保存',button('全部报告','nav','small secondary','','data-value="reports"'))}</div></div>`;
}

const labels={
  backend:['游戏引擎','教学模型与真实红警模型不兼容'],maps:['训练地图','英文地图 ID，逗号或换行分隔'],faction:['学习方阵营'],opponent_faction:['对手阵营'],balanced_cycle:['均衡轮换地图与阵营'],decision_seconds:['决策间隔 / 游戏秒'],max_minutes:['单局时限 / 游戏分钟'],credits:['初始游戏资金'],starting_units:['额外起始单位数'],opening:['开局模式'],opening_seconds:['引导开局时限 / 秒'],gamma:['折扣因子 γ'],shaping:['势函数奖励系数'],timeout:['桥接请求超时 / 秒'],mix_dir:['原版 RA2 资源目录','仅选择有权使用的完整资源；不要选择开发测试素材'],confirmed:['我确认拥有或已获合法使用授权'],
  target_new_steps:['正式新增决策步','不包含已有种子和预检 / 评估'],steps:['新增 PPO 决策步','普通模式可能按完整 rollout 向上对齐'],workers:['并行独立环境数'],n_steps:['每环境 rollout 长度'],batch_size:['PPO 小批次大小','必须整除 workers × n_steps'],device:['计算设备'],torch_threads:['每进程 PyTorch 线程数'],seed:['训练随机种子'],seed_model:['初始可信模型','真实红警种子；必须通过协议 / 哈希核验'],checkpoint_every:['存档间隔 / 步'],snapshot_every:['冻结联赛快照间隔'],validation_every:['独立验证间隔'],validation_maps:['验证地图'],holdout_maps:['最终留出地图'],validation_opponents:['固定验证对手'],validation_repetitions:['每个验证组合重复局数'],holdout_repetitions:['每个留出组合重复局数'],head_to_head_repetitions:['冠军直接对抗重复局数'],promotion_margin:['冠军晋级最小提升','0.025 = 2.5 个百分点'],map_tolerance:['单图最大退化容许值'],max_invalid_rate:['允许最大游戏指令拒绝率'],head_to_head_threshold:['直接对抗最低得分率'],validation_seed:['独立验证种子'],holdout_seed:['最终留出种子'],
  learning_rate:['学习率'],epochs:['每个批次 PPO 优化轮数'],hidden:['隐藏层宽度'],ent_coef:['熵探索系数'],opponent:['训练对手 / 联赛策略'],self_play:['启用冻结快照与自我对战'],bc_episodes:['规则模仿预热局数','0 = 关闭'],bc_epochs:['规则模仿优化轮数'],eval_every:['自动评估间隔','0 = 关闭'],eval_matches:['每个评估对手场数'],eval_seed:['独立自动评估种子'],eval_opponents:['自动评估对手'],eval_maps:['自动评估地图','留空使用训练地图'],strategy:['战略重评估'],search:['价值一步前瞻'],actor:['参赛策略'],opponents:['评估对手（可多选）','单局比赛只选一个'],players:['循环联赛参赛选手'],matches:['每组对局场数'],replay:['保存完整对局录像']
};
const enums={backend:[['toy','TOY · 教学仿真'],['chrono','CHRONO · 真实红警2']],faction:[['random','均衡 / 随机'],['allied','盟军'],['soviet','苏军']],opponent_faction:[['random','均衡 / 随机'],['allied','盟军'],['soviet','苏军']],opening:[['learn','从基地车开始学习'],['guided','双方同规则基础开局']],device:[['cpu','CPU'],['cuda','CUDA（需可用 GPU）'],['auto','自动选择']]};
function modelOptions(backend){return app.models.filter(m=>m.schema==='redalpha-v2.0-226x4-30'&&(!backend||backend===m.backend)).map(m=>[m.ref,`${m.name} · ${N(m.steps)} 步 · ${m.source}`]);}
function options(opts,selected,multiple=false){const values=multiple?selected:[selected];const known=new Set(opts.map(a=>a[0]));const extra=values.filter(v=>v&&!known.has(v)).map(v=>[v,'（当前配置 / 待核验）'+v]);return [...opts,...extra].map(([v,t])=>`<option value="${E(v)}" ${values.includes(v)?'selected':''}>${E(t)}</option>`).join('');}
function field(sec,key,config={}){
  const val=app.settings[sec][key],baseline=app.base[sec][key],label=config.label||labels[key]?.[0]||key,desc=config.desc??labels[key]?.[1]??'',cls='field '+(config.cls||'');
  let opts=config.options||enums[key],multiple=false,control='',typ=typeof baseline;
  if(key==='seed_model')opts=modelOptions('chrono');
  if(key==='opponent')opts=[['curriculum','课程自我对战'],['mixed','混合自我对战'],...rules,...modelOptions(app.settings.game.backend)];
  if(key==='actor')opts=[...rules,...modelOptions(app.settings.game.backend)];
  if(['opponents','players','eval_opponents','validation_opponents'].includes(key)){multiple=true;opts=key==='validation_opponents'?rules.slice(0,5):[...rules,...modelOptions(app.settings.game.backend)];}
  if(app.settings.game.backend==='chrono'&&['opponent','opponents','eval_opponents'].includes(key))opts=[...opts,['supalosa','Supalosa']];
  if(key==='opponent'&&app.settings.game.backend==='chrono')opts.push(['curriculum-supalosa','变招课程 + 后期 Supalosa']);
  const data=`data-sec="${sec}" data-key="${key}" data-type="${Array.isArray(baseline)?'list':typ==='number'?(Number.isInteger(baseline)&&!['max_minutes','decision_seconds','shaping','gamma','timeout','opening_seconds'].includes(key)?'int':'float'):typ}"`;
  if(typ==='boolean')control=`<label class="switch-row"><span>${E(label)}</span><input type="checkbox" ${data} ${val?'checked':''} ${config.locked?'disabled':''}></label>`;
  else if(opts)control=`<label>${E(label)}<select ${data} ${multiple?'multiple':''} ${config.locked?'disabled':''} ${multiple?'size="5"':''}>${options(opts,val,multiple)}</select></label>`;
  else if(Array.isArray(baseline))control=`<label>${E(label)}<textarea ${data} spellcheck="false" ${config.locked?'readonly':''}>${E(val.join('\n'))}</textarea></label>`;
  else if(typ==='number')control=`<label>${E(label)}<input type="number" step="any" ${data} value="${E(val)}" ${config.locked?'readonly':''}></label>`;
  else control=`<label>${E(label)}<input type="text" ${data} value="${E(val)}" ${config.locked?'readonly':''} spellcheck="false"></label>`;
  return `<div class="${cls}">${control}${desc?`<small>${E(desc)}</small>`:''}</div>`;
}
const fields=(sec,keys,cls='')=>`<div class="form-grid ${cls}">${keys.map(x=>typeof x==='string'?field(sec,x):field(sec,x[0],x[1])).join('')}</div>`;
function readField(el){
  const t=el.dataset.type;if(t==='boolean')return el.checked;
  if(t==='list')return el.multiple?Array.from(el.selectedOptions).map(o=>o.value):el.value.split(/[\n,，;；]+/).map(x=>x.trim()).filter(Boolean);
  if(t==='int'||t==='float'){if(el.value.trim()==='')throw Error('请填写完整数值：'+labels[el.dataset.key]?.[0]);const n=Number(el.value);if(!Number.isFinite(n)||(t==='int'&&!Number.isInteger(n)))throw Error('数值格式无效：'+labels[el.dataset.key]?.[0]);return n;}
  return el.value;
}
function collect(strict=true){if(!app.settings)return true;for(const el of document.querySelectorAll('[data-sec][data-key]')){try{app.settings[el.dataset.sec][el.dataset.key]=readField(el);}catch(e){if(strict){el.focus();throw e;}}}const r=$('#run-name');if(r)app.runName=r.value;if($('#resume-model'))app.resumeModel=$('#resume-model').value;return true;}
function mapFields(){return `<div class="map-cols"><div class="map-col"><h3>01 / 训练集</h3>${field('formal_game','maps',{label:'训练地图 ID',desc:''})}</div><div class="map-col"><h3>02 / 独立验证集</h3>${field('evolution','validation_maps',{desc:'用于冠军选择'})}</div><div class="map-col"><h3>03 / 最终留出集</h3>${field('evolution','holdout_maps',{desc:'达成预算后仅测试选定冠军'})}</div></div>`;}
function gameFields(sec,formal=false){return fields(sec,[['backend',{locked:formal}],['faction',{locked:formal}],['opponent_faction',{locked:formal}],'opening','decision_seconds','max_minutes','credits','starting_units','opening_seconds','gamma','shaping','timeout',['balanced_cycle',{locked:formal}]],'');}
function trainingHTML(){const formal=app.mode==='formal',p=app.settings.evolution,t=app.settings.training,rollout=(formal?p.workers*p.n_steps:t.workers*t.n_steps),target=formal?p.target_new_steps:t.steps;
  const footer=`<div class="training-actions"><div class="field"><label for="run-name">运行目录名（留空自动命名）</label><input id="run-name" value="${E(app.runName)}" placeholder="evolution_1m / custom_ppo" maxlength="80"></div><div class="button-row">${button('保存配置','save','secondary','check')}${formal?button('核验计划','plan','secondary','check','data-task '+dis())+button('真实预检','preflight','secondary','shield','data-task '+dis()):''}${button(formal?'启动正式进化':'启动 PPO 训练',formal?'start-formal':'start-train','primary','play','data-task '+dis())}</div></div>`;
  return `${head('EVOLUTION WORKBENCH / 02','训练中心','所有学习与游戏运行参数均在图形界面配置。',button('恢复默认','reset-training','secondary','refresh')+button('运行历史','nav','secondary','clock','data-value="monitor"'))}
    <div class="tabs"><button data-action="mode" data-value="formal" class="${formal?'active':''}">01 · 正式百万步进化</button><button data-action="mode" data-value="standard" class="${!formal?'active':''}">02 · 自定义 PPO / 续学</button><span class="tab-spacer">MASKABLE PPO / 34 FEATURES · 18 ACTIONS</span></div>
    ${formal||app.settings.game.backend==='chrono'?resourceNotice():notice('教学仿真独立运行，不使用原版游戏资源。教学结果与正式真实训练完全分开。','blue')}
    <div class="stat-grid">${statCard('新增训练预算',N(target),'决策步','#f6c64f','chart')}${statCard('并行环境',N(formal?p.workers:t.workers),'独立游戏进程','#65adff','cpu')}${statCard('单轮 PPO 采样',N(rollout),'workers × rollout','#75d9a4','grid')}${statCard('计划批次数',N(rollout>0?Math.ceil(target/rollout):0),formal?'必须精确整除':'完整批次向上对齐','#ef7379','cube')}</div>
    ${formal?`<div class="stack">${panel('正式进化预算','cpu',fields('evolution',['target_new_steps','workers','n_steps','batch_size','device','torch_threads',['seed_model',{cls:'wide'}]]),'默认新增 1,000,000 步，自旧模型最佳候选继续',tag('STRICT BUDGET','amber'))}${panel('训练 / 验证 / 留出地图','map',mapFields()+`<div class="button-row section-gap">${button('真实地图管理','nav','secondary','map','data-value="resources"')}</div>`,'三组必须分离。地图名仅为预设候选，实际可用性需预检。')}${panel('课程联赛与冠军机制','league',`<div class="grid-two grid-even"><div>${stageList('S1',target,false)}<p class="small-note">每阶段对手概率自动调整；最新候选不会自动覆盖冠军。</p></div><div>${fields('evolution',['checkpoint_every','snapshot_every','validation_every','validation_repetitions','head_to_head_repetitions','holdout_repetitions'],'two')}</div></div><div class="split-title">晋级与质量门槛</div>${fields('evolution',['promotion_margin','map_tolerance','max_invalid_rate','head_to_head_threshold'])}<div class="split-title">固定评估与种子</div>${fields('evolution',['seed','validation_seed','holdout_seed',['validation_opponents',{locked:true,cls:'wide'}]])}`,'阶段门槛自动计算，五类固定规则评估不包含弱对手')}${panel('高级游戏环境参数','settings',gameFields('formal_game',true),'保持双方同规则、均衡国家及席位；正式模式只接受真实引擎。')}</div>`:
    `<div class="stack">${panel('训练策略与初始模型','cube',`<div class="form-grid"><div class="field wide"><label>从已有可信模型继续（可选）<select id="resume-model">${options([['','新建随机初始化模型'],...modelOptions(app.settings.game.backend)],app.resumeModel)}</select></label><small>继续模型将保留原有网络与优化器设置；新增预算以模型当前步数为基准。</small></div></div>${fields('training',['steps','workers','n_steps','batch_size','device','torch_threads','opponent','self_play','seed'])}`,'可新建训练，也可从模型库继续学习')}${panel('游戏环境','map',gameFields('game')+fields('game',[['maps',{cls:'wide'}]]),'切换引擎时相应模型必须使用同一后端')}${panel('PPO 高级超参数','cpu',fields('training',['learning_rate','epochs','hidden','ent_coef','bc_episodes','bc_epochs']),'修改学习率、网络宽度、探索与规则模仿')}${panel('训练存档与自动验证','shield',fields('training',['checkpoint_every','eval_every','eval_matches','eval_seed',['eval_opponents',{cls:'span2'}],['eval_maps',{cls:'wide'}]]),'评估和训练数据明确区分')}</div>`}
    ${footer}<div id="training-job" class="section-gap">${jobsList(2)}</div>`;
}
function resourceFiles(){const r=app.state.resource,files=r.files.length?r.files:[{name:'ra2.mix',bytes:0,ok:false},{name:'language.mix',bytes:0,ok:false},{name:'multi.mix',bytes:0,ok:false}];return `<div class="file-grid">${files.map(x=>`<div class="file-cell"><b>${E(x.name)}</b><small>${x.bytes?`${(x.bytes/1024/1024).toFixed(2)} MB`:'未检测到完整文件'}</small>${tag(x.ok?'基础检查通过':'待提供',x.ok?'green':'amber')}</div>`).join('')}</div>`;}
function mapCatalogHTML(){let maps=app.state.map_catalog?.maps||[];const filtered=maps.filter(m=>m.toLowerCase().includes(app.mapFilter.toLowerCase()));return maps.length?`<div class="field"><label>从上次实际枚举结果选择地图（当前配置仍需重新预检）<select id="map-select" multiple size="9">${options(filtered.map(m=>[m,m]),app.mapSelected.filter(m=>filtered.includes(m)),true)}</select></label></div><p class="small-note">${N(filtered.length)} / ${N(maps.length)} 个地图 ID；可多选并移动到指定集合。</p>`:empty('尚未枚举真实地图','先设置原版资源，然后点击“读取地图列表”','map');}
function resourcesHTML(){return `${head('ASSET CONTROL / 01','资源与地图管理','合法原版资料、地图目录与正式训练三分组管理。',button('保存资源配置','save','primary','check'))}
  ${resourceNotice()}<div class="stack">${panel('原版游戏资源','folder',`<div class="field"><label>合法原版 RA2 MIX 目录</label><div class="path-row"><input type="text" data-sec="resource" data-key="mix_dir" data-type="string" value="${E(app.settings.resource.mix_dir)}" placeholder="例如 D:\\Games\\Red Alert 2"><button class="button secondary" data-action="pick-directory">${ico('folder')} 浏览目录</button></div><small>请使用自己的经典 RA2 安装资料；不包含游戏文件下载功能。</small></div><div class="section-gap">${field('resource','confirmed')}</div><div class="section-gap" id="resource-files">${resourceFiles()}</div><div class="button-row section-gap">${button('检查并保存','save','primary','check')}${button('真实引擎环境自检','doctor-formal','secondary','shield','data-task '+dis())}${button('读取地图列表','maps','secondary','map','data-task '+dis())}</div>`,'基础文件大小检查不等于引擎认证或权属证明',tag(app.state.resource.state==='candidate'?'资料待预检':'等待资源','amber'))}
    <div class="grid-two grid-even"><section class="panel">${panelTitle('游戏内地图目录','map','按地图 ID 过滤，不虚构地图名称') }<div class="field"><input class="search-box" id="map-search" placeholder="搜索地图 ID" value="${E(app.mapFilter)}"></div><div id="map-catalog" class="section-gap">${mapCatalogHTML()}</div><div class="button-row section-gap">${button('加入训练集','assign-map','small secondary','','data-value="train"')}${button('加入验证集','assign-map','small secondary','','data-value="validation"')}${button('加入留出集','assign-map','small secondary','','data-value="holdout"')}</div></section><section class="panel">${panelTitle('正式地图预检','shield','只核验兼容性，不产生训练成绩')}${summary([['检查要求','两席位 · 陆地连通'],['游戏开局','两种阵营排列'],['正式地图规划',`${app.settings.formal_game.maps.length} / ${app.settings.evolution.validation_maps.length} / ${app.settings.evolution.holdout_maps.length}`],['最近预检',app.state.preflight_job?stateLabels[app.state.preflight_job.status]:'没有执行']])}<p class="small-note">每次正式启动都会重新核验当前游戏文件内容与实际地图。任何失败都阻止训练。</p><div class="button-row">${button('运行全部地图预检','preflight','primary','shield','data-task '+dis())}${app.state.preflight_job?button('查看预检日志','job','small secondary','','data-id="'+E(app.state.preflight_job.id)+'"'):''}</div></section></div>
    ${panel('地图划分计划','grid',mapFields()+`<div class="button-row section-gap">${button('保存地图划分','save','primary','check')}${button('核验训练计划','plan','secondary','check','data-task '+dis())}</div>`,'默认候选 4 / 2 / 2。各组互不重复，至少三张训练图及独立验证、留出。')}
    <div id="resource-jobs">${jobsList(3)}</div></div>`;}

function selectedRun(){return app.state.runs.find(r=>r.ref===app.runRef)||app.state.runs.find(r=>r.active)||app.state.runs[0];}
function runSelect(){let r=selectedRun();if(r&&!app.runRef)app.runRef=r.ref;return `<div class="panel run-select"><label for="run-select" class="field-title">选定运行</label><select id="run-select" class="select-box">${options(app.state.runs.map(x=>[x.ref,`${x.name} · ${x.kind==='formal'?'正式进化':x.backend==='toy'?'教学PPO':'真实PPO'}`]),r?.ref||'')}</select><div class="button-row">${button('打开目录','open-run','small secondary','folder',r?'':'disabled')}${button('生成曲线 PNG','plot','small secondary','chart',r?`data-task ${dis()}`:'disabled')}${r?.locked&&!r?.active?button('核验残留锁','recover-lock','small secondary','shield','data-task '+dis()):''}${r?.active?button('安全暂停','cancel-active','small red','pause'):button('续训选定运行','resume-run','small primary','play',r&&r.status!=='completed'?`data-task ${dis()}`:'disabled')}</div></div>`;}
function episodeTable(rows){return table(['决策步','地图','阵营','对手','结果','奖励','拒绝'],rows.slice(-20).reverse().map(r=>[N(r.formal_new_step??r.training_step),E(r.map),E((r.learner_faction||'')+' / '+(r.rival_faction||'')),`<span class="cell-ellipsis" title="${E(r.opponent)}">${E(r.opponent)}</span>`,tag(({win:'胜',loss:'负',draw:'平'})[r.outcome]||r.outcome,({win:'green',loss:'red',draw:'amber'})[r.outcome]),Number(r.reward||0).toFixed(3),N(r.invalid_actions)]));}
function monitorBody(detail){const r=detail?.summary||selectedRun();if(!r)return empty('尚未创建任何训练运行','启动正式或教学 PPO 后，运行记录会自动出现','chart');const rows=detail?.episodes||[];const validations=detail?.validation||[];return `<div class="grid-two grid-even"><section class="panel">${panelTitle('已提交训练进度','chart',r.name,stateTag(r.status))}<div class="kpi-row">${modeTag(r.backend)}${tag(r.kind==='formal'?'EXACT FORMAL':'STANDARD PPO','blue')}${r.active?tag('LIVE','green'):tag('存档视图')}</div><div class="run-bar">${N(r.committed)} <small>/ ${N(r.goal)} 决策步</small></div>${progressBar(r.committed,r.goal,r.current)}<div class="progress-scale"><span>已提交 ${P(ratio(r.committed,r.goal),2)}</span><span>内存 / 采样 ${N(r.current)}</span></div>${summary([['实时吞吐',r.speed==null?'—':r.speed.toFixed(1)+' 步/s'],['剩余估计（非承诺）',timeDuration(r.eta)],['阶段',r.phase||'—'],['已完成评估进度',r.eval_total?`${r.eval_done||0}/${r.eval_total}`:'—']])}${r.status==='running'&&!r.active?notice('此处为磁盘记录，不代表进程仍在线；续训前确认其他训练器已退出。') : ''}</section><section class="panel">${panelTitle('结果与冠军','league','真实验证成绩，不使用混合训练胜率认定冠军') }<div class="metric-strip"><div><span>胜局</span><b class="text-green">${N(r.counts.wins||0)}</b></div><div><span>负局</span><b class="text-red">${N(r.counts.losses||0)}</b></div><div><span>平局</span><b class="text-amber">${N(r.counts.draws||0)}</b></div><div><span>最佳独立分</span><b class="text-blue">${P(r.score)}</b></div></div>${summary([['冠军 / 最佳权重',r.champion||'尚未建立'],['最新检查点',r.latest||'尚未保存'],['冻结快照',N(r.snapshots)],['最近训练对手',r.last_opponent||'—']])}${r.kind==='formal'?weightBar(r.stage||'S1',detail?.curriculum?.weights):`<div class="small-note">普通 PPO 胜负平为状态中的近局窗口。正式训练使用已提交全局统计。</div>`}</section></div><section class="panel">${panelTitle('实际训练曲线','chart','最近 200 条已提交完整对局；独立验证使用真实记录',tag('ACTUAL ONLY','green'))}${chart(detail,'score',true)}${scoreLegend()}<div class="grid-two grid-even section-gap"><div><div class="field-title">滚动奖励</div>${chart(detail,'reward')}</div><div><div class="field-title">游戏指令拒绝率</div>${chart(detail,'invalid')}</div></div></section><div class="section-gap">${panel('独立验证历史','shield',table(['步数','得分率','胜率','冠军晋级'],validations.map(v=>[N(v.new_steps),P(v.score),P(v.win_rate),v.promoted===undefined?'—':v.promoted?tag('晋级','green'):tag('保留','amber')])),'冠军选拔结果与训练进度分开')}</div><div class="section-gap">${panel('完整对局日志','terminal',episodeTable(rows),'最近 20 条，正式训练只读取已提交批次')}</div>`;}
function monitorHTML(){return `${head('LIVE TELEMETRY / 03','实时监控与运行恢复','查看进度、成绩、冻结模型、检查点及正式评估。',button('刷新','refresh','secondary','refresh')+button('新建训练','nav','primary','play','data-value="training"'))}${app.state.runs.length?runSelect():''}<div id="monitor-content">${monitorBody(app.runDetail?.summary?.ref===selectedRun()?.ref?app.runDetail:null)}</div><div class="section-gap" id="monitor-jobs">${panel('后台任务与实时日志','terminal',jobsList(12),'暂停会在安全边界执行；关闭浏览器不终止后台工作进程')}</div>`;}

function leagueHTML(){return `${head('BATTLE LAB / 04','联赛与独立评估','选择规则策略和真实模型，在本地游戏环境中检验表现。',button('教学快速演示','demo','secondary','play','data-task '+dis())+button('历史评估报告','nav','primary','file','data-value="reports"'))}${app.settings.game.backend==='chrono'?resourceNotice():notice('当前后端：TOY 教学实验。比赛、Elo 与真实红警成绩完全分离。','blue')}
    <div class="stack">${panel('对局游戏参数','map',gameFields('game')+fields('game',[['maps',{cls:'wide'}]]),'与自定义 PPO 使用同一组可编辑游戏参数')}${panel('单模型胜率评估 / 单局录像','shield',fields('evaluation',[['actor',{cls:'wide'}],['opponents',{cls:'span2'}],'matches','seed','replay','strategy','search'])+`<p class="small-note">评估得分 = 胜局加 0.5 × 平局；录像保存至任务目录。单局比赛只接受一个对手。</p><div class="button-row">${button('开始独立评估','benchmark','primary','play','data-task '+dis())}${button('单局对战并保存录像','match','secondary','play','data-task '+dis())}</div>`,'可自由组合可信模型和规则 AI')}${panel('循环对抗联赛','league',fields('evaluation',[['players',{cls:'wide'}]])+`<p class="small-note">每对选手沿用上方设定的局数与随机种子，计算本次内部 Elo（不等同战网排名）。</p><div class="button-row">${button('启动循环联赛','tournament','primary','league','data-task '+dis())}${button('保存评估参数','save','secondary','check')}</div>`,'至少两位选手，内部评分起点 1000')}
    <div id="league-jobs">${jobsList(5)}</div></div>`;}
function modelsTable(){let rows=app.models.filter(m=>(app.modelBackend==='all'||app.modelBackend===m.backend)&&`${m.name} ${m.source} ${m.ref}`.toLowerCase().includes(app.modelSearch.toLowerCase()));return `<div class="small-note" style="margin-bottom:10px">显示 ${N(rows.length)} / ${N(app.models.length)} 个模型。V1 开发种子不是 V1.2 正式冠军。</div>${table(['模型','后端','累计步数','正式新增','来源','操作'],rows.map(m=>[`<b class="cell-ellipsis" title="${E(m.ref)}">${E(m.name)}</b><small class="small-note">${E(m.created?.slice(0,19)||'')}</small>`,modeTag(m.backend),`<span class="mono">${N(m.steps)}</span>`,N(m.formal_steps),E(m.source),`<div class="pill-actions">${button('验证','verify-model','small ghost','','data-ref="'+E(m.ref)+'" data-task '+dis())}${button('续学','use-model','small secondary','','data-ref="'+E(m.ref)+'"')}${m.backend==='chrono'?button('设种子','seed-model','small secondary','','data-ref="'+E(m.ref)+'"'):''}${button('ONNX','export-onnx','small green','','data-ref="'+E(m.ref)+'" data-task '+dis())}${button('打包','bundle-model','small secondary','','data-ref="'+E(m.ref)+'" data-task '+dis())}</div>`]))}`;}
function modelsHTML(){return `${head('MODEL VAULT / 05','模型仓库','管理训练权重、正式快照、旧版本种子及可信本地模型。',button('刷新仓库','refresh-models','secondary','refresh')+button('导出结果目录','nav','primary','download','data-value="reports"'))}
  ${notice('只加载自己或可信来源生成的 SB3 ZIP。SHA-256 一致仅说明文件与元数据匹配，不能证明陌生序列化模型安全。','blue')}
  <div class="stack">${panel('导入完整可信模型','folder',`<div class="field"><label>SB3 权重 ZIP（同目录必须有 .meta.json）</label><div class="path-row"><input id="model-path" value="${E(app.modelPath)}" placeholder="选择可信模型权重 ZIP"><button class="button secondary" data-action="pick-model">${ico('folder')} 浏览文件</button></div></div><label class="switch-row section-gap"><span>我确认这是本人或可靠来源的可信模型</span><input type="checkbox" id="model-trusted" ${app.modelTrusted?'checked':''}></label><div class="button-row section-gap">${button('导入并校验','import-model','primary','plus','data-task '+dis())}</div>`)}${panel('本地模型列表','cube',`<div class="table-tools"><input class="search-box" id="model-search" placeholder="搜索权重、来源…" value="${E(app.modelSearch)}"><select id="model-backend" class="select-box">${options([['all','所有后端'],['chrono','CHRONO 正式 / 真实'],['toy','TOY 教学']],app.modelBackend)}</select></div><div id="model-table">${modelsTable()}</div>`,'导出完整权重包包含模型 ZIP 及配套元数据；ONNX 输出仍需相同游戏观测协议。')}</div>`;}
function artifactsHTML(){const kinds={report:'评估报告',result:'任务结果',replay:'对局录像',export:'导出文件',log:'运行日志',model:'模型权重',metadata:'模型元数据'};let rows=app.artifacts.filter(a=>(app.reportKind==='all'||a.kind===app.reportKind)&&`${a.label} ${a.name}`.toLowerCase().includes(app.reportSearch.toLowerCase()));return table(['文件 / 报告','类型','大小','操作'],rows.map(a=>[`<span class="cell-ellipsis" title="${E(a.ref)}">${E(a.label)}</span>`,E(kinds[a.kind]||a.kind),(a.bytes/1024).toFixed(1)+' KB',`<div class="pill-actions">${a.name.endsWith('.json')&&a.kind!=='log'?button('查看','view-artifact','small secondary','','data-ref="'+E(a.ref)+'"'):a.name.endsWith('.png')?button('预览','view-artifact','small secondary','','data-ref="'+E(a.ref)+'"'):''}${button('下载','download','small ghost','download','data-ref="'+E(a.ref)+'"')}</div>`]));}
function reportsHTML(){return `${head('AFTER-ACTION REPORT / 06','报告、日志与对局录像','所有报告来自实际任务结果，可查看结构化指标和下载原始文件。',button('刷新报告','refresh-artifacts','secondary','refresh')+button('打开输出目录','open-data','primary','folder'))}<div class="stack">${panel('任务时间线','terminal',`<div id="report-jobs">${jobsList(15)}</div>`,'完整任务状态和后台日志')}${panel('成果文件与报告','file',`<div class="table-tools"><input class="search-box" id="report-search" placeholder="搜索报告与文件名" value="${E(app.reportSearch)}"><select class="select-box" id="report-kind">${options([['all','全部文件'],['report','评估与预检报告'],['result','任务结果'],['export','导出文件'],['replay','录像'],['log','日志'],['model','模型'],['metadata','元数据']],app.reportKind)}</select></div><div id="artifact-table">${artifactsHTML()}</div>`,'教学录像为事件 JSON，真实引擎录像使用原生文件格式，本界面可导出原文件。')}</div>`;}
function diagnosticsHTML(){let d=app.state.diagnostics;if(!d)return empty('尚未检查本机依赖','点击“环境自检”，获得真实 Python / Node / GPU 检查结果','cpu');return `${summary([['Python',d.python],['CPU 核数',d.cpu_count],['CUDA',d.cuda?'可用 · '+d.devices.join(', '):'未检测到可用 CUDA'],['Node.js',d.node||'未检测到'],['桥接编译',d.bridge_compiled?'存在':'未构建'],['桥接依赖',d.bridge_dependencies?'存在':'未安装']])}${table(['组件','版本','状态'],d.packages.map(p=>[E(p.name),E(p.version||'—'),tag(p.ok?'已安装':'缺少',p.ok?'green':'amber')]))}`;}
function systemHTML(){return `${head('SYSTEM CONTROL / 07','系统与设置','选择运行环境、管理依赖、备份配置及本地工作目录。',button('环境自检','diagnostics','primary','shield','data-task '+dis()))}<div class="stack">${panel('运行环境与设备','cpu',`<div id="diagnostics-result">${diagnosticsHTML()}</div><div class="button-row section-gap">${button('安装训练依赖（CPU）','install-training','secondary','download','data-task '+dis())}${button('构建真实游戏桥接','build-bridge','secondary','cpu','data-task '+dis())}${button('安装 ONNX 可选组件','install-onnx','secondary','download','data-task '+dis())}</div><p class="small-note">依赖安装需要网络和已安装 Python / Node。CPU 安装会使用预设依赖；独立 CUDA 环境应先在本机正确安装。点击自检获取当前实际状态。</p>`,'不自动安装或下载任何游戏资料')}${panel('配置文件管理','settings',`<p class="muted">当前所有训练、对局、资源及课程参数可保存为 V1.2 GUI 配置。导入配置不会启动训练。</p><div class="button-row">${button('保存当前配置','save','primary','check')}${button('导出配置 JSON','export-config','secondary','download')}${button('导入配置 JSON','import-config','secondary','folder')}${button('恢复程序默认参数','reset-all','secondary','refresh')}</div>${notice('配置含本地路径。分享配置前请检查是否包含个人目录；游戏资源本身不会打包。','blue')}`)}${panel('本地进程与工作区','terminal',`${summary([['服务监听','127.0.0.1（仅本机）'],['任务执行','独立后台工作进程'],['运行记录','gui_data/runs'],['日志与报告','gui_data/jobs'],['模型及导出','gui_data/models · gui_data/exports']])}<div class="button-row section-gap">${button('打开工作区','open-data','secondary','folder')}${button('打开项目目录','open-project','secondary','folder')}${button('游戏环境自检（当前模式）','doctor','secondary','check','data-task '+dis())}${button('关闭控制台','shutdown','red','')}</div><p class="small-note">关闭控制台、关闭浏览器均不强制结束后台任务。需要停止时，请先安全暂停。不得将本地服务代理公开到互联网。</p>`)}<div id="system-jobs">${jobsList(4)}</div></div>`;}

function refreshElement(selector,html){let el=$(selector);if(el)el.innerHTML=html;}
function render(){const templates={dashboard:dashboardHTML,resources:resourcesHTML,training:trainingHTML,monitor:monitorHTML,league:leagueHTML,models:modelsHTML,reports:reportsHTML,system:systemHTML};$('#page').innerHTML=templates[app.page]();activateButtons();topBar();}
function updateBudgetCards(){if(app.page!=='training')return;const spec=app.mode==='formal'?app.settings.evolution:app.settings.training,target=spec.target_new_steps??spec.steps,roll=spec.workers*spec.n_steps;const vals=[target,spec.workers,roll,roll>0?Math.ceil(target/roll):0];document.querySelectorAll('#page .stat-grid .stat-card strong').forEach((el,i)=>el.textContent=N(vals[i]));}

function reportView(data){
  if(data==null)return empty('报告尚未生成','任务完整结束后才发布结果');
  let html='';
  if(data.backend)html+=`<div class="kpi-row">${modeTag(data.backend)}${data.actor?tag(data.actor,'blue'):''}</div>`;
  if(data.note)html+=`<p class="small-note">${E(data.note)}</p>`;
  if(data.overall){const s=data.overall;html+=`<div class="metric-strip"><div><span>对局数</span><b>${N(s.games)}</b></div><div><span>胜率</span><b class="text-green">${P(s.win_rate)}</b></div><div><span>得分率</span><b class="text-amber">${P(s.score)}</b></div><div><span>指令拒绝率</span><b class="text-red">${P(s.invalid_rate,2)}</b></div></div>${summary([['胜 / 负 / 平',`${s.wins} / ${s.losses} / ${s.draws}`],['95% 胜率区间',s.win_rate_ci95?.map(x=>P(x)).join(' ～ ')||'—'],['游戏决策数',N(s.decisions)],['测量吞吐',Number.isFinite(data.decisions_per_second)?data.decisions_per_second.toFixed(1)+' 步/s':'—']])}`;
    for(const [title,group] of [['按对手',data.opponents],['按地图',data.by_map]])if(group&&typeof group==='object'&&!Array.isArray(group))html+=`<div class="split-title">${title}</div>${table(['组合','场','胜','负','平','胜率','得分'],Object.entries(group).map(([name,v])=>[E(name),N(v.games),N(v.wins),N(v.losses),N(v.draws),P(v.win_rate),P(v.score)]))}`;
    if(Array.isArray(data.matches))html+=`<div class="split-title">对局明细（界面最多显示 200 条）</div>${table(['地图','参赛阵营','对手','结果','游戏秒','决策步'],data.matches.map(r=>[E(r.map),E(r.learner_faction+' / '+r.rival_faction),E(r.opponent),tag(r.outcome,({win:'green',loss:'red',draw:'amber'})[r.outcome]),Number(r.game_seconds||0).toFixed(1),N(r.episode_steps)]))}`;
  }
  if(data.leaderboard)html+=`<div class="split-title">内部联赛 Elo</div><p class="small-note">${E(data.rating_note)}</p>${table(['排名','选手','Elo','场','胜','负','平'],data.leaderboard.map((r,i)=>[i+1,E(r.player),`<strong class="text-amber mono">${r.elo}</strong>`,N(r.games),N(r.wins),N(r.losses),N(r.draws)]))}${data.pairs?`<div class="split-title">配对成绩</div>${table(['选手A','选手B','场数','A 得分率'],data.pairs.map(r=>[E(r.first),E(r.second),N(r.stats.games),P(r.stats.score)]))}`:''}`;
  if(data.checked)html+=`<div class="split-title">真实地图预检结果</div>${table(['地图','集合','可连通','开局检查'],data.checked.map(r=>[E(r.map),E(r.split),tag(r.geometry?.ground_connected?'通过':'失败',r.geometry?.ground_connected?'green':'red'),E(r.cases?.length+' 组')]))}`;
  if(data.new_decisions)html+=summary([['计划新增步数',N(data.new_decisions)],['初始权重步数',N(data.seed_steps)],['单轮 rollout',N(data.rollout)],['独立验证场数',N(data.validation_cases)],['最终留出场数',N(data.holdout_cases)],['地图已实测',data.verified_maps?'是':'否']]);
  if(data.packages)html+=table(['依赖','版本','状态'],data.packages.map(r=>[E(r.name),E(r.version||'—'),tag(r.ok?'已安装':'缺少',r.ok?'green':'amber')]));
  if(data.trace)html+=`<div class="split-title">教学录像事件序列 · 实际记录（最多 500 条）</div>${table(['Tick','双方资金','基地生命','双方单位','结果'],data.trace.map(r=>[N(r.tick),E(r.cash?.join(' / ')),E(r.base_hp?.join(' / ')),E(r.army?.join(' / ')),E(r.outcome)]))}`;
  if(data.files)html+=`<div class="button-row section-gap">${data.files.map(ref=>button('下载 '+ref.split('/').pop(),'download','small green','download','data-ref="'+E(ref)+'"')).join('')}</div>`;
  if(data.verified===true)html+=notice('模型权重与元数据 SHA-256 一致。','green');
  return `<div class="report-output">${html}<details class="details"><summary>查看结构化原始数据（界面预览）</summary><div><pre class="report-json">${E(JSON.stringify(data,null,2))}</pre></div></details></div>`;
}
function openDialog(title,body){$('#dialog-title').textContent=title;$('#dialog-body').innerHTML=body;const d=$('#detail-dialog');if(!d.open)d.showModal();}
async function showJob(id,refreshing=false){
  const d=await api('job?id='+encodeURIComponent(id));if(refreshing&&(!$('#detail-dialog').open||app.dialogJob!==id))return;
  app.dialogJob=id;const j=d.status,p=$('#dialog-body .log'),atBottom=p?Math.abs(p.scrollHeight-p.scrollTop-p.clientHeight)<35:true,oldPos=p?.scrollTop||0;
  const active=['queued','running','pausing'].includes(j.status),files=d.files.filter(x=>x.kind!=='log'&&x.kind!=='result'&&x.kind!=='report');
  const body=`<div class="kpi-row">${stateTag(j.status)}${tag(j.phase,'blue')}<span>${E(j.created?.slice(0,19).replace('T',' '))}</span></div><p class="muted">${E(j.message||'')}</p>${j.eval_total?`<div class="job-progress"><i style="width:${ratio(j.eval_done||0,j.eval_total)*100}%"></i></div><p class="small-note">已完成 ${N(j.eval_done||0)} / ${N(j.eval_total)} 对局</p>`:''}<div class="button-row section-gap">${active?button('安全暂停 / 取消','cancel-job','red','pause',`data-id="${E(id)}"`):''}${j.run_ref?button('监控该训练','monitor-run','secondary','chart',`data-ref="${E(j.run_ref)}"`):''}${button('下载完整日志','download','secondary','download',`data-ref="${E(d.files.find(x=>x.kind==='log')?.ref||'')}"`)}${j.result?button('下载任务结果','download','secondary','download',`data-ref="${E(j.result)}"`):''}</div><div class="split-title">实时后台日志</div><div class="log-header"><i class="status-dot ${active?'green pulse':''}"></i> ${active?'READING PROCESS OUTPUT':'STORED OUTPUT'} · UTF-8</div><pre class="log">${E(d.log||'等待工作进程输出…')}</pre>${d.result?`<div class="split-title">已发布任务结果</div>${reportView(d.result)}`:''}${files.length?`<div class="split-title">任务输出文件</div><div class="button-row">${files.map(f=>button(f.name,'download','small secondary','download',`data-ref="${E(f.ref)}"`)).join('')}</div>`:''}`;
  openDialog(j.title,body);let log=$('#dialog-body .log');if(log)log.scrollTop=atBottom?log.scrollHeight:oldPos;
}
async function viewArtifact(ref){
  app.dialogJob=null;const item=app.artifacts.find(a=>a.ref===ref);if(!item)throw Error('请刷新成果文件列表');
  if(item.name.endsWith('.png')){const response=await fetch('/api/download?ref='+encodeURIComponent(ref),{headers:{'X-RedAlpha-Token':token}});if(!response.ok)throw Error('无法读取曲线图');const blob=URL.createObjectURL(await response.blob());openDialog(item.label,`<img class="report-image" src="${E(blob)}" alt="真实训练曲线"><div class="button-row section-gap">${button('下载原图','download','primary','download',`data-ref="${E(ref)}"`)}</div>`);setTimeout(()=>URL.revokeObjectURL(blob),120000);return;}
  const data=await api('report?ref='+encodeURIComponent(ref));openDialog(item.label,reportView(data)+`<div class="button-row section-gap">${button('下载完整原始文件','download','primary','download',`data-ref="${E(ref)}"`)}</div>`);
}
function saveBlob(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function downloadFile(ref){const r=await fetch('/api/download?ref='+encodeURIComponent(ref),{headers:{'X-RedAlpha-Token':token}});if(!r.ok){const data=await r.json();throw Error(data.error||'下载失败');}saveBlob(await r.blob(),ref.split('/').pop());}
async function refreshModels(){app.models=await api('models');if(app.page==='models')refreshElement('#model-table',modelsTable());activateButtons();}
async function refreshArtifacts(){app.artifacts=await api('artifacts');if(app.page==='reports')refreshElement('#artifact-table',artifactsHTML());}
async function refreshRun(){if(app.state.active?.run_ref===app.runRef&&!app.state.runs.some(r=>r.ref===app.runRef))return;const r=selectedRun();if(!r)return;const ref=r.ref;app.runRef=ref;const d=await api('run?ref='+encodeURIComponent(ref));if(app.runRef!==ref)return;app.runDetail=d;if(app.page==='monitor')refreshElement('#monitor-content',monitorBody(d));}
async function refreshFormal(){const r=formalRun();if(!r){app.formalDetail=null;return;}app.formalDetail=await api('run?ref='+encodeURIComponent(r.ref));}
async function saveSettings(){collect();await api('settings',{settings:app.settings});toast('参数已保存');await refresh(true);}
async function startJob(kind,extra={},goMonitor=false){
  if(busy())throw Error('已有后台任务，请先等待或安全暂停');collect();app.pending=true;activateButtons();
  try{const j=await api('jobs/start',{kind,settings:app.settings,...extra});app.state.active=j;app.state.jobs=[j,...app.state.jobs];topBar();toast(j.title+'：已提交后台任务','info');if(goMonitor){app.runRef=j.run_ref||'';setPage('monitor');}await showJob(j.id);}
  finally{app.pending=false;activateButtons();}
}
async function cancelJob(id){if(!id)throw Error('没有运行中的任务');const res=await api('jobs/cancel',{id});toast(res.message,'info');await refresh(true);}
async function refresh(manual=false){
  if(app.pollBusy||!app.settings)return;app.pollBusy=true;
  let snapshotOk=false;
  try{
    const old=app.state,newState=await api('snapshot');const previousActive=old?.active;
    app.state=newState;app.connected=true;snapshotOk=true;
    const changed=previousActive&&!newState.active&&newState.jobs.find(j=>j.id===previousActive.id);
    if(changed){toast(changed.title+'：'+(stateLabels[changed.status]||changed.status),changed.status==='failed'?'error':'');await refreshModels();if(app.page==='reports')await refreshArtifacts();}
    else if(old?.models_count!==newState.models_count)await refreshModels();
    if(app.page==='dashboard'){await refreshFormal();render();}
    if(app.page==='monitor'){
      const oldRefs=old.runs.map(r=>`${r.ref}/${r.status}/${r.active}`).join(';'),newRefs=newState.runs.map(r=>`${r.ref}/${r.status}/${r.active}`).join(';');
      if(oldRefs!==newRefs||(!$('#run-select')&&newState.runs.length))render();await refreshRun();refreshElement('#monitor-jobs',panel('后台任务与实时日志','terminal',jobsList(12),'关闭浏览器不终止后台工作进程'));
    }
    if($('#resource-gate-notice'))$('#resource-gate-notice').outerHTML=resourceNotice();
    if(app.page==='resources'){refreshElement('#resource-files',resourceFiles());refreshElement('#resource-jobs',jobsList(3));if(old.map_catalog!==newState.map_catalog&&JSON.stringify(old.map_catalog)!==JSON.stringify(newState.map_catalog))refreshElement('#map-catalog',mapCatalogHTML());}
    if(app.page==='training')refreshElement('#training-job',jobsList(2));
    if(app.page==='league')refreshElement('#league-jobs',jobsList(5));
    if(app.page==='reports'){refreshElement('#report-jobs',jobsList(15));if(manual)await refreshArtifacts();}
    if(app.page==='system'){refreshElement('#diagnostics-result',diagnosticsHTML());refreshElement('#system-jobs',jobsList(4));}
    topBar();activateButtons();if(app.dialogJob&&$('#detail-dialog').open&&(newState.active?.id===app.dialogJob||previousActive?.id===app.dialogJob||manual))await showJob(app.dialogJob,true);
  }catch(e){if(e.status===403){toast('当前会话已失效，请点击顶部重连或刷新本页','error');app.connected=false;}else if(!snapshotOk){if(app.connected||manual)toast('本机连接失败：'+e.message,'error');app.connected=false;}else if(manual)toast('部分页面数据刷新失败：'+e.message,'error');topBar();activateButtons();}
  finally{app.pollBusy=false;}
}
async function onAction(action,b){
  const v=b.dataset.value,ref=b.dataset.ref,id=b.dataset.id;
  if(action==='reload-console')return window.location.reload();
  if(action==='nav')return setPage(v);
  if(action.startsWith('nav-'))return setPage(action.slice(4));
  if(action==='menu')return $('#sidebar').classList.toggle('open');
  if(action==='refresh')return refresh(true);
  if(action==='save')return saveSettings();
  if(action==='mode'){collect();app.mode=v;render();return;}
  if(action==='job')return showJob(id);
  if(action==='active-job'){if(app.state.active)return showJob(app.state.active.id);return toast('当前没有正在运行的后台任务','info');}
  if(action==='close-dialog'){app.dialogJob=null;$('#detail-dialog').close();return;}
  if(action==='cancel-active')return cancelJob(app.state.active?.id);
  if(action==='cancel-job')return cancelJob(id);
  if(action==='monitor-run'){app.dialogJob=null;$('#detail-dialog').close();app.runRef=ref;setPage('monitor');return;}
  if(action==='pick-directory'||action==='pick-model'){
    collect(false);toast('正在打开本机文件选择窗口…','info');const result=await api('pick',{kind:action==='pick-directory'?'directory':'model'});
    if(result.path){if(action==='pick-directory'){app.settings.resource.mix_dir=result.path;app.settings.resource.confirmed=false;render();}else{app.modelPath=result.path;app.modelTrusted=false;render();}}return;
  }
  if(action==='assign-map'){
    collect();const select=$('#map-select');if(!select)throw Error('请先读取实际地图目录');const maps=Array.from(select.selectedOptions).map(x=>x.value);if(!maps.length)throw Error('请先选择地图');
    const groups={train:app.settings.formal_game.maps,validation:app.settings.evolution.validation_maps,holdout:app.settings.evolution.holdout_maps};for(const key of Object.keys(groups))groups[key]=groups[key].filter(x=>!maps.includes(x));groups[v]=[...groups[v],...maps];
    app.settings.formal_game.maps=groups.train;app.settings.evolution.validation_maps=groups.validation;app.settings.evolution.holdout_maps=groups.holdout;app.mapSelected=maps;render();toast(`已移动 ${maps.length} 张地图到选定集合`);return;
  }
  if(action==='plan')return startJob('formal_plan');
  if(action==='preflight')return startJob('formal_preflight');
  if(action==='maps')return startJob('maps');
  if(action==='doctor-formal')return startJob('doctor',{formal:true});
  if(action==='doctor')return startJob('doctor',{formal:false});
  if(action==='start-formal'){collect();if(!confirm(`确认开始 ${N(app.settings.evolution.target_new_steps)} 个新增正式决策步？将先校验合法游戏资源及所有实际地图。训练可能持续很长时间。`))return;return startJob('formal_start',{name:app.runName},true);}
  if(action==='start-train'){collect();if(!confirm(`开始 ${N(app.settings.training.steps)} 步自定义 ${app.settings.game.backend.toUpperCase()} PPO 训练？`))return;return startJob('train',{name:app.runName,model:app.resumeModel},true);}
  if(action==='resume-run'){let r=selectedRun();if(!r)throw Error('请选择运行');if(!confirm('确认该运行的其他训练进程已停止？续训将使用存档中的原计划与权重，而非当前草稿。'))return;return startJob(r.kind==='formal'?'formal_resume':'legacy_resume',{run_ref:r.ref,resume_confirmed:true},true);}
  if(action==='recover-lock'){let r=selectedRun();if(!r||r.active)throw Error('没有可核验的残留锁');if(!confirm('确认原训练器已经退出？程序只在核实旧 PID 不存在并校验完整检查点后备份残留锁，不终止任何进程。'))return;return startJob('recover_lock',{run_ref:r.ref,resume_confirmed:true});}
  if(['demo','benchmark','match','tournament','diagnostics'].includes(action))return startJob(action);
  if(action==='plot'){let r=selectedRun();if(!r)throw Error('请选择训练运行');return startJob('plot',{run_ref:r.ref});}
  if(action==='refresh-models'){await refreshModels();toast('模型仓库已刷新');return;}
  if(action==='refresh-artifacts'){await refreshArtifacts();toast('成果文件已刷新');return;}
  if(action==='verify-model'||action==='export-onnx'||action==='bundle-model')return startJob({'verify-model':'verify_model','export-onnx':'export_onnx','bundle-model':'bundle_model'}[action],{model:ref});
  if(action==='import-model'){app.modelPath=$('#model-path').value;app.modelTrusted=$('#model-trusted').checked;if(!app.modelTrusted)throw Error('请确认权重来自可信来源');return startJob('import_model',{model_path:app.modelPath,trusted:true});}
  if(action==='seed-model'||action==='use-model'){
    const model=app.models.find(m=>m.ref===ref);if(!model)throw Error('模型不存在，请刷新仓库');
    if(action==='seed-model'){app.settings.evolution.seed_model=ref;if(Number.isFinite(model.gamma))app.settings.formal_game.gamma=model.gamma;app.mode='formal';}
    else{app.resumeModel=ref;app.mode='standard';app.settings.game.backend=model.backend;if(Number.isFinite(model.gamma))app.settings.game.gamma=model.gamma;if(model.opening)app.settings.game.opening=model.opening;}
    app.runName='';setPage('training');toast('已选择模型，调整参数后再启动训练','info');return;
  }
  if(action==='view-artifact')return viewArtifact(ref);
  if(action==='download')return downloadFile(ref);
  if(action==='open-run'||action==='open-data'||action==='open-project'){return api('open-directory',action==='open-run'?{target:'run',ref:selectedRun()?.ref}:{target:action==='open-data'?'data':'project'});}
  if(action==='install-training'||action==='install-onnx'||action==='build-bridge'){if(!confirm('确认联网安装本项目预设依赖？此操作只修改本项目依赖环境，不下载游戏资料。'))return;return startJob({'install-training':'install_training','install-onnx':'install_onnx','build-bridge':'build_bridge'}[action],{confirmed:true});}
  if(action==='reset-training'){if(!confirm('将当前训练草稿恢复为程序默认参数？不会修改历史模型和运行。'))return;collect(false);for(const key of app.mode==='formal'?['formal_game','evolution']:['game','training'])app.settings[key]=clone(app.base[key]);app.resumeModel='';render();toast('已恢复默认草稿，保存配置后生效');return;}
  if(action==='reset-all'){if(!confirm('恢复全部 GUI 配置默认值？历史任务、运行、模型保持不变。'))return;app.settings=clone(app.base);app.resumeModel='';await api('settings',{settings:app.settings});await refresh(true);render();toast('默认配置已恢复');return;}
  if(action==='export-config'){collect();saveBlob(new Blob([JSON.stringify(app.settings,null,2)],{type:'application/json'}),'RedAlpha_GUI_Config.json');return;}
  if(action==='import-config'){ $('#settings-upload').click();return;}
  if(action==='shutdown'){if(!confirm('关闭本地控制台？后台训练不会被强制终止，可再次双击启动器恢复查看。'))return;await api('shutdown',{confirmed:true});clearInterval(window.refreshTimer);app.connected=false;topBar();$('#page').innerHTML=empty('控制台已关闭','重新双击启动 GUI；已执行的后台任务不会因关闭界面被强制终止','terminal');return;}
}
document.addEventListener('click',async e=>{let b=e.target.closest('[data-action]');if(!b||b.disabled||!app.settings)return;try{await onAction(b.dataset.action,b);}catch(err){toast(err.message||String(err),'error');}});
document.addEventListener('input',e=>{const el=e.target;
  if(el.dataset.sec==='resource'&&el.dataset.key==='mix_dir'&&app.settings.resource.mix_dir!==el.value){app.settings.resource.confirmed=false;const check=document.querySelector('[data-sec="resource"][data-key="confirmed"]');if(check)check.checked=false;}
  if(el.dataset.sec){try{app.settings[el.dataset.sec][el.dataset.key]=readField(el);updateBudgetCards();}catch(_){} }
  if(el.id==='model-search'){app.modelSearch=el.value;refreshElement('#model-table',modelsTable());}
  if(el.id==='report-search'){app.reportSearch=el.value;refreshElement('#artifact-table',artifactsHTML());}
  if(el.id==='map-search'){app.mapFilter=el.value;refreshElement('#map-catalog',mapCatalogHTML());}
  if(el.id==='run-name')app.runName=el.value;
  if(el.id==='model-path')app.modelPath=el.value;
});
document.addEventListener('change',async e=>{const el=e.target;try{
  if(el.dataset.sec){app.settings[el.dataset.sec][el.dataset.key]=readField(el);if(el.dataset.sec==='game'&&el.dataset.key==='backend'){collect();
    for(const [section,key] of [['evaluation','opponents'],['training','eval_opponents']]){
      let list=app.settings[section][key];
      if(app.settings.game.backend==='chrono'&&list.join(',')==='rule:balanced,rule:rush,rule:defense')list.push('supalosa');
      if(app.settings.game.backend==='toy')app.settings[section][key]=list.filter(x=>x!=='supalosa');
    }
    if(app.settings.game.backend==='toy'&&['supalosa','curriculum-supalosa'].includes(app.settings.training.opponent))app.settings.training.opponent='curriculum';
    app.resumeModel='';render();}}
  if(el.id==='run-select'){app.runRef=el.value;await refreshRun();render();}
  if(el.id==='resume-model')app.resumeModel=el.value;
  if(el.id==='model-trusted')app.modelTrusted=el.checked;
  if(el.id==='model-backend'){app.modelBackend=el.value;refreshElement('#model-table',modelsTable());}
  if(el.id==='report-kind'){app.reportKind=el.value;refreshElement('#artifact-table',artifactsHTML());}
  if(el.id==='map-select')app.mapSelected=Array.from(el.selectedOptions).map(x=>x.value);
  if(el.id==='settings-upload'&&el.files[0]){if(el.files[0].size>512*1024)throw Error('配置文件过大');const data=JSON.parse(await el.files[0].text());if(data.resource)data.resource.confirmed=false;await api('settings',{settings:data});app.settings=data;await refresh(true);render();toast('配置已导入，请重新确认游戏资源授权。训练尚未启动');el.value='';}
}catch(err){toast(err.message||String(err),'error');}});
$('#detail-dialog').addEventListener('close',()=>{app.dialogJob=null;});
let bootRunning=false,bootFinished=false,bootAttempts=0;
function bootFailure(title,detail){
  if(window.RedAlphaBoot)window.RedAlphaBoot.fail(title,detail);
  else $('#page').innerHTML=empty(title,detail+'。请双击 start_gui_windows.cmd 或运行 verify_gui_windows.cmd。','warn');
}
async function boot(){
  if(bootRunning||bootFinished)return;
  const loc=window.location;
  if(!loc||loc.protocol!=='http:'||!['127.0.0.1','localhost'].includes(loc.hostname)||!token||token==='__REDALPHA_TOKEN__'){
    bootFailure('请通过启动器打开控制台','当前不是有效的本机控制台会话。请不要直接打开 HTML 文件');return;
  }
  bootRunning=true;bootAttempts++;
  try{
    window.RedAlphaBoot?.loading('本机接口初始化 · 第 '+bootAttempts+' 次尝试');
    const data=await api('bootstrap',undefined,10000);
    if(!data.settings||!data.defaults||!data.state||!Array.isArray(data.models))throw Error('控制台初始化数据不完整');
    app.settings=data.settings;app.base=data.defaults;app.state=data.state;app.models=data.models;app.connected=true;
    nav();render();bootFinished=true;window.RedAlphaBoot?.ready();
    window.refreshTimer=setInterval(()=>refresh(),2300);
    setInterval(()=>{$('#top-clock').textContent=new Date().toLocaleTimeString('zh-CN',{hour12:false});},1000);
    // Historical curve details are optional; don't block first paint on disk I/O.
    refreshFormal().then(()=>{if(app.page==='dashboard')render();}).catch(e=>toast('历史曲线加载失败：'+e.message,'error'));
  }catch(e){
    app.settings=null;app.connected=false;
    bootFailure('无法连接本地控制台',e.status===403?'服务会话已失效。重新加载页面可取得新的会话。':e.message);
    if(e.status!==403&&bootAttempts<2)setTimeout(boot,1600);
  }finally{bootRunning=false;}
}
boot();
