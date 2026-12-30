import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = '127.0.0.1:8770'
PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>鸿图 · 朋友局</title>
<style>
*{box-sizing:border-box}body{background:#101820;color:#e5edf2;margin:auto;max-width:1050px;padding:4vw;font:16px/1.65 system-ui}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
section{background:#192632;border:1px solid #344350;padding:18px;border-radius:14px;margin:16px 0}
h1,h2{margin:0}h2,small,summary{font-size:15px;color:#a8c0d2}b{color:#73e2c3}
button,select{font:inherit;border:0;border-radius:7px;padding:9px 15px;background:#334859;color:white;cursor:pointer;max-width:100%}
button:hover{filter:brightness(1.18)}#stop{background:#d62c40;font-weight:bold;font-size:21px;padding:13px 26px}
#start{background:#72dec0;color:#102820;font-weight:bold}pre,#gaps{white-space:pre-wrap;overflow:auto;overflow-wrap:anywhere;max-height:180px;font-size:14px}
pre{height:180px}#score{font: bold 32px monospace}#error{color:#ff9797}label{cursor:pointer}
button:disabled{opacity:.45;cursor:default}#alarm{color:#ff9797}</style>
<header><div><small>REDALPHA　/　朋友知情自定义房</small><h1>鸿图对战控制台</h1></div>
<button id="stop" onclick="post('estop')">急停　F12</button></header>
<section class="row"><div>笔记本在线 · 鸿图客户端<br><b id="platform"></b></div><div>游戏 PID <b id="pid"></b><br><b id="game"></b></div>
<div>P1 内存感知<br><b id="sensor"></b></div><div>执行器<br><b id="executor"></b></div><div>状态<br><b id="state"></b></div></section>
<section><div class="row"><select id="model" aria-label="策略模型"></select>
<label><input id="live" type="checkbox">允许真实输入</label>
<label><input type="checkbox" id="consent" onchange="el('start').disabled=!this.checked">对手已知情同意</label>
<button id="start" disabled onclick="startRun()">开始</button><button onclick="post('pause')">暂停</button>
<button onclick="post('reset')">急停复位</button></div>
<small>当前策略 / 权重组　<span id="policy"></span>　·　关闭网页不会停止执行</small><div id="error"></div><div id="alarm"></div></section>
<section class="row"><h2>BO5　我方 / 对方</h2><b id="score"></b><div>
<label><input id="timeout" type="checkbox">超时</label><button onclick="finish('win')">记胜</button> <button onclick="finish('loss')">记负</button>
<button onclick="if(confirm('清空比分？'))post('clear')">清零</button></div></section>
<section><div>模块基址 <b id="base"></b> · SHA256 <b id="digest"></b></div><div style="color:#ff9797" id="errorMemory"></div><h2>当前观测</h2><p id="summary"></p><details><summary>缺口清单（按零填充）</summary><div id="gaps"></div></details></section>
<section><h2>决策日志　/　每 <span id="interval"></span> 秒</h2><details><summary>执行器小本子 · 内存只读·非模型输入</summary><pre id="book"></pre></details><div>导出路径</div><div style="white-space:pre-wrap;overflow-wrap:anywhere" id="paths"></div><pre id="logs"></pre></section>
<script>
const el=id=>document.getElementById(id)
let previous=''
async function refresh(){
 try{
 const s=await (await fetch('/status')).json()
 for(const k of ['alarm','pid','interval','platform','game','sensor','base','digest','executor','state','summary','policy'])el(k).textContent=s[k]
 el('book').textContent=JSON.stringify(s.notebook,null,2)
 el('paths').textContent=s.paths.join('\n')
 el('errorMemory').textContent=s.error
 el('score').textContent=s.score.join(' : ')
 el('gaps').textContent=s.gaps.join(' · ')
 const log=el('logs'), bottom=log.scrollHeight-log.scrollTop-log.clientHeight<12
 log.textContent=s.logs.join('\n')
 if(bottom)log.scrollTop=log.scrollHeight
 if(previous!==JSON.stringify(s.models)){
 previous=JSON.stringify(s.models)
 el('model').replaceChildren(new Option('规则占位 · 等待',''),...s.models.map(n=>new Option(n,n)))
 }
 }catch{el('state').textContent='面板断开，请按 F12'}
}
async function post(op,extra={}){
 try{
 const r=await fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({op,...extra})})
 const data=await r.json()
 el('error').textContent=data.error||''
 refresh()
 if(r.ok)return data
 }catch{el('error').textContent='请求失败，请按 F12'}
}
async function finish(op){
 if(await post(op,{timeout:el('timeout').checked})){
 el('timeout').checked=el('consent').checked=false
 el('start').disabled=true
 }
}
async function startRun(){
 const live=el('live').checked,name=el('model').value
 const arm=await post('arm',{live,name,consent:el('consent').checked})
 if(!arm)return
 if(confirm((live?'将授权真实鼠标键盘输入，切回游戏生效。F12 急停。':'仅模拟，不发送输入。')+'确认朋友均知情并开始？'))
 post('confirm',{...arm,consent:el('consent').checked})
 else post('pause')
}
refresh();setInterval(refresh,1000)
</script></html>"""


def serve(controller):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, code=200):
            html = isinstance(data, str)
            body = (data if html else json.dumps(data)).encode()
            self.send_response(code)
            self.send_header('Content-Type', ('text/html' if html else 'application/json') + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get('Host') != HOST or self.path not in ('/', '/status'):
                return self.send_error(404)
            self.reply(PAGE if self.path == '/' else controller.status())

        def do_POST(self):
            if (self.path != '/command' or self.headers.get('Host') != HOST
                    or self.headers.get('Origin') != 'http://' + HOST
                    or self.headers.get('Content-Type') != 'application/json'):
                return self.send_error(403)
            try:
                size = int(self.headers['Content-Length'])
                if not 0 < size <= 4096:
                    raise ValueError('请求长度异常')
                result = controller.command(**json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, OSError) as exc:
                return self.reply({'error': str(exc)}, 400)
            self.reply(result)

        def log_message(self, *args):
            pass

    print('http://' + HOST, flush=True)
    with ThreadingHTTPServer(('127.0.0.1', 8770), Handler) as server:
        server.serve_forever()
