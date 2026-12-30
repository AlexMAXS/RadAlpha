/* Small, independent ES5 startup guard. It still reports errors if app.js fails to load. */
(function () {
  'use strict';
  var timer = null;
  var state = {phase:'waiting'};
  function el(tag, text, cls) {
    var n = document.createElement(tag);
    if (text) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function show(title, detail, failed) {
    var page = document.getElementById('page');
    if (!page) return;
    page.textContent = '';
    var box = el('div', '', 'boot-screen');
    box.setAttribute('role', failed ? 'alert' : 'status');
    if (!failed) box.appendChild(el('div', '', 'loader-pixel'));
    box.appendChild(el('h2', title));
    box.appendChild(el('p', detail));
    var card=el('div', '', 'panel');card.style.maxWidth='570px';card.style.textAlign='left';card.style.marginTop='18px';
    card.appendChild(el('h3','本机连接恢复步骤'));
    var list=el('ol');
    var steps=['完整解压 ZIP。','双击 start_gui_windows.cmd（Linux: start_gui_linux.sh）。','保持启动器窗口打开，复制它打印的 http://127.0.0.1:端口 到地址栏。','如果仍不能连接，双击 verify_gui_windows.cmd，查看 gui_data/startup_check.json 和 startup.log。'];
    for(var i=0;i<steps.length;i++)list.appendChild(el('li',steps[i]));
    card.appendChild(list);
    if(failed){
      var button=el('button','重新加载本页','button primary');
      button.addEventListener('click',function(){window.location.reload();});card.appendChild(button);
      card.appendChild(el('p','使用新版 Edge 或 Chrome。此控制台不需要连接公网。','small-note'));
    }
    box.appendChild(card);page.appendChild(box);
    var footer=document.getElementById('footer-status');if(footer)footer.textContent=failed?'连接未就绪 · 请按提示恢复':'正在核验本机服务';
  }
  function fail(title,detail){clearTimeout(timer);state.phase='failed';show(title,detail,true);}
  function loading(detail){
    clearTimeout(timer);state.phase='waiting';show('正在连接本地指挥核心',detail,false);
    timer=setTimeout(function(){if(state.phase!=='ready')fail('连接等待超时','前端控制台未能在 18 秒内完成初始化。请核对启动器输出，或运行 GUI 自检。');},18000);
  }
  function ready(){clearTimeout(timer);state.phase='ready';}
  window.RedAlphaBoot={state:state,loading:loading,ready:ready,fail:fail};
  var local=window.location.protocol==='http:'&&(window.location.hostname==='127.0.0.1'||window.location.hostname==='localhost');
  if(!local){fail('请通过启动器打开控制台','当前是直接打开的 HTML 文件或非本机服务页面，无法连接训练内核。');return;}
  window.addEventListener('error',function(event){
    if(state.phase!=='ready'&&(event.error||(event.target&&event.target.tagName==='SCRIPT'))){fail('控制台前端加载失败','页面脚本未正确加载。请完整解压文件，使用新版浏览器，并运行 GUI 自检。');}
  },true);
  loading('正在请求本机服务 · 有限时间连接检查');
}());
