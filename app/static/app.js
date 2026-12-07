(function(){
var $=function(i){return document.getElementById(i)},S={preset:'target',seed:1},cfg,R,rid=0,CUSTOM=false;
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function pct(v){return (v*100).toFixed(1)+'%'}
function chips(){$('presets').innerHTML=Object.keys(cfg.presets).map(function(k){return '<button type="button" class="chip'+(S.preset===k&&!CUSTOM?' on':'')+'" data-k="'+k+'">'+esc(cfg.presets[k].label)+'</button>'}).join('');
 $('presets').querySelectorAll('.chip').forEach(function(b){b.onclick=function(){S.preset=b.dataset.k;CUSTOM=false;chips();load()}});$('pdesc').textContent=CUSTOM?'Showing your pasted data.':cfg.presets[S.preset].about}
function render(){
 var f=R.findings;
 $('finds').innerHTML=(f.length?f.map(function(x){return '<div class="find '+x.severity+'"><b>'+esc(x.kind.replace('_',' '))+' &middot; '+x.severity+'</b>'+esc(x.text)+'</div>'}).join(''):'<div class="find ok"><b>nothing flagged</b>No copied rows, no single feature above AUC 0.95, no strong shift between train and test.</div>')+'<p class="muted">'+R.n_train.toLocaleString()+' train rows, '+R.n_test.toLocaleString()+' test rows. Label rate: train '+pct(R.label_rate.train)+', test '+pct(R.label_rate.test)+'.'+(R.note?' '+esc(R.note):'')+'</p>';
 $('aucs').innerHTML=R.feature_auc.map(function(x){return '<div class="bar"><span class="n">'+esc(x.feature)+'</span><div><i class="'+(x.auc>=0.95?'hot':'')+'" style="width:'+Math.max(2,(x.auc-0.5)*200)+'%"></i></div><em>'+x.auc.toFixed(3)+'</em></div>'}).join('');
 var a=R.accuracy,m=R.memoriser,rows='<tr><td>Logistic regression, all columns</td><td class="n">'+pct(a.all_features)+'</td></tr>';
 if(a.without_flagged!==null&&a.without_flagged!==a.all_features)rows+='<tr><td>Logistic regression, flagged leak column(s) removed</td><td class="n">'+pct(a.without_flagged)+'</td></tr>';
 rows+='<tr><td>1-nearest-neighbour, all test rows</td><td class="n">'+pct(m.all_test_rows)+'</td></tr>';
 if(m.copied_rows>0&&m.without_copied_rows!==null)rows+='<tr><td>1-nearest-neighbour, '+m.copied_rows+' copied test rows removed</td><td class="n">'+pct(m.without_copied_rows)+'</td></tr>';
 $('anote').textContent='Test accuracy. If a number drops a lot when the problem is removed, the first score was inflated.';
 $('acc').innerHTML='<table><tr><th>Model</th><th class="n">Test accuracy</th></tr>'+rows+'</table>'}
function load(){var my=++rid;$('finds').innerHTML='<p class="muted">Checking...</p>';
 fetch('/api/run?preset='+S.preset+'&seed='+S.seed).then(function(r){return r.json()}).then(function(r){if(my!==rid||r.detail)return;R=r;render()}).catch(function(){$('finds').innerHTML='<p class="err">Could not load. The free server may be waking up.</p>'})}
function bench(){fetch('/api/benchmark').then(function(r){return r.json()}).then(function(b){
 var h='<p class="muted">'+b.repeats+' random datasets of '+b.n.toLocaleString()+' rows per setting. Share of datasets where each check fired, and average test accuracy.</p><div class="tblw"><table><tr><th>Setting</th><th class="n">Dup.</th><th class="n">Leak</th><th class="n">Shift</th><th class="n">LR acc</th><th class="n">1-NN acc</th></tr>';
 Object.keys(b.by_preset).forEach(function(k){var v=b.by_preset[k],f=v.flag_pct;h+='<tr><td>'+esc(cfg.presets[k].label)+'</td><td class="n">'+f.duplicates.toFixed(0)+'%</td><td class="n">'+f.target_leak.toFixed(0)+'%</td><td class="n">'+f.shift.toFixed(0)+'%</td><td class="n">'+pct(v.acc_all)+'</td><td class="n">'+pct(v.knn_all)+'</td></tr>'});
 $('bench').innerHTML=h+'</table></div><p class="muted" style="margin-top:8px">With the leak column removed, logistic regression falls from '+pct(b.by_preset.target.acc_all)+' to '+pct(b.by_preset.target.acc_without)+'. With copied rows removed, 1-nearest-neighbour falls from '+pct(b.by_preset.dupes.knn_all)+' to '+pct(b.by_preset.dupes.knn_without_copies)+'.</p>'}).catch(function(){$('bench').innerHTML='<p class="err">Benchmark unavailable.</p>'})}
$('ns').onclick=function(){S.seed=S.seed%9999+1;$('sd').textContent=S.seed;if(!CUSTOM)load()};
$('ex').onclick=function(){var s=7,rows=['age,usage,days_to_cancel,label,split'];function rnd(){s=(s*1103515245+12345)%2147483648;return s/2147483648}
 for(var i=0;i<300;i++){var a=(rnd()+rnd()+rnd()-1.5)*2,u=(rnd()+rnd()+rnd()-1.5)*2,y=(a-0.8*u+(rnd()-.5)*1.5)>0?1:0,d=(y?1.5:-1.5)+(rnd()-.5)*.8;rows.push([a.toFixed(3),u.toFixed(3),d.toFixed(3),y,i<210?'train':'test'].join(','))}
 $('up').value=rows.join('\n')};
$('go').onclick=function(){$('uo').innerHTML='<p class="muted">Checking...</p>';
 fetch('/api/upload',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text:$('up').value,seed:S.seed})}).then(function(r){return r.json().then(function(j){return {ok:r.ok,j:j}})}).then(function(o){
  if(!o.ok){$('uo').innerHTML='<p class="err">'+esc(typeof o.j.detail==='string'?o.j.detail:'Check the format: header, numeric columns, label of 0 or 1.')+'</p>';return}
  CUSTOM=true;R=o.j;chips();$('uo').innerHTML='<p class="muted">Done. Your data is shown in the sections above.</p>';render();$('finds').scrollIntoView({behavior:'smooth',block:'start'})}).catch(function(){$('uo').innerHTML='<p class="err">Could not reach the server.</p>'})};
fetch('/api/config').then(function(r){return r.json()}).then(function(c){cfg=c;chips();load();bench()}).catch(function(){$('finds').innerHTML='<p class="err">The free server is waking up. Reload in a minute.</p>'});
})();
