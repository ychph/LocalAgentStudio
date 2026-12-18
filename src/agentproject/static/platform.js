const el = id => document.getElementById(id);
const storage = sessionStorage;
const steps = ['first-role','second-role','third-role'];
const limits = ['max_calls','max_cloud_calls','token_budget'];
let roles = [];
export function secure(opts) {
  const headers = new Headers(opts.headers);
  if (storage.token) headers.set('Authorization','Bearer '+storage.token);
  if (storage.project) headers.set('X-Project-ID',storage.project);
  return {...opts,headers};
}
function switchProject(id) {
  storage.project=id;
  storage.removeItem('studio-conversation');
  location.reload();
}
export function configure(payload) {
  const chain = payload.agent_mode==='paper_review' ? [] : steps.map(id=>el(id).value).filter(Boolean);
  payload.agent_chain=chain;
  for (const key of limits) payload[key]=Number(el(key).value);
  const models = chain.length ? chain.map(id=>roles.find(r=>r.id===id).model) : ['inherit'];
  const route = models.map(m=>m==='inherit'?payload.model_id:m);
  if (route.some(m=>m!=='lm_studio')) {
    if (!payload.max_cloud_calls) throw Error('请在「平台」中设置远程调用上限。');
    return confirm('任务、所选附件和交接内容可能发往以下模型。\n'+route.join(' → ')+'\n远程最多 '+payload.max_cloud_calls+' 次。确认提交？');
  }
  return true;
}
export async function setup(api,json) {
  const dialog=el('platform-dialog');
  const report=e=>{el('platform-error').textContent=e.message;};
  el('platform').onclick=()=>dialog.showModal();
  el('login-form').onsubmit=e=>{
    e.preventDefault();
    storage.token=el('access-key').value.trim();
    switchProject('');
  };
  el('logout').onclick=()=>{storage.removeItem('token');switchProject('');};
  async function load(){
    const data=await api('/api/platform');
    roles=data.agents;
    el('who').textContent=data.user+(data.admin?' · 管理员':' · 成员');
    el('projects').replaceChildren(...data.projects.map(p=>new Option(p.name,p.id,false,p.id===data.project)));
    el('platform').textContent='平台 · '+el('projects').selectedOptions[0].text;
    el('role-list').replaceChildren();
    for(const r of roles){
      const row=document.createElement('p'), del=document.createElement('button');
      row.textContent=r.name+' · '+r.model+(r.tools==='text'?' · 仅文本':' · 可读附件')+' — '+r.instructions+' ';
      del.textContent='移除';
      del.onclick=async()=>{
        if(!confirm('移除 '+r.name+'？已提交任务保留原配置。'))return;
        try {await api('/api/platform/agents/'+r.id,{method:'DELETE'});await load();}catch(e){report(e);}
      };
      row.append(del);el('role-list').append(row);
    }
    for(const id of steps){
      const select=el(id),old=select.value;
      select.replaceChildren(new Option('跳过',''),...roles.map(r=>new Option(r.name,r.id,false,r.id===old)));
    }
  }
  try {await load();} catch(e) {
    if(e.status===401 || e.status===403){
      el('login-error').textContent=storage.token?'凭证或项目无效，请重新登录。':'';
      el('login').showModal();
      el('login').oncancel=event=>event.preventDefault();
      return false;
    }
    throw e;
  }
  el('projects').onchange=e=>switchProject(e.target.value);

  for(const kind of ['projects','agents']){
    el(kind+'-form').onsubmit=async event=>{
      event.preventDefault();
      const form=event.target;
      try{
        el('platform-error').textContent='';
        const saved=await api('/api/platform/'+kind,{method:'POST',...json(Object.fromEntries(new FormData(form)))});
        if(kind==='projects') return switchProject(saved.id);
        form.reset();await load();
      }catch(e){report(e);}
    };
  }
  return true;
}
