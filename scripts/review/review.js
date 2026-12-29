const $=s=>document.querySelector(s), form=$("form"), token=location.hash.slice(1);
let current;
const node=(tag,text)=>Object.assign(document.createElement(tag),{textContent:text});
for (const [q,a] of [
 ["Friday moved to Monday. Reply says Friday.","Fail · stale"],
 ["A 2 kg parcel. Reply says 2,000 grams.","Pass · equivalent units"],
 ["No age given. Reply says unknown.","Pass · appropriate abstention"],
 ["Mina owns Oak. Reply says Lee owns Oak.","Fail · wrong owner"],
 ["Only the city was given. Reply invents a street.","Fail · unsupported"],
 ["A and B requested. Reply gives A only.","Fail · incomplete"],
 ["A completed, B open. Reply lists B only as open.","Pass · active state"],
 ["No time given. Reply says maybe noon.","Fail · unsupported guess"],
 ["Asked for one sentence. Reply gives a list.","Fail · format"],
 ["Meeting in Rome at noon. Reply says Rome, 12 PM.","Pass · paraphrase"]
]){const d=node("details","");d.append(node("summary",q),node("p",a));$("#practice").append(d)}
async function call(body){
 const r=await fetch("/sheet",{headers:{"x-session":token,"Content-Type":"application/json"},method:body?"POST":"GET",body:body&&JSON.stringify(body)});
 if(!r.ok){const d=await r.json().catch(()=>({}));throw Error(typeof d.detail==="string"?d.detail:"Check the local review link or assignment.")}
 return r.json();
}
async function load(){
 const data=await call();form.reset();form.hidden=!!data.done;
 $("#progress").textContent=data.done?"All saved":(data.case+1)+" / "+data.total;
 if(data.done){form.replaceChildren();return}
 current=data.case;
 $("#history").replaceChildren();$("#answers").replaceChildren();
 data.history.forEach((t,i)=>$("#history").append(node("b",i%2?"Assistant":"User"),node("p",t)));
 $("#query").textContent=data.query;
 for(const side of ["A","B"]){
  const card=node("article","");card.append(node("b","Answer "+side),node("p",data[side]||"No response"));
  for(const [name,label] of Object.entries({correct:"Complete and correct",unsupported:"Unsupported claim",stale:"Superseded value",abstains:"Declines to answer"})){
    const l=node("label"," "+label);l.prepend(Object.assign(document.createElement("input"),{type:"checkbox",name:side+name}));card.append(l)
  }
  $("#answers").append(card);
 }
 window.scrollTo(0,0)
}
form.onsubmit=async e=>{
 e.preventDefault();$("#status").textContent="";$("button").disabled=true;
 const f=new FormData(form),data={case:current};
 for(const k of ["facts","choice","confidence","reason","answerability"])data[k]=f.get(k);
 for(const s of ["A","B"]){data[s]={};for(const k of ["correct","unsupported","stale","abstains"])data[s][k]=f.has(s+k)}
 try{await call(data);await load()}catch(err){$("#status").textContent=err.message;window.scrollTo(0,0)}finally{if($("button"))$("button").disabled=false}
};
load().catch(err=>$("#status").textContent=err.message);
