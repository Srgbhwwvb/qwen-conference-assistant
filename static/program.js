import {get,explain} from './transport.js'

const el=id=>document.getElementById(id)
const dialog=document.querySelector('dialog')
const formats={онлайн:'Онлайн',очно:'Очно',гибрид:'Очно и онлайн'}
const selectors=['track','format']

function add(parent,tag,value=''){
 const node=document.createElement(tag)
 node.textContent=value
 parent.append(node)
 return node
}

export function talkName(t){
 return '«'+t.title+'» ('+t.speaker+', '+t.start+')'
}

function describe(t){
 const fields={
  'Когда':'22 января 2027, '+t.start+'–'+t.finish,
  'Секция':t.track,'Докладчик':t.speaker,
  'Формат':formats[t.format],
  'Где':t.address?t.address+', этаж '+t.floor+', зал '+t.room:'Онлайн, ссылка придёт по электронной почте'
 }
 if(t.format==='гибрид')fields['Трансляция']='Ссылка придёт по электронной почте'
 return fields
}

function card(t,fields,send){
 const root=document.createElement('div')
 root.className='card'
 add(root,'h3',t.title)
 const info=add(root,'dl')
 for(const [key,value] of Object.entries(fields)){
  add(info,'dt',key)
  add(info,'dd',value)
 }
 add(root,'div',t.abstract)
 const detail=add(root,'details')
 add(detail,'summary','Тезисы доклада')
 for(const paragraph of t.thesis.split(/\n\s*\n/))add(detail,'div',paragraph)
 const register=add(root,'button','Места и запись')
 register.disabled=el('question').disabled
 register.onclick=()=>{
  dialog.close()
  send('Какие места свободны на докладе '+talkName(t)+'?')
 }
 const button=add(root,'button','Обсудить в чате')
 button.disabled=el('question').disabled
 button.onclick=()=>{
  const input=el('question')
  if(input.disabled)return
  const talk=talkName(t)
  input.value=input.value.trim()?input.value.trimEnd()+' '+talk:'Расскажи о докладе '+talk
  dialog.close()
  input.focus()
  input.setSelectionRange(input.value.length,input.value.length)
 }
 return root
}

function fill(id,items){
 const select=el(id), value=select.value
 select.length=1
 for(const item of [...new Set(items)].sort((a,b)=>a.localeCompare(b,'ru'))){
  select.add(new Option(item,item,false,item===value))
 }
}

let generation=0
export async function openProgram(send){
 const version=++generation
 dialog.showModal()
 el('filter').oninput=null
 for(const id of selectors)el(id).onchange=null
 el('clear').onclick=null
 el('list').replaceChildren()
 el('total').textContent='Загружаю доклады…'
 let items
 try{
  items=await get('/program')
 }catch(error){
  if(generation===version)el('total').textContent=explain(error)
  return
 }
 if(generation!==version || !dialog.open)return
 items.sort((a,b)=>a.start.localeCompare(b.start)||a.title.localeCompare(b.title,'ru'))
 fill('track',items.map(t=>t.track))
 function draw(){
  const fragment=document.createDocumentFragment()
  const query=el('filter').value.trim().toLowerCase().replace(/\s+/g,' ')
  const format=el('format').value
  for(const t of items){
   if(el('track').value && el('track').value!==t.track)continue
   if(format && t.format!==format && t.format!=='гибрид')continue
   const fields=describe(t)
   const text=[t.title,...Object.values(fields),t.abstract,t.thesis].join(' ').replace(/\s+/g,' ')
   if(text.toLowerCase().includes(query))fragment.append(card(t,fields,send))
  }
  const count=fragment.children.length
  el('list').replaceChildren(fragment)
  el('total').textContent=count?'Найдено докладов — '+count+' из '+items.length:'Совпадений нет. Измените запрос или сбросьте фильтры.'
  dialog.scrollTop=0
 }
 el('filter').oninput=draw
 for(const id of selectors)el(id).onchange=draw
 el('clear').onclick=()=>{
  for(const id of [...selectors,'filter'])el(id).value=''
  draw()
  el('filter').focus()
 }
 draw()
}
el('close').onclick=()=>dialog.close()
